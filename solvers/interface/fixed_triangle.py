"""ChebyKAN-DEM on the paper's immutable, first-order triangular meshes (mm, N)."""
from pathlib import Path
import sys

import numpy as np
import torch
from crack_opening import EdgeNotch, RectangularSlot
from spline_tip import NotchSpline

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'ChebyKAN_Q4'))
import ChebyKAN_Q4_Aniso as author

cq = author.cq
DEFAULT_DRIVE_FRACTION = 0.9


class TriangleSolver:
    def __init__(self, case, material, device, drive=True, drive_fraction=DEFAULT_DRIVE_FRACTION):
        self.case = case
        self.family = case['family']
        self.mesh_path = ROOT / case['mesh']
        xy, elements = author.dsolve.read_gmsh_mesh(str(self.mesh_path))
        self.xy, self.elements = xy, elements
        self.tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        self.conn = torch.as_tensor(elements, dtype=torch.long, device=device)
        self.inp = self.tensor(xy)
        span = xy.max(0) - xy.min(0)
        self.network_xy = self.tensor((xy - (xy.max(0) + xy.min(0))/2) / span)
        # Form inverse Jacobians in double precision on the stored mesh.
        p0, p1, p2 = xy[elements].transpose(1, 0, 2)
        ab, ac = p1-p0, p2-p0
        det = ab[:, 0]*ac[:, 1] - ac[:, 0]*ab[:, 1]
        if not np.isfinite(det).all() or np.any(det == 0):
            raise ValueError('Nonfinite or degenerate triangle')
        self.area = self.tensor(np.abs(det)/2)
        self.dx = self.tensor(np.column_stack((p1[:,1]-p2[:,1], ac[:,1], -ab[:,1])) / det[:,None])
        self.dy = self.tensor(np.column_stack((p2[:,0]-p1[:,0], -ac[:,0], ab[:,0])) / det[:,None])
        self.N = self.tensor((np.ones((3,3))+3*np.eye(3))/6)
        self.n_incident = torch.bincount(self.conn.flatten(), minlength=len(xy)).to(self.inp.dtype)
        if (self.n_incident==0).any():
            raise ValueError('Unconnected node in the case mesh')
        slot_root = case.get('notch_root_x_mm')
        initial_crack = case.get('initial_crack_mm')
        self.drive_method = case['drive_method']
        self.frozen_target = None
        self.slot = None
        if self.family == 'SENT1' or slot_root is not None:
            self.slot = RectangularSlot.from_mesh(xy, root_x=0.0 if slot_root is None else slot_root,
                                                 width=case.get('notch_width_mm', .015))
        has_notch = self.slot is None and initial_crack is None
        self.notch = EdgeNotch.from_mesh(xy, elements) if has_notch else None
        self.network = cq.ChebyKANNetwork().to(device)
        self.opening = None
        radius = case.get('opening_radius_mm')
        if radius is not None:
            basis = self.notch.localized_opening(xy, radius)
            self.opening = self.tensor(np.column_stack((np.zeros(len(xy)), basis)))
            self.network.register_parameter('notch_opening_amplitude', torch.nn.Parameter(self.inp.new_zeros(())))
        self.alpha_constraint = cq.NonsmoothSigmoid()
        self.irreversible = cq.IrreversiblePhaseField(beta=50.)
        self.pff = cq.PFFModel()
        self.drive = drive and self.family != 'test'
        if not 0 <= drive_fraction <= 1:
            raise ValueError('drive_fraction must be between 0 and 1')
        self.drive_fraction = float(drive_fraction)
        self.ell = case.get('ell', material['ell'])
        self.tensor_type = case['tensor']
        centroid_x = xy[elements,0].mean(1)
        theta = np.full(len(elements),case['theta_x_deg'],dtype=float)
        if self.family=='verification':
            ply=np.searchsorted(material['x_boundaries'][1:-1],centroid_x,side='right')
            theta=np.asarray(material['plies_deg'])[ply]
        theta=self.tensor(np.deg2rad(theta))
        self.cos_t,self.sin_t=torch.cos(theta),torch.sin(theta)
        beta=case.get('beta',material['beta'])
        if isinstance(beta,dict):
            beta=beta[self.tensor_type]
        self.beta=self.tensor(beta)
        self.gc=self.tensor(material['Gc'])
        mat=author.dsolve.CompositeMaterial(material['E1'],material['E2'],material['G12'],material['nu12'],None)
        self.Q=mat.get_global_stiffness(theta)
        self.Q11,self.Q12,self.Q22,self.Q66=mat.Q11,mat.Q12,mat.Q22,mat.Q66
        if self.family=='interface':
            interface=material['interface']
            index=torch.as_tensor(abs(centroid_x)<=interface['half_width'],device=device)
            self.gc=torch.where(index,interface['Gc'],self.gc)
            self.beta=torch.where(index,interface['beta'],self.beta)
            m=author.dsolve.CompositeMaterial(interface['E'],interface['E'],interface['G'],interface['nu'],None)
            self.Q[index]=m.get_global_stiffness(theta[index])
            self.Q11,self.Q12,self.Q22,self.Q66=self.Q[:,0,0],self.Q[:,0,1],self.Q[:,1,1],self.Q[:,2,2]
        horizontal=self.family in ('circlehole','circlehole1','hole')
        x,y=self.inp.T
        xmin,ymin=xy.min(0)
        self.distance=torch.ones_like(self.inp)
        self.lift=torch.zeros_like(self.inp)
        self.mean_free_component = None
        if horizontal:
            xi=(x-xmin)/span[0]
            self.distance[:,0]=4*xi*(1-xi)
            self.lift[:,0]=xi
            self.mean_free_component = 1
        else:
            eta=(y-ymin)/span[1]
            self.distance[:,1]=eta*(1-eta)
            self.lift[:,1]=eta
            if self.family in ('interface','test'):
                self.mean_free_component = 0
            else:
                self.distance[:,0]=eta
        if self.mean_free_component is not None:
            # The integral of each T3 shape function is one third of the element area.
            nodal_area = np.bincount(elements.ravel(), weights=np.repeat(np.abs(det)/6, 3),
                                     minlength=len(xy))
            self.mean_weights = self.tensor(nodal_area / nodal_area.sum())
            self.mean_direction = torch.eye(2, dtype=self.inp.dtype, device=device)[self.mean_free_component]
        self.unit_strain=self.strain_gradient(self.lift)[0]
        self.spline = None
        if case.get('spline'):
            self.spline = NotchSpline(self, self.slot.root_x)
            coeffs = self.inp.new_zeros((self.spline.count, 2))
            self.network.register_parameter('spline_coeffs', torch.nn.Parameter(coeffs))
        self.initial_damage = torch.zeros_like(x)
        if initial_crack is not None:
            start, end = np.asarray(initial_crack, dtype=float)
            direction = end - start
            t = np.clip((xy - start) @ direction / (direction @ direction), 0, 1)
            distance = np.linalg.norm(xy - (start + t[:, None] * direction), axis=1)
            distance[distance < 1e-10] = 0.
            self.initial_damage = self.tensor(np.maximum(1-distance/(2*self.ell), 0)**2)
        self.alpha_history = self.initial_damage.clone()
        self.tip = (tuple(initial_crack[1]) if initial_crack is not None else
                    (self.slot.root_x, 0.) if self.slot is not None else self.notch.tip)
        self.fixed_crack=None
        if self.family=='test2':
            x0,x1=material['crack_x0'],material['crack_x1']
            xn,yn=xy.T
            # Preserve the paper driver's piecewise initial profile and its pinned crack nodes.
            r=np.hypot(xn-np.clip(xn,x0,x1),yn)
            d=np.maximum(1-r/(2*self.ell),0)**2
            d[(xn==x0)|(xn==x1)]=0.
            pin=(abs(yn)<1e-9)&(xn>=x0-1e-9)&(xn<=x1+1e-9)
            d[pin]=1.
            self.alpha_history=self.tensor(d)
            self.fixed_crack=torch.as_tensor(pin,device=device)

    def displacement(self, load, out, network, include_spline=True):
        uv=load*(self.lift + self.distance*out[:,:2])
        if self.spline is not None and include_spline:
            uv = self.spline.add_to(uv, load, network.spline_coeffs)
        if self.opening is not None:
            uv = uv + load * network.notch_opening_amplitude * self.opening
        if self.mean_free_component is not None:
            # A spatially constant shift removes translation on the free axis only.
            mean = torch.dot(self.mean_weights, uv[:, self.mean_free_component])
            uv = uv - mean * self.mean_direction
        return uv

    def fields(self, load):
        out = self.network(self.network_xy)
        uv = self.displacement(load, out, self.network)
        if self.family=='test':
            damage=torch.zeros_like(out[:,2])
        else:
            damage=self.irreversible(self.alpha_constraint(out[:,2]),self.alpha_history)
            if self.fixed_crack is not None:
                damage=torch.where(self.fixed_crack,1.,damage)
        return torch.column_stack((uv,damage))

    def strain_gradient(self, fields):
        values=fields[self.conn]
        gx=(values*self.dx[:,:,None]).sum(1)
        gy=(values*self.dy[:,:,None]).sum(1)
        eps=torch.stack((gx[:,0],gy[:,1],gx[:,1]+gy[:,0]),dim=1)
        return eps,gx,gy

    def initial_history(self):
        return self.area.new_zeros((len(self.elements), 3))

    def driving_components(self, eps):
        """Undegraded CST element energies in the local fiber axes; shear is engineering shear."""
        ex, ey, gamma_xy = eps.unbind(dim=1)
        c, s = self.cos_t, self.sin_t
        e1 = torch.relu(c*c*ex + s*s*ey + c*s*gamma_xy)
        e2 = torch.relu(s*s*ex + c*c*ey - c*s*gamma_xy)
        gamma12 = 2*c*s*(ey-ex) + (c*c-s*s)*gamma_xy
        fiber = 0.5*e1*(self.Q11*e1 + self.Q12*e2)
        matrix = 0.5*e2*(self.Q12*e1 + self.Q22*e2)
        shear = 0.5*self.Q66*gamma12.square()
        return torch.stack((fiber, matrix, shear), dim=1)

    @torch.no_grad()
    def next_history(self, fields, old_history):
        if old_history.shape != (len(self.elements), 3):
            raise ValueError('Expected three history components per T3 element (fiber, matrix, shear)')
        eps = self.strain_gradient(fields)[0]
        return torch.maximum(old_history, self.driving_components(eps))

    def drive_target(self, eps, history):
        """Use current trial strain while keeping previous accepted peaks fixed."""
        h = torch.maximum(history, self.driving_components(eps)).sum(dim=1)
        scaled = 2 * self.ell * h
        target = self.drive_fraction * (scaled / (self.gc + scaled + 1e-12)).clamp(0, 1)
        return target[:, None].expand(-1, self.N.shape[0])

    def elastic_energy(self, displacement, damage):
        eps = self.strain_gradient(displacement)[0]
        dq = damage[self.conn] @ self.N.T
        g = (1-dq).square().mean(1)+cq.conf.k_residual
        sigma = torch.bmm(self.Q, eps.unsqueeze(2)).squeeze(2)
        return (.5*self.area*g*(eps*sigma).sum(1)).sum()

    def components(self, fields, history):
        eps,gx,gy=self.strain_gradient(fields)
        dq=fields[:,2][self.conn] @ self.N.T
        g=(1-dq).square().mean(1)+cq.conf.k_residual
        sigma=torch.bmm(self.Q,eps.unsqueeze(2)).squeeze(2)
        elastic=(.5*self.area*g*(eps*sigma).sum(1)).sum()
        along=(self.cos_t*gx[:,2]+self.sin_t*gy[:,2]).square()
        norm=gx[:,2].square()+gy[:,2].square()
        if self.tensor_type=='A3':
            metric=self.beta*norm+(1-self.beta)*along
        else:
            metric=norm+self.beta*along
        fracture=(.5*self.area*self.gc*(dq.square().mean(1)/self.ell+self.ell*metric)).sum()
        penalty=fields.new_zeros(())
        if self.drive:
            if self.drive_method == 'predictor-frozen':
                if self.frozen_target is None:
                    raise RuntimeError('Set the frozen damage target before joint training')
                target = self.frozen_target
            else:
                target = self.drive_target(eps, history)
            gap=torch.relu(target-dq)
            penalty=(.5*self.area*self.gc*self.pff.irr_penalty_weight()*gap.square().mean(1)).sum()
        smooth=cq.conf.alpha_grad_penalty*(self.area*norm).sum()/self.area.sum()
        rigid=fields.new_zeros(())
        force=(self.area*g*(sigma*self.unit_strain).sum(1)).sum()
        return dict(elastic=elastic,fracture=fracture,penalty=penalty,smooth=smooth,rigid=rigid,force=force)

    def loss_total(self,history,load):
        e=self.components(self.fields(load),history)
        return torch.log10(e['elastic']+e['fracture']+e['penalty']+e['smooth']+e['rigid']+1e-12)

    @torch.no_grad()
    def nodal_history_for_output(self, element_total):
        """Compatibility with plots that read a scalar H at each node."""
        sums = torch.zeros_like(self.alpha_history)
        sums.scatter_add_(0, self.conn.reshape(-1), element_total[:, None].expand(-1, 3).reshape(-1))
        return sums / self.n_incident
