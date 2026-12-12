"""Local tensor-product cubic splines for the rectangular notch."""
import numpy as np
from scipy.interpolate import BSpline
import torch


def compact_window(q, full, edge):
    val = np.clip((edge-q)/(edge-full), 0, 1)
    return val**2 * (3 - 2*val)


def scalar_basis(xy, root_x):
    x, y = xy.T.copy()
    x -= root_x
    bx = np.array([x.min(), -.040, -.028, -.016, -.009, -.004, 0, .003, .006, .010,
                   .016, .024, .036, .050, .075, .10, .13, .16])
    positive_y = np.array([.0025, .005, .0075, .011, .016, .024, .036, .055, .075, .10, .13])
    by = np.r_[-positive_y[::-1], 0, positive_y]
    nodes = np.flatnonzero((x >= bx[0]) & (x <= bx[-1]) & (np.abs(y) <= by[-1]))

    def design(q, breaks):
        knots = np.r_[np.repeat(breaks[0], 3), breaks, np.repeat(breaks[-1], 3)]
        return BSpline.design_matrix(q, knots, 3).toarray()

    sx = design(x[nodes], bx)
    sy = design(y[nodes], by)
    taper = compact_window(x[nodes], .09, .16) * compact_window(np.abs(y[nodes]), .065, .13)
    basis = (sx[:, :, None] * sy[:, None, :] * taper[:, None, None]).reshape(len(nodes), -1)
    basis = basis[:, basis.max(axis=0) > 1e-8]
    assert not np.isclose(np.abs(y[nodes]), .5, rtol=0, atol=1e-8).any()
    return nodes, basis


class NotchSpline:
    def __init__(self, solver, root_x):
        xy, cells = solver.xy, solver.elements
        dev = solver.inp.device
        nodes, basis = scalar_basis(xy, root_x)
        self.node_ids = torch.as_tensor(nodes, dtype=torch.long, device=dev)
        self.values = solver.tensor(basis)
        self.count = basis.shape[1]
        lookup = np.full(len(xy), len(nodes), dtype=int)
        lookup[nodes] = np.arange(len(nodes))
        patch = (lookup[cells] < len(nodes)).any(axis=1)
        self.cell_ids = torch.as_tensor(np.flatnonzero(patch), dtype=torch.long, device=dev)
        shape = np.vstack((basis, np.zeros(self.count)))[lookup[cells[patch]]]
        dx = np.einsum('eij,ei->ej', shape, solver.dx[self.cell_ids].cpu().numpy())
        dy = np.einsum('eij,ei->ej', shape, solver.dy[self.cell_ids].cpu().numpy())
        strain = np.zeros((patch.sum(), 3, 2*self.count))
        strain[:, 0, ::2], strain[:, 1, 1::2] = dx, dy
        strain[:, 2, ::2], strain[:, 2, 1::2] = dy, dx
        self.B = torch.as_tensor(strain, dtype=torch.float64, device=dev)
        self.CB = solver.Q[self.cell_ids].double() @ self.B

    def add_to(self, displacement, load, coeffs):
        return displacement.index_add(0, self.node_ids, load*(self.values @ coeffs))

    @torch.no_grad()
    def solve_elastic(self, solver, bases, damage, load):
        """Minimize the elastic energy in the local spline coordinates at fixed damage."""
        loc = self.cell_ids
        dq = damage[solver.conn[loc]] @ solver.N.T
        weight = solver.area[loc].double() * ((1-dq).double().square().mean(1) + 1e-10)
        eps = torch.stack([solver.strain_gradient(base)[0][loc] for base in bases], dim=-1).double() / load
        flat = self.B.reshape(-1, 2*self.count)
        weighted = self.CB * weight[:, None, None]
        gram = (flat.T @ weighted.reshape(-1, 2*self.count)).cpu().numpy()
        rhs = -torch.einsum('eik,eij->kj', weighted, eps).cpu().numpy()
        scale = np.sqrt(np.diag(gram))
        eig, modes = np.linalg.eigh((gram + gram.T) / (2*scale[:, None]*scale[None, :]))
        ok = eig > 1e-9 * eig[-1]
        reduced = modes[:, ok]
        a = (reduced @ ((reduced.T @ (rhs/scale[:, None])) / eig[ok, None])) / scale[:, None]
        if not np.isfinite(a).all():
            raise FloatingPointError('Nonfinite elastic spline coefficients')
        return solver.tensor(a.T.reshape(-1, self.count, 2)), int(ok.sum())
