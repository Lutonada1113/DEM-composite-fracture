"""Launch one paper case with the author's ChebyKAN and a fixed T3 mesh."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from fixed_triangle import DEFAULT_DRIVE_FRACTION, ROOT, TriangleSolver, cq


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, writer):
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as handle:
        writer(handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def write_curve(out,rows):
    if not rows:
        return
    tmp=out/'force.csv.tmp'
    with tmp.open('w',newline='',encoding='utf8') as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out/'force.csv')


def final_map(out,solver):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
    image=ax.tripcolor(*solver.xy.T,solver.elements,solver.alpha_history.cpu().numpy(),
                       shading='gouraud',vmin=0,vmax=1,cmap='coolwarm')
    ax.set(aspect='equal',xlabel='x (mm)',ylabel='y (mm)')
    fig.colorbar(image,ax=ax,label='Damage')
    fig.savefig(out/'damage_final.png',dpi=220)
    plt.close(fig)


def check(solver,case):
    history=solver.initial_history()
    disp=case['load_mm'][0]
    fields=solver.fields(disp)
    energy=solver.components(fields,history)
    loss=solver.loss_total(history,disp)
    loss.backward()
    for p in solver.network.parameters():
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise FloatingPointError('Invalid gradient')
    if not all(torch.isfinite(value) for value in energy.values()):
        raise FloatingPointError('Invalid energy or reaction')
    assert (fields[:,2]>=solver.alpha_history).all() and (fields[:,2]<=1).all()
    mask=solver.distance==0
    torch.testing.assert_close(fields[:,:2][mask],(disp*solver.lift)[mask])
    assert (solver.next_history(fields,history)>=history).all()
    print(f"CHECK PASS | {len(solver.xy)} nodes, {len(solver.elements)} T3 elements, "
          f"{len(case['load_mm'])} load increments, first loss {loss.item():.6g}")


def timing(info):
    samples = np.asarray(info['cuda_samples']).reshape(-1, 3)
    mean = samples.mean(axis=0) if len(samples) else (0.,0.,0.)
    return dict(optimize_s=info['seconds'], sampled_epochs=len(samples),
                mean_sample_forward_s=float(mean[0]), mean_sample_backward_s=float(mean[1]),
                mean_sample_rprop_s=float(mean[2]))


@torch.no_grad()
def equilibrium_residual(solver, fields):
    eps = solver.strain_gradient(fields)[0]
    dq = fields[:,2][solver.conn] @ solver.N.T
    g = (1-dq).square().mean(1) + cq.conf.k_residual
    sx, sy, tau = (torch.bmm(solver.Q, eps.unsqueeze(2)).squeeze(2)
                   * (solver.area*g)[:,None]).T
    rx = solver.dx*sx[:,None] + solver.dy*tau[:,None]
    ry = solver.dx*tau[:,None] + solver.dy*sy[:,None]
    residual = fields.new_zeros((len(fields),2))
    residual.index_add_(0, solver.conn.reshape(-1), torch.stack((rx,ry),dim=-1).reshape(-1,2))
    return float(residual[solver.distance != 0].abs().max())


def run(solver,args,case,material):
    out=args.output.resolve() if args.output else ROOT/'results'/args.case
    out.mkdir(parents=True,exist_ok=True)
    config=dict(case_id=args.case,case=case,material=material,mesh_sha256=digest(solver.mesh_path),
                solver='ChebyKAN-fixed-T3-dynamic-modal-v6',drive=args.drive_penalty,seed=args.seed,
                drive_fraction=solver.drive_fraction,
                history_columns=['total'] if solver.total_history else ['fiber_tension','matrix_tension','shear'],
                network_layers=list(cq.conf.kan_layers), chebyshev_degree=cq.conf.chebyshev_degree,
                trainable_parameters=sum(p.numel() for p in solver.network.parameters()),
                alpha_grad_penalty=cq.conf.alpha_grad_penalty,
                gpu=torch.cuda.get_device_name() if args.device=='cuda' else None,
                torch_version=str(torch.__version__),
                crack_opening=False,
                code_sha256={name:digest(ROOT/name) for name in
                             ('fixed_triangle.py','run_paper.py','crack_opening.py','ChebyKAN_Q4/ChebyKAN_Q4_Adaptive.py',
                              'ChebyKAN_Q4/ChebyKAN_Q4_Aniso.py','ChebyKAN_Q4/composite/dsolve.py')})
    config_file=out/'run.json'
    ckpt=out/'checkpoint.pt'
    if args.resume:
        if not config_file.is_file() or json.loads(config_file.read_text(encoding='utf8'))!=config:
            raise ValueError('Resume requires the same case, mesh, source, seed, drive fraction and penalty settings')
    else:
        if any(out.iterdir()):
            raise FileExistsError(f'Output directory is nonempty: {out}. Use --resume or another --output.')
        config_file.open('x',encoding='utf8').close()
        atomic(config_file,lambda h:h.write(json.dumps(config,indent=2,ensure_ascii=False).encode('utf8')))
    opt=cq.optimizer_for(solver)
    deadline=time.monotonic()+args.budget
    history=solver.initial_history()
    rows=[]
    stop_step=len(case['load_mm'])
    peak=0.
    if args.resume and ckpt.is_file():
        state=torch.load(ckpt,map_location='cpu',weights_only=True)
        solver.network.load_state_dict(state['network'])
        opt.load_state_dict(state['optimizer'])
        solver.alpha_history=state['damage'].to(solver.inp.device)
        restored=state.get('history_modes')
        if restored is None or restored.shape != history.shape:
            raise ValueError('This checkpoint uses a different history definition or mesh.')
        history=restored.to(solver.inp.device)
        rows,peak,stop_step=state['rows'],state['peak'],state['stop_step']
        write_curve(out,rows)
    else:
        info=cq.optimize(solver,None,0.,opt,deadline,pretrain=True)
        atomic(out/'pretraining.json',lambda h:h.write(json.dumps(timing(info),indent=2).encode()))

    def checkpoint():
        state=dict(network=solver.network.state_dict(),optimizer=opt.state_dict(),rows=rows,
                   history_modes=history,damage=solver.alpha_history,stop_step=stop_step,peak=peak)
        atomic(ckpt,lambda h:torch.save(state,h))

    if not ckpt.is_file():
        checkpoint()
    last_requested = args.until_step or len(case['load_mm'])
    for step in range(len(rows)+1,last_requested+1):
        if step>stop_step:
            break
        step_start=time.monotonic()
        load=case['load_mm'][step-1]
        if solver.drive:
            with torch.no_grad():
                initial_strain=solver.strain_gradient(solver.fields(load))[0]
                initial_target=solver.drive_target(initial_strain,history)
        info=cq.optimize(solver,history,load,opt,deadline)
        with torch.no_grad():
            fields=solver.fields(load)
            e=solver.components(fields,history)
            if not torch.isfinite(fields).all() or not all(torch.isfinite(v) for v in e.values()):
                raise FloatingPointError(f'Nonfinite accepted candidate at step {step}')
            if solver.drive:
                final_strain=solver.strain_gradient(fields)[0]
                delta=solver.drive_target(final_strain,history)-initial_target
                target_rms=float(((solver.area*delta.square().mean(1)).sum()/solver.area.sum()).sqrt())
            history=solver.next_history(fields,history)
            solver.alpha_history=fields[:,2].clone()
        reaction=float(e['force'])
        extra=case['stop_extra_steps']
        if extra is not None and step>=case.get('earliest_stop_step',1) and peak>0 and reaction<.5*peak:
            stop_step=min(stop_step,step+extra)
        peak=max(peak,reaction)
        row=dict(step=step,U_mm=load,force_N=reaction,force_2E_over_U_N=2*float(e['elastic'])/load,
                 max_damage=float(solver.alpha_history.max()),epochs=info['epochs'],
                 loss=info['loss'],**{k:float(e[k]) for k in ('elastic','fracture','penalty','smooth','rigid')})
        row.update(timing(info))
        row['force_residual_inf_N'] = equilibrium_residual(solver, fields)
        if solver.drive:
            row['drive_target_rms_change']=target_rms
        nodal = fields.cpu().numpy()
        opening_status = ''
        if solver.notch is not None:
            notch = solver.notch
            cod, = notch.vertical_openings(solver.xy, nodal[:, 1], [notch.probe_distance])
            row.update(cod_probe_x_mm=float(notch.tip[0]-notch.probe_distance),
                       cod_y_mm=float(cod), cod_over_U=float(cod/load),
                       d_tip=float(nodal[notch.face_ids[0][-1], 2]))
            opening_status = f", COD/U={row['cod_over_U']:.6g}, d_tip={row['d_tip']:.6g}"
        if solver.slot is not None:
            slot=solver.slot
            cod=slot.opening(solver.xy,nodal[:,1])
            row.update(cod_probe_x_mm=slot.root_x-slot.probe_distance,
                       cod_y_mm=cod,cod_over_U=cod/load,
                       d_notch_root_max=float(nodal[slot.root_ids,2].max()))
            opening_status = f", COD/U={cod/load:.6g}, d_root={row['d_notch_root_max']:.6g}"
        element_total=history.sum(dim=1)
        save_start=time.monotonic()
        atomic(out/f'step_{step:03}.npz',lambda h:np.savez_compressed(
            h,fields=nodal,**{('H_total' if solver.total_history else 'H_modes'):history.cpu().numpy()},H_element=element_total.cpu().numpy(),
            H=solver.nodal_history_for_output(element_total).cpu().numpy(),load=load))
        row['snapshot_s'] = time.monotonic()-save_start
        row['step_s'] = time.monotonic()-step_start
        rows.append(row)
        checkpoint()
        write_curve(out,rows)
        print(f"Accepted {step}/{len(case['load_mm'])}: U={load:.7g} mm, "
              f"F={reaction:.6g} N, max(d)={row['max_damage']:.5f}{opening_status}",flush=True)
    if len(rows) >= stop_step:
        final_map(out,solver)


def main():
    database=json.loads((ROOT/'paper_cases.json').read_text(encoding='utf8'))
    cases=database['cases']
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',nargs='?',choices=cases)
    p.add_argument('--list',action='store_true')
    p.add_argument('--check',action='store_true',help='Initialize the actual case and check one backward pass')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--drive-penalty',choices=['on','off'],default='on')
    p.add_argument('--drive-fraction', type=float, default=DEFAULT_DRIVE_FRACTION,
                   help='Multiplier for the strain-dependent reference damage (0 to 1; default 0.9)')
    p.add_argument('--until-step', type=int, help='Pause after accepting this step; --resume can continue the run')
    p.add_argument('--output',type=Path)
    p.add_argument('--seed',type=int,default=cq.conf.seed)
    p.add_argument('--layers',type=int,nargs='+',default=cq.conf.kan_layers)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--budget',type=float,default=36000,help='Wall-time budget per invocation, seconds')
    args=p.parse_args()
    if args.list:
        for name,v in cases.items():
            print(f"{name:28} {v['mesh']}")
        return
    if not args.case:
        p.error('Supply a case or --list')
    if args.device=='cuda' and not torch.cuda.is_available():
        p.error('CUDA is unavailable; select a GPU runtime or pass --device cpu')
    if not np.isfinite(args.budget) or args.budget<=0:
        p.error('Budget must be positive and finite')
    if not 0 <= args.drive_fraction <= 1:
        p.error('--drive-fraction must be between 0 and 1')
    cq.conf.device=args.device
    if len(args.layers)<3 or args.layers[0]!=2 or args.layers[-1]!=3 or min(args.layers)<=0:
        p.error('--layers must specify positive widths from 2 inputs to 3 outputs')
    cq.conf.kan_layers=args.layers
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    case=cases[args.case]
    if args.until_step is not None and not 1 <= args.until_step <= len(case['load_mm']):
        p.error(f"--until-step must be between 1 and {len(case['load_mm'])}")
    material=database['materials'][case['family']]
    solver=TriangleSolver(case,material,args.device,drive=args.drive_penalty=='on',
                          drive_fraction=args.drive_fraction)
    print(args.case, '|', case['mesh'], '|', args.device, flush=True)
    if solver.drive:
        print(f'Dynamic drive target fraction = {solver.drive_fraction:g}', flush=True)
    if solver.slot is not None:
        print('Rectangular SENT slot | width=0.015 mm | root x=0 mm | COD probe x=-0.05 mm', flush=True)
    if solver.notch is not None:
        notch = solver.notch
        print("Edge notch | "
              f"tip={notch.tip} mm | COD probe x={notch.tip[0]-notch.probe_distance:.7g} mm", flush=True)
    if args.check:
        check(solver,case)
    else:
        run(solver,args,case,material)


if __name__=='__main__':
    main()
