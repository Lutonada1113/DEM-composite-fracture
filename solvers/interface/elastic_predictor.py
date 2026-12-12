"""Elastic predictions at the preceding accepted phase field."""
import copy
import time

import torch

from fixed_triangle import cq


def warm_splines(solver, load, optimizer):
    """Start the joint solve with an elastic projection onto the local spline basis."""
    with torch.no_grad():
        network = solver.network
        out = network(solver.network_xy)
        base = solver.displacement(load, out, network, include_spline=False)
        current = solver.displacement(load, out, network)
        before = float(solver.elastic_energy(current, solver.alpha_history))
        solved, rank = solver.spline.solve_elastic(solver, [base], solver.alpha_history, load)
        improved = solver.spline.add_to(base, load, solved[0])
        after = float(solver.elastic_energy(improved, solver.alpha_history))
        if not torch.isfinite(solved).all():
            raise FloatingPointError('Nonfinite spline warm start')
        if after <= before:
            network.spline_coeffs.copy_(solved[0])
            optimizer.state.pop(network.spline_coeffs, None)
        else:
            after = before
    return dict(spline_rank=rank, spline_elastic_before=before, spline_elastic_after=after)


def predict(solver, history, load, iterations, deadline, optimizer=None):
    """Train a temporary elastic network and freeze its target for the current step."""
    original = solver.network
    network = copy.deepcopy(original)
    damage = solver.alpha_history.detach()
    opt = torch.optim.LBFGS(network.parameters(), max_iter=iterations,
                           max_eval=2*iterations, history_size=15, line_search_fn='strong_wolfe')
    evals = 0

    def displacement(net):
        return solver.displacement(load, net(solver.network_xy), net)

    def closure():
        nonlocal evals
        if time.monotonic() >= deadline:
            raise cq.IncompleteStep('elastic prediction reached the wall-time budget')
        opt.zero_grad(set_to_none=True)
        loss = torch.log10(solver.elastic_energy(displacement(network), damage) + 1e-12)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite elastic predictor objective')
        loss.backward()
        evals += 1
        return loss

    with torch.no_grad():
        u0 = displacement(original)
        before = float(solver.elastic_energy(u0, damage))
    opt.step(closure)
    with torch.no_grad():
        u = displacement(network)
        after = float(solver.elastic_energy(u, damage))
        if not torch.isfinite(u).all() or after > before:
            u, after = u0, before
        else:
            # Transferring the scalar amplitude leaves the shared network's damage unchanged.
            if optimizer is not None:
                a = original.notch_opening_amplitude
                previous = a.clone()
                a.copy_(network.notch_opening_amplitude)
                if solver.elastic_energy(displacement(original), damage) <= before:
                    optimizer.state.pop(a, None)
                else:
                    a.copy_(previous)
        strain = solver.strain_gradient(u)[0]
        solver.frozen_target = solver.drive_target(strain, history).detach()
    return u, dict(predictor_evaluations=evals, predictor_elastic_before=before,
                   predictor_elastic_after=after)
