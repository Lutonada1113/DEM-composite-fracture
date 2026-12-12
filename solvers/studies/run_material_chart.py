"""Ply-oriented coordinate used by the verification A3 panel of Figure 5."""

import math

import torch

import run_paper


LAYERS = [3, 128, 128, 64, 3]


class MaterialChartSolver(run_paper.TriangleSolver):
    def __init__(self, case, material, *args, **kwargs):
        super().__init__(case, material, *args, **kwargs)
        x = self.inp[:, 0]
        offset = torch.zeros_like(x)
        boundaries = material['x_boundaries']
        for left, right, angle in zip(boundaries, boundaries[1:], material['plies_deg']):
            offset += (x - left).clamp(0., right - left) * math.tan(math.radians(angle))
        height = self.inp[:, 1].max() - self.inp[:, 1].min()
        transverse = (self.network_xy[:, 1] - offset / height) * .5
        self.network_xy = torch.column_stack((self.network_xy, transverse))
        run_paper.cq.conf.kan_layers = LAYERS


if __name__ == '__main__':
    network = run_paper.cq.ChebyKANNetwork
    run_paper.cq.ChebyKANNetwork = lambda: network(layer_sizes=LAYERS)
    run_paper.TriangleSolver = MaterialChartSolver
    run_paper.main()
