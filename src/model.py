from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistanceMeasurementModel(nn.Module):
    def __init__(self, d_in: int, method: str = "closest", topk: int | None = None, radius: float | None = None):
        super().__init__()
        if method == "topk":
            assert topk is not None
        if method == "radius":
            assert radius is not None

        self.method = method
        self.topk = topk
        self.radius = radius
        self.w = nn.Parameter(torch.ones(d_in))
        self.lamda = nn.Parameter(torch.ones([]) * 0.01)
        self.w_norm = None
        self.num_selected_arch = None

    def forward(self, x_b: torch.Tensor, x_a: torch.Tensor, y_a: torch.Tensor, return_sim: bool = False):
        x_a = x_a.unsqueeze(0)
        x_b = x_b.unsqueeze(1)

        w = F.softmax(self.w, dim=-1) * x_a.shape[-1]
        self.w_norm = w.detach()

        dist = ((x_b - x_a) ** 2 * w).sum(dim=-1)
        sim = (1.0 / (dist + 1e-9)) * self.lamda

        if return_sim:
            return sim

        if self.method == "all":
            sim_norm = F.softmax(sim, dim=-1)
            self.num_selected_arch = torch.ones(sim.shape[0], device=sim.device) * sim.shape[1]
        elif self.method == "closest":
            sim_norm = F.softmax(sim, dim=-1)
            _, max_a_ids = sim_norm.max(dim=-1)
            x = sim_norm.detach().clone()
            x[torch.arange(len(x), device=sim.device), max_a_ids] = 0
            x = sim_norm - x
            x[torch.arange(len(x), device=sim.device), max_a_ids] += 1 - sim_norm.max(dim=-1).values.detach()
            sim_norm = x
            self.num_selected_arch = torch.ones(sim.shape[0], device=sim.device)
        elif self.method == "topk":
            _, topk_ind = sim.topk(self.topk, dim=-1)
            masked = torch.ones_like(sim) * -1e9
            row_ids = torch.arange(len(sim), device=sim.device).view(len(sim), 1)
            masked[row_ids, topk_ind] = sim[row_ids, topk_ind]
            sim_norm = F.softmax(masked, dim=-1)
            self.num_selected_arch = torch.ones(sim.shape[0], device=sim.device) * self.topk
        elif self.method == "radius":
            sim_norm = F.softmax(sim, dim=-1)
            mask = sim_norm > self.radius
            top1_ind = sim_norm.max(dim=-1).indices
            invalid_sample_ind = torch.where(mask.sum(dim=-1) == 0)[0]
            mask[invalid_sample_ind, top1_ind[invalid_sample_ind]] = True
            sim_masked = sim.clone()
            sim_masked[~mask] = -1e9
            sim_norm = F.softmax(sim_masked, dim=-1)
            self.num_selected_arch = mask.sum(dim=-1)
        else:
            raise NotImplementedError(f"Not implemented method: {self.method}")

        if torch.any(torch.isnan(sim_norm)):
            raise RuntimeError("NaN detected in similarity weights")

        return sim_norm @ y_a


class NN(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, 100), nn.ReLU(), nn.Linear(100, 1))
        self.w = self.w_norm = 1.0

    def forward(self, x_b: torch.Tensor, x_a: torch.Tensor, y_a: torch.Tensor):
        return self.mlp(x_b)
