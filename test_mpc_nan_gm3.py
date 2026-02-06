#!/usr/bin/env python3
"""
MPC NaN diagnostic for GM3 dynamics.

Runs a small MPC solve with GM3 dynamics and LinearCost1, and prints where
NaNs appear (controls, dynamics linearization, or cost quadratic approx).
"""

import sys
from pathlib import Path
import torch
import numpy as np

# Add repo to path
sys.path.insert(0, str(Path(__file__).parent))

from diffstack.modules.gm3.typical_vehicles import create_bicycle
from diffstack.modules.gm3_dynamics_functions import GM3Dynamics
from diffstack.modules.planners.mpc_utils.trajcost_mpc import TrajCostMPC
from diffstack.modules.cost_functions.cost_selector import get_cost_object


def _nan_stats(name: str, tensor: torch.Tensor) -> bool:
    has_nan = torch.isnan(tensor).any().item()
    has_inf = torch.isinf(tensor).any().item()
    if has_nan or has_inf:
        print(f"[NaNCheck] {name}: nan={torch.isnan(tensor).sum().item()} inf={torch.isinf(tensor).sum().item()} shape={tuple(tensor.shape)}")
        return True
    return False


class DebugGM3Dynamics(GM3Dynamics):
    def dyn_fn(self, x, u, return_grad=False):
        if _nan_stats("dyn_fn.x_in", x):
            pass
        if _nan_stats("dyn_fn.u_in", u):
            pass
        out = super().dyn_fn(x, u, return_grad=return_grad)
        if return_grad:
            next_x, gx, gu = out
            _nan_stats("dyn_fn.next_x", next_x)
            _nan_stats("dyn_fn.gx", gx)
            _nan_stats("dyn_fn.gu", gu)
        else:
            _nan_stats("dyn_fn.next_x", out)
        return out

    def linearized(self, x, u, diff):
        F, f = super().linearized(x, u, diff)
        _nan_stats("linearized.F", F)
        _nan_stats("linearized.f", f)
        return F, f


class DebugCostWrapper(torch.nn.Module):
    def __init__(self, cost):
        super().__init__()
        self.cost = cost

    def forward(self, xu, cost_inputs, keep_components=False):
        out = self.cost.forward(xu, cost_inputs, keep_components=keep_components)
        if torch.isnan(out).any() or torch.isinf(out).any():
            _nan_stats("cost.forward", out)
        return out

    def approx_quadratic(self, x, u, cost_inputs, diff=True):
        C, c = self.cost.approx_quadratic(x, u, cost_inputs, diff=diff)
        _nan_stats("cost.C", C)
        _nan_stats("cost.c", c)
        return C, c


def build_dummy_cost_inputs(T, batch, device):
    # Lanes: (T, batch, 3) -> x, y, heading
    lanes = torch.zeros(T, batch, 3, device=device)
    # Goals: (batch, 2)
    goal = torch.zeros(batch, 2, device=device)

    # Prediction inputs for collision term
    # mus: (N_pred, pred_h, batch, K, 2), probs: (N_pred, batch, K)
    K = 1
    N_pred = 1
    pred_h = T - 1
    mus = torch.zeros(N_pred, pred_h, batch, K, 2, device=device)
    probs = torch.zeros(N_pred, batch, K, device=device)

    gt_neighbors = None
    extra = None
    return (gt_neighbors, mus, probs, goal, lanes, extra)


def main():
    torch.manual_seed(7)
    np.random.seed(7)
    torch.autograd.set_detect_anomaly(True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Horizon and batch
    T = 8
    batch = 8
    n_state = 4
    n_ctrl = 2

    # Build dynamics
    vehicle = create_bicycle().to(device)
    dyn = DebugGM3Dynamics(dt=0.1, vehicle=vehicle)

    # Control constraints (omega, a)
    u_lower = torch.tensor([-2.0, -4.0], device=device).view(1, 1, 2).expand(T, batch, 2)
    u_upper = torch.tensor([2.0, 4.0], device=device).view(1, 1, 2).expand(T, batch, 2)

    # Cost
    cost = get_cost_object("corl_default_angle_fix", control_limits=(u_lower, u_upper), is_trainable=False, device=device)
    cost = DebugCostWrapper(cost)

    # MPC
    mpc = TrajCostMPC(
        n_state=n_state,
        n_ctrl=n_ctrl,
        T=T,
        u_lower=u_lower,
        u_upper=u_upper,
        lqr_iter=10,
        grad_method=0,
        verbose=0,
        n_batch=batch,
        exit_unconverged=False,
        detach_unconverged=True,
    ).to(device)

    # Initial state batch: x, y, heading, v
    x_init = torch.zeros(batch, n_state, device=device)
    x_init[:, 3] = 3.0 + 0.5 * torch.randn(batch, device=device)

    cost_inputs = build_dummy_cost_inputs(T, batch, device)

    print("Running MPC...")
    try:
        x, u, costs = mpc(x_init, cost, dyn, cost_inputs, return_converged=False, return_iters=False)
        _nan_stats("mpc.x_out", x)
        _nan_stats("mpc.u_out", u)
        print("MPC run completed.")
    except Exception as exc:
        print(f"MPC run failed: {exc}")
        raise


if __name__ == "__main__":
    main()
