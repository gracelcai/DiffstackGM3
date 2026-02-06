import numpy as np
import torch
from typing import Dict, Iterable, Optional, Union, Any, Tuple, List

from diffstack.utils.utils import angle_wrap
from diffstack.modules.dynamics_functions import LinearizedDynamics
from diffstack.modules.gm3.vehicle_torch import VehicleTorch


class GM3Dynamics(LinearizedDynamics):
    """
    GM3 (bicycle model with tire dynamics) dynamics using VehicleTorch.
    
        State: [x_p, y_p, phi, v] - compatible with unicycle (4D for external interface)
            Internally expands to [x_p, y_p, phi, vx, vy, r, gamma, gamma_dot] for vehicle dynamics
    Control: [omega, a] - yaw rate (rad/s), acceleration (m/s^2)
    
    Note: Internally converts unicycle-style controls (omega, a) to GM3 inputs (delta, omega_wheel)
          and manages 6D state internally while maintaining 4D external interface.
    """
    
    def __init__(self, dt: float, vehicle: VehicleTorch, wheelbase: float = None):
        super().__init__()
        self.dt = dt
        self.vehicle = vehicle
        # Calculate wheelbase from vehicle parameters
        if wheelbase is None:
            self.wheelbase = (vehicle.lf + vehicle.lr).item()
        else:
            self.wheelbase = wheelbase
        
        # Track internal 8D state for state carryover WITHIN a single rollout
        self._last_x_8d = None
    
    def expand_state_4d_to_8d(self, x_4d):
        """
        Expand 4D unicycle state to 8D GM3 state.
        
        Args:
            x_4d: [batch, 4] - [x_p, y_p, phi, v]
            
        Returns:
            x_8d: [batch, 8] - [x_p, y_p, phi, vx, vy, r, gamma, gamma_dot]
        """
        device = x_4d.device
        dtype = x_4d.dtype
        
        x_p, y_p, phi, v = torch.unbind(x_4d, dim=-1)
        
        if self._last_x_8d is not None and self._last_x_8d.shape[0] == x_4d.shape[0]:
            is_valid = ~(torch.isnan(self._last_x_8d).any(dim=-1) | torch.isinf(self._last_x_8d).any(dim=-1))
            
            if is_valid.any():
                # Reuse vx, vy, r, gamma, gamma_dot from last timestep for samples that were valid
                _, _, _, vx_prev, vy_prev, r_prev, gamma_prev, gamma_dot_prev = torch.unbind(self._last_x_8d, dim=-1)
                
                vx = torch.where(is_valid, vx_prev, v)
                vy = torch.where(is_valid, vy_prev, torch.zeros_like(v, device=device, dtype=dtype))
                r = torch.where(is_valid, r_prev, torch.zeros_like(v, device=device, dtype=dtype))
                gamma = torch.where(is_valid, gamma_prev, torch.zeros_like(v, device=device, dtype=dtype))
                gamma_dot = torch.where(is_valid, gamma_dot_prev, torch.zeros_like(v, device=device, dtype=dtype))
            else:
                vx = v
                vy = torch.zeros_like(v, device=device, dtype=dtype)
                r = torch.zeros_like(v, device=device, dtype=dtype)
                gamma = torch.zeros_like(v, device=device, dtype=dtype)
                gamma_dot = torch.zeros_like(v, device=device, dtype=dtype)
        else:
            vx = v
            vy = torch.zeros_like(v, device=device, dtype=dtype)
            r = torch.zeros_like(v, device=device, dtype=dtype)
            gamma = torch.zeros_like(v, device=device, dtype=dtype)
            gamma_dot = torch.zeros_like(v, device=device, dtype=dtype)

        return torch.stack([x_p, y_p, phi, vx, vy, r, gamma, gamma_dot], dim=-1)
    
    def compress_state_8d_to_4d(self, x_8d):
        """
        Compress 8D GM3 state to 4D unicycle state.
        
        Args:
            x_8d: [batch, 8] - [x_p, y_p, phi, vx, vy, r, gamma, gamma_dot]
            
        Returns:
            x_4d: [batch, 4] - [x_p, y_p, phi, v]
        """
        x_p, y_p, phi, vx, vy, r, gamma, gamma_dot = torch.unbind(x_8d, dim=-1)
        
        # Compute speed from velocity components
        v = torch.sqrt(vx**2 + vy**2)
        
        return torch.stack([x_p, y_p, phi, v], dim=-1)
        
    def convert_unicycle_to_gm3_controls(self, vx, vy, r, omega_desired, a):
        """
        Convert unicycle-style controls to GM3 inputs.
        
        Args:
            vx: longitudinal velocity (m/s)
            vy: lateral velocity (m/s)
            r: current yaw rate (rad/s)
            omega_desired: desired yaw rate (rad/s) [unicycle control]
            a: acceleration (m/s^2) [unicycle control]
            
        Returns:
            delta: steering angle (rad) [GM3 control]
            omega_wheel: wheel angular velocity (rad/s) [GM3 control]
        """
        device = vx.device
        dtype = vx.dtype
        
        # Clamp controls to reasonable limits
        omega_desired = torch.clamp(omega_desired, min=-3.0, max=3.0)
        a = torch.clamp(a, min=-6.0, max=6.0)
        
        # Calculate current speed (magnitude of velocity)
        v = torch.sqrt(vx**2 + vy**2)
        
        # Convert yaw rate to steering angle using bicycle model
        # omega = v * tan(delta) / L  =>  delta = atan(omega * L / v)
        eps = torch.tensor(1e-3, dtype=dtype, device=device)
        v_safe = torch.maximum(torch.abs(v), eps)
        
        # Use desired yaw rate to calculate steering
        delta = torch.atan2(omega_desired * self.wheelbase, v_safe)
        
        # Clamp steering angle to realistic limits (±35 degrees)
        max_steering = torch.tensor(0.610865, dtype=dtype, device=device)  # ~35 degrees
        delta = max_steering * torch.tanh(delta / max_steering)
        
        # For wheel angular velocity: map acceleration to desired speed
        # v_next = v + a * dt, then omega_wheel = v_next / R
        tire_radius = self.vehicle.tires[0].R.to(device=device, dtype=dtype)
        tire_radius_safe = torch.maximum(tire_radius, torch.tensor(0.01, dtype=dtype, device=device))
        v_next = torch.clamp(v + a * self.dt, min=0.0, max=50.0)
        omega_wheel = v_next / tire_radius_safe
        # Clamp wheel speed to reasonable limits
        omega_wheel = torch.clamp(omega_wheel, min=-200.0, max=200.0)

        # Final safety: remove NaN/Inf
        delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
        omega_wheel = torch.nan_to_num(omega_wheel, nan=0.0, posinf=200.0, neginf=-200.0)
        
        return delta, omega_wheel
    
    def dyn_fn(self, x, u, return_grad=False):
        """
        Forward dynamics using vehicle model.
        
        Args:
            x: [batch, 4] - [x_p, y_p, phi, v] (unicycle state)
            u: [batch, 2] - [omega, a] (yaw rate, acceleration)
            return_grad: whether to return gradients
            
        Returns:
            next_x: [batch, 4] - next state (unicycle state)
            g_state: [batch, 4, 4] - gradient wrt state (if return_grad=True)
            g_control: [batch, 4, 2] - gradient wrt control (if return_grad=True)
        """
        device = x.device
        dtype = x.dtype
        
        # Check for NaN in inputs - if present, the MPC solver has failed
        if torch.isnan(x).any():
            print(f"[GM3Dynamics.dyn_fn] NaN in state x!")
            print(f"  x has {torch.isnan(x).sum()} NaN values")
            # Return safe fallback state (no motion)
            return x.clone()
        
        if torch.isnan(u).any():
            print(f"[GM3Dynamics.dyn_fn] NaN in control u!")
            print(f"  u has {torch.isnan(u).sum()} NaN values")
            # Replace NaN controls with zero (no motion)
            u = torch.where(torch.isnan(u), torch.zeros_like(u), u)
        
        # Expand 4D state to 8D for internal dynamics
        x_8d = self.expand_state_4d_to_8d(x)

        x_p, y_p, phi, vx, vy, r, gamma, gamma_dot = torch.unbind(x_8d, dim=-1)
        omega_desired, a = torch.unbind(u, dim=-1)
        
        # Clamp velocities to reasonable bounds before processing
        # This prevents the integration from exploding
        vx = torch.clamp(vx, min=-50.0, max=50.0)  # ±50 m/s = ±180 km/h
        vy = torch.clamp(vy, min=-10.0, max=10.0)   # ±10 m/s lateral
        r = torch.clamp(r, min=-5.0, max=5.0)        # ±5 rad/s yaw rate
        omega_desired, a = torch.unbind(u, dim=-1)
        
        # Convert unicycle controls to GM3 controls
        delta, omega_wheel = self.convert_unicycle_to_gm3_controls(vx, vy, r, omega_desired, a)
        
        # Get accelerations from vehicle model
        ax_body, ay_body, r_dot, gamma_next, gamma_dot_next = self.vehicle(
            vx, vy, r, gamma, gamma_dot, omega_wheel, delta, self.dt
        )
        
        # Integrate velocities with clamping to prevent explosion
        vx_next = torch.clamp(vx + ax_body * self.dt, min=-50.0, max=50.0)
        vy_next = torch.clamp(vy + ay_body * self.dt, min=-10.0, max=10.0)
        r_next = torch.clamp(r + r_dot * self.dt, min=-5.0, max=5.0)
        
        # Integrate position in global frame
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        
        # Global velocity: [vx * cos(phi) - vy * sin(phi), vx * sin(phi) + vy * cos(phi)]
        vx_global = vx * cos_phi - vy * sin_phi
        vy_global = vx * sin_phi + vy * cos_phi
        
        x_p_next = x_p + vx_global * self.dt
        y_p_next = y_p + vy_global * self.dt
        phi_next = angle_wrap(phi + r * self.dt)
        
        next_x_8d = torch.stack(
            [x_p_next, y_p_next, phi_next, vx_next, vy_next, r_next, gamma_next, gamma_dot_next],
            dim=-1
        )
        
        # Store 8D state for next timestep WITHIN this rollout
        self._last_x_8d = next_x_8d.detach()

        # Compress back to 4D state (drops r, gamma, gamma_dot, but phi already updated)
        next_x = self.compress_state_8d_to_4d(next_x_8d)
        
        # Final safety check for NaN in output
        if torch.isnan(next_x).any():
            print(f"[GM3Dynamics.dyn_fn] NaN in output state!")
            print(f"  next_x_8d: {next_x_8d}")
            print(f"  ax_body={ax_body}, ay_body={ay_body}, r_dot={r_dot}")
            # Return current state instead of NaN state
            return x.clone()
        
        if return_grad:
            # Compute numerical gradients for 4D state space
            eps = 1e-5
            g_state = torch.zeros(*x.shape[:-1], 4, 4, device=device, dtype=dtype)
            g_control = torch.zeros(*x.shape[:-1], 4, 2, device=device, dtype=dtype)
            
            # Gradient wrt state
            for i in range(4):
                x_pert = x.clone()
                x_pert[..., i] += eps
                next_x_pert = self.dyn_fn(x_pert, u, return_grad=False)
                grad = (next_x_pert - next_x) / eps
                # Sanitize gradient - replace NaN/Inf with identity-like (1.0 on diagonal, 0 off-diagonal)
                if torch.isnan(grad).any() or torch.isinf(grad).any():
                    grad = torch.nan_to_num(grad, nan=(1.0 if i < 4 else 0.0), posinf=10.0, neginf=-10.0)
                    grad = torch.clamp(grad, min=-100.0, max=100.0)
                g_state[..., :, i] = grad
            
            # Gradient wrt control
            for i in range(2):
                u_pert = u.clone()
                u_pert[..., i] += eps
                next_x_pert = self.dyn_fn(x, u_pert, return_grad=False)
                grad = (next_x_pert - next_x) / eps
                # Sanitize gradient - replace NaN/Inf with small values
                if torch.isnan(grad).any() or torch.isinf(grad).any():
                    grad = torch.nan_to_num(grad, nan=0.0, posinf=1.0, neginf=-1.0)
                    grad = torch.clamp(grad, min=-100.0, max=100.0)
                g_control[..., :, i] = grad
            
            # Final check: if gradients still contain NaN, print warning
            if torch.isnan(g_state).any() or torch.isnan(g_control).any():
                print(f"[GM3Dynamics.dyn_fn] WARNING: NaN in computed gradients!")
                print(f"  g_state NaN: {torch.isnan(g_state).sum()}, g_control NaN: {torch.isnan(g_control).sum()}")
                g_state = torch.nan_to_num(g_state, nan=0.0)
                g_control = torch.nan_to_num(g_control, nan=0.0)
                # Replace with identity for state, zeros for control
                for b in range(g_state.shape[0] if g_state.ndim > 2 else 1):
                    if g_state.ndim > 2:
                        g_state[b] = torch.eye(4, device=device, dtype=dtype)
                    else:
                        g_state = torch.eye(4, device=device, dtype=dtype).unsqueeze(0)
            
            return next_x, g_state, g_control
        else:
            return next_x
    
    def forward(self, x, u):
        """Forward pass for single timestep."""
        squeeze = x.ndimension() == 1
        if squeeze:
            x = x.unsqueeze(0)
            u = u.unsqueeze(0)
        
        assert x.ndimension() == 2
        assert x.shape[0] == u.shape[0]
        assert u.ndimension() == 2
        
        state = self.dyn_fn(x, u)
        
        if squeeze:
            state = state.squeeze(0)
        
        return state
    
    def linearized(self, x, u, diff):
        """Linearize trajectory for MPC."""
        # Reset state carryover at START of new trajectory rollout
        self._last_x_8d = None
        
        grad_x_list = []
        grad_u_list = []
        T = u.shape[0]
        x_unroll = [x[0]]
        
        for t in range(T - 1):
            new_x, grad_x, grad_u = self.dyn_fn(x_unroll[-1], u[t], return_grad=True)
            grad_x_list.append(grad_x)
            grad_u_list.append(grad_u)
            x_unroll.append(new_x)
        
        grad_x = torch.stack(grad_x_list, dim=0)
        grad_u = torch.stack(grad_u_list, dim=0)
        x_unroll = torch.stack(x_unroll, dim=0)
        
        F = torch.cat((grad_x, grad_u), dim=-1)
        f = x_unroll[1:] - torch.matmul(grad_x, x_unroll[:-1].unsqueeze(-1)).squeeze(-1) - torch.matmul(grad_u, u[:-1].unsqueeze(-1)).squeeze(-1)
        
        if not diff:
            F = F.detach()
            f = f.detach()
        
        return F, f
    
    def linearized_autodiff(self, x, u, diff):
        """Linearize using autodiff."""
        # Reset state carryover at START of new trajectory rollout
        self._last_x_8d = None
        
        dynamics = self.dyn_fn
        T = u.shape[0]
        
        with torch.enable_grad():
            x_init = x[0]
            x = [x_init]
            F, f = [], []
            
            for t in range(T):
                if t < T - 1:
                    xt = torch.autograd.Variable(x[t], requires_grad=True)
                    ut = torch.autograd.Variable(u[t], requires_grad=True)
                    new_x = dynamics(xt, ut)
                    
                    # Linear dynamics approximation
                    Rt, St = [], []
                    for j in range(new_x.shape[1]):  # n_state
                        Rj, Sj = torch.autograd.grad(
                            new_x[:, j].sum(), [xt, ut],
                            retain_graph=True)
                        if not diff:
                            Rj, Sj = Rj.data, Sj.data
                        Rt.append(Rj)
                        St.append(Sj)
                    
                    Rt = torch.stack(Rt, dim=1)
                    St = torch.stack(St, dim=1)
                    
                    Ft = torch.cat((Rt, St), 2)
                    F.append(Ft)
                    
                    if not diff:
                        xt, ut, new_x = xt.data, ut.data, new_x.data
                    ft = new_x - Rt.bmm(xt.unsqueeze(2)).squeeze(2) - St.bmm(ut.unsqueeze(2)).squeeze(2)
                    f.append(ft)
                
                if t < T - 1:
                    x.append(new_x if not new_x.requires_grad else new_x.detach())
            
            F = torch.stack(F, 0)
            f = torch.stack(f, 0)
            if not diff:
                F, f = list(map(torch.autograd.Variable, [F, f]))
            
            return F, f


def gm3_dyn_fn(x: Union[torch.Tensor, np.ndarray],
               u: Union[torch.Tensor, np.ndarray],
               vehicle: VehicleTorch,
               dt: float,
               ret_np: bool = False,
               wheelbase: float = None):
    """
    Standalone GM3 dynamics function.
    
    Args:
        x: [..., 8] - [x_p, y_p, phi, vx, vy, r, gamma, gamma_dot]
        u: [..., 2] - [omega, a] (yaw rate, acceleration)
        vehicle: VehicleTorch model instance
        dt: timestep
        ret_np: return as numpy array
        wheelbase: vehicle wheelbase (if None, computed from vehicle.lf + vehicle.lr)
        
    Returns:
        next_x: [..., 8] - next state
    """
    x_p = torch.as_tensor(x[..., 0])
    y_p = torch.as_tensor(x[..., 1])
    phi = torch.as_tensor(x[..., 2])
    vx = torch.as_tensor(x[..., 3])
    vy = torch.as_tensor(x[..., 4])
    r = torch.as_tensor(x[..., 5])
    gamma = torch.as_tensor(x[..., 6])
    gamma_dot = torch.as_tensor(x[..., 7])
    omega_desired = torch.as_tensor(u[..., 0])
    a = torch.as_tensor(u[..., 1])
    
    device = x_p.device
    dtype = x_p.dtype
    
    # Calculate wheelbase
    if wheelbase is None:
        wheelbase = (vehicle.lf + vehicle.lr).item()
    
    # Convert unicycle controls to GM3 controls
    v = torch.sqrt(vx**2 + vy**2)
    eps = torch.tensor(1e-3, dtype=dtype, device=device)
    v_safe = torch.maximum(torch.abs(v), eps)
    
    # Convert yaw rate to steering angle
    delta = torch.atan2(omega_desired * wheelbase, v_safe)
    max_steering = torch.tensor(0.785, dtype=dtype, device=device)  # ~45 degrees
    delta = torch.clamp(delta, -max_steering, max_steering)
    
    # Convert to wheel angular velocity
    tire_radius = vehicle.tires[0].R
    omega_wheel = v_safe / tire_radius
    
    # Get accelerations from vehicle model
    ax_body, ay_body, r_dot, gamma_next, gamma_dot_next = vehicle(
        vx, vy, r, gamma, gamma_dot, omega_wheel, delta, dt
    )
    
    # Integrate velocities
    vx_next = vx + ax_body * dt
    vy_next = vy + ay_body * dt
    r_next = r + r_dot * dt
    
    # Integrate position in global frame
    cos_phi = torch.cos(phi)
    sin_phi = torch.sin(phi)
    
    vx_global = vx * cos_phi - vy * sin_phi
    vy_global = vx * sin_phi + vy * cos_phi
    
    x_p_next = x_p + vx_global * dt
    y_p_next = y_p + vy_global * dt
    phi_next = angle_wrap(phi + r * dt)
    
    next_x = torch.stack(
        [x_p_next, y_p_next, phi_next, vx_next, vy_next, r_next, gamma_next, gamma_dot_next],
        dim=-1
    )
    
    if ret_np:
        return next_x.numpy()
    else:
        return next_x
