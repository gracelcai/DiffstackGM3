import torch
import torch.nn as nn
import torch.nn.functional as F

from diffstack.modules.gm3 import constants

class TireTorch(nn.Module):
    """PyTorch-enabled tire model with learnable parameters"""
    
    def __init__(self, x, y, R, mu, cp, a, gamma, steerable, driven, can_lean):
        super().__init__()
        self.x = x
        self.y = y
        
        # Helper to create learnable positive parameters via softplus
        def init_raw(val: float, eps: float = 1e-6):
            t = max(val - eps, 1e-6)
            # For large values, softplus(x) ≈ x, so use x directly to avoid overflow
            if t > 20:
                return nn.Parameter(torch.tensor(t, dtype=torch.float32))
            return nn.Parameter(torch.log(torch.expm1(torch.tensor(t, dtype=torch.float32))))

        # Fixed parameters
        self._R = torch.tensor(R, dtype=torch.float32)  # Wheel radius - fixed, known value

        # Learnable parameters: mu, cp, a
        self.raw_mu = init_raw(mu)
        self.raw_cp = init_raw(cp)
        self.raw_a = init_raw(a)

        self._eps_pos = 1e-6
        
        self.gamma = gamma
        self.steerable = steerable
        self.driven = driven
        self.can_lean = can_lean
        
        self.EPS_VX = 1e-3

    def positive(self, x, eps=1e-6):
        return F.softplus(x) + eps

    @property
    def R(self):
        return self._R  # Fixed, not learnable

    @property
    def mu(self):
        return self.positive(self.raw_mu, self._eps_pos)

    @property
    def cp(self):
        return self.positive(self.raw_cp, self._eps_pos)

    @property
    def a(self):
        return self.positive(self.raw_a, self._eps_pos)
        
    def body_to_tire_velocities(self, delta, vx_body, vy_body, r_body):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        vx_p = vx_body
        vy_p = vy_body + r_body * self.x

        # Convert delta to tensor if needed
        if not isinstance(delta, torch.Tensor):
            delta_tensor = torch.tensor(delta, dtype=dtype, device=device)
        else:
            delta_tensor = delta.to(dtype=dtype, device=device)

        cos_delta = torch.cos(delta_tensor)
        sin_delta = torch.sin(delta_tensor)

        vx_tire = vx_p * cos_delta + vy_p * sin_delta
        vy_tire = -vx_p * sin_delta + vy_p * cos_delta

        return vx_tire, vy_tire
    
    def slip_calculations(self, vx_body, vy_body, r_body, omega, delta):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        vx_tire, vy_tire = self.body_to_tire_velocities(delta, vx_body, vy_body, r_body)
        
        eps_vx = torch.tensor(self.EPS_VX, dtype=dtype, device=device)
        denom = torch.maximum(torch.abs(vx_tire), eps_vx)
        
        kappa = (self.R * omega - vx_tire) / denom
        alpha = torch.atan2(vy_tire, torch.maximum(torch.abs(vx_tire), denom))

        kappa_clamped = torch.clamp(kappa, -0.999, 1000.0)
        one_plus_kappa = 1 + kappa_clamped
        
        alpha_clamped = torch.clamp(alpha, -1.0, 1.0)
        tan_alpha = torch.tan(alpha_clamped)
        tan_alpha = torch.clamp(tan_alpha, -10.0, 10.0)
        
        sigma_x = -kappa_clamped / one_plus_kappa
        sigma_y = tan_alpha / one_plus_kappa
        
        sigma_x = torch.clamp(sigma_x, -2.0, 2.0)
        sigma_y = torch.clamp(sigma_y, -2.0, 2.0)
        
        return sigma_x, sigma_y, alpha
    
    def brush_tire_forces(self, sigma_x, sigma_y, Fz, L, alpha, delta_tire, gamma):
        # 1. Smoothly constrain parameters using softplus/tanh instead of hard clamp
        mu = 0.1 + 1.9 * torch.sigmoid(self.mu) 
        cp = self.positive(self.raw_cp, self._eps_pos)  # Remove bounds on cp
        a = 0.01 + 0.99 * torch.sigmoid(self.a)

        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        
        # 2. Use sqrt for smooth absolute value/minimums
        eps_fz = torch.tensor(1e-6, dtype=dtype, device=device)
        Fz_clamped = torch.sqrt(Fz**2 + eps_fz**2)
        
        theta_y = (2 * cp * a * a) / (3 * mu * Fz_clamped)
        
        # 3. Smooth 'sign' and 'abs' for can_lean logic
        sign_alpha = torch.tanh(alpha * 10.0) 
        abs_alpha = torch.sqrt(alpha**2 + 1e-6)

        if self.can_lean:
            R_e = self.R  # Effective rolling radius
            # Safeguard: avoid division by zero when delta is near 0
            delta_min = 1e-3
            delta_safe = torch.sign(delta_tire + 1e-8) * torch.clamp(torch.abs(delta_tire), min=delta_min)
            tan_delta = torch.tan(delta_safe)
            r_turn = L / (torch.abs(tan_delta) + 1e-6)
            epsilon_gamma = 0.1  # Camber influence factor

            # Turn slip with proper sign handling (smooth approximation)
            smooth_sign = torch.tanh(delta_safe * 100.0)  # Smooth approximation of sign
            phi_spin = -smooth_sign / (r_turn + 1e-6) + (1 - epsilon_gamma) * torch.sin(gamma) / R_e
            denominator = 1 - a * phi_spin * theta_y * torch.tanh(alpha * 10.0)
            # Smooth reciprocal to avoid division by zero
            denominator_abs = torch.sqrt(denominator**2 + 1e-12)
            denominator_safe = torch.where(denominator_abs > 1e-6, denominator, torch.tanh(denominator * 1e6) * 1e-6)
            theta_y_star = theta_y / denominator_safe
        else:
            theta_y_star = theta_y

        # 4. Smooth total slip calculation
        eps_sigma = torch.tensor(1e-8, dtype=dtype, device=device)
        sigma = torch.sqrt(sigma_x**2 + sigma_y**2 + eps_sigma)
        sigma_sl = 1.0 / torch.sqrt(theta_y_star**2 + eps_sigma)
        
        # 5. Critical point transition between adhesion and sliding
        t = theta_y_star * sigma
        F_adhesion = mu * Fz_clamped * t * (3 - 3 * t + t**2)
        F_sliding = mu * Fz_clamped
        
        # Steepness controls how 'hard' the transition is (e.g., 20.0 is a good start)
        steepness = 20.0 
        gate = torch.sigmoid(steepness * (sigma - sigma_sl))
        F_total = (1 - gate) * F_adhesion + gate * F_sliding

        # 6. Smooth force components
        inv_sigma = 1.0 / sigma
        Fx = -F_total * sigma_x * inv_sigma
        Fy = -F_total * sigma_y * inv_sigma
        
        # Clamp tire forces to prevent explosion
        Fx = torch.clamp(Fx, min=-10000, max=10000)
        Fy = torch.clamp(Fy, min=-10000, max=10000)
        
        # 7. Smooth Self-Aligning Torque
        Mz_val = -mu * Fz_clamped * a * theta_y_star * sigma_y * (1 - 3*t + 3*t**2 - t**3)
        # Only apply Mz during adhesion (smoothly)
        Mz = (1 - gate) * Mz_val 
        Mz = torch.clamp(Mz, min=-1000, max=1000)
        
        return Fx, Fy, Mz
    
    def forward(self, vx_body, vy_body, r_body, omega, delta, gamma, Fz, L):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        if self.steerable:
            if isinstance(delta, torch.Tensor):
                delta_tire = delta.to(dtype=dtype, device=device)
            else:
                delta_tire = torch.tensor(delta, dtype=dtype, device=device)
        else:
            delta_tire = torch.tensor(0.0, dtype=dtype, device=device)

        # driven wheels: use commanded omega
        # non-driven wheels: calculate free-rolling omega from tire velocity
        if self.driven:
            omega_tire = omega
        else:
            vx_tire, _ = self.body_to_tire_velocities(delta_tire, vx_body, vy_body, r_body)
            eps_vx = torch.tensor(self.EPS_VX, dtype=dtype, device=device)
            omega_tire = vx_tire / torch.maximum(self.R, eps_vx)

        sigma_x, sigma_y, alpha = self.slip_calculations(vx_body, vy_body, r_body, omega_tire, delta_tire)

        if torch.isnan(sigma_x).any() or torch.isnan(sigma_y).any():
            sigma_x = torch.where(torch.isnan(sigma_x), torch.tensor(0.0, dtype=dtype, device=device), sigma_x)
            sigma_y = torch.where(torch.isnan(sigma_y), torch.tensor(0.0, dtype=dtype, device=device), sigma_y)
        
        
        Fx, Fy, Mz = self.brush_tire_forces(sigma_x, sigma_y, Fz, L, alpha, delta_tire, gamma)

        # print(f"Fx: {Fx}, Fy: {Fy}: Mz: {Mz}")

        return Fx, Fy, Mz, delta_tire