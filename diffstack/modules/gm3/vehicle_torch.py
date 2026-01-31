import torch
import torch.nn as nn
from typing import List
from diffstack.modules.gm3.tire_torch import TireTorch
from diffstack.modules.gm3 import constants

class VehicleTorch(nn.Module):
    """PyTorch-enabled vehicle model with learnable parameters"""
    
    def __init__(self, m, lf, lr, w, Iz, h_cg, tires: List[TireTorch], can_lean=False):
        super().__init__()
        
        # Fixed vehicle parameters (geometry - known values)
        self.m = torch.tensor(m, dtype=torch.float32)  # Mass - fixed
        self.lf = torch.tensor(lf, dtype=torch.float32)  # Front axle distance - fixed
        self.lr = torch.tensor(lr, dtype=torch.float32)  # Rear axle distance - fixed
        self.w = torch.tensor(w, dtype=torch.float32)  # Width - fixed
        self.h_cg = torch.tensor(h_cg, dtype=torch.float32)  # CG height - fixed

        # Learnable vehicle parameter: moment of inertia
        self._raw_Iz = nn.Parameter(torch.log(torch.expm1(torch.tensor(max(Iz - 1e-6, 1e-6), dtype=torch.float32))))

        self.tires = nn.ModuleList(tires)
        self.can_lean = can_lean

        # Learnable coefficients
        self.align_gain = nn.Parameter(torch.tensor(0.1))
        self.r_damp = nn.Parameter(torch.tensor(0.5))
        self.l_damp = nn.Parameter(torch.tensor(15.0))  # Roll damping coefficient
        self.gamma = torch.tensor(0.0, dtype=torch.float32)

    @property
    def Iz(self):
        """Learnable moment of inertia (positive via softplus)"""
        return nn.functional.softplus(self._raw_Iz) + 1e-6

    def load_transfer(self, vx, vy, r, g=9.81):
        """Calculate vertical loads on each tire"""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        
        # Constrain parameters to physically reasonable ranges
        m = torch.clamp(self.m, constants.MIN_MASS, constants.MAX_MASS)
        lf = self.lf
        lr = self.lr
        h_cg = torch.clamp(self.h_cg, constants.MIN_H_CG, constants.MAX_H_CG)
        L = lf + lr
        
        ax = vy * r
        ay = -vx * r
        
        g_tensor = torch.tensor(g, dtype=dtype, device=device)
        max_load_transfer = m * g_tensor * 0.02
        L_safe = torch.maximum(L, torch.tensor(0.5, dtype=dtype, device=device))
        longitudinal_lt_raw = m * ax * h_cg / L_safe
        longitudinal_lt = torch.clamp(longitudinal_lt_raw, -max_load_transfer, max_load_transfer)
        
        Fz_list = []
        frontCount = sum(1 for t in self.tires if t.x > 0)
        rearCount = len(self.tires) - frontCount
        
        min_fz = torch.tensor(5, dtype=dtype, device=device)
        for tire in self.tires:
            if tire.x > 0:
                static_load = (m * g_tensor * lr / L) / max(frontCount, 1)
                Fz = torch.maximum(static_load - longitudinal_lt / max(frontCount, 1), min_fz)
            else:
                static_load = (m * g_tensor * lf / L) / max(rearCount, 1)
                Fz = torch.maximum(static_load + longitudinal_lt / max(rearCount, 1), min_fz)
            Fz_list.append(Fz)
        
        return Fz_list
    
    def apply_steering(self, delta):
        """Calculate differentiable steering angles for each tire (Ackermann geometry)"""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        
        lf = torch.clamp(self.lf, 0.5, 3.0)
        lr = torch.clamp(self.lr, 0.5, 3.0)
        L = lf + lr
        
        delta_max_deg = 45.0  # Max steering angle in degrees
        delta_max = torch.tensor(delta_max_deg * (torch.pi / 180.0), 
                             device=delta.device, 
                             dtype=delta.dtype)
    
        delta_safe = delta_max * torch.tanh(delta / delta_max)

        delta_list = []
        for tire in self.tires:
            if tire.steerable:
                tire_y = torch.tensor(float(tire.y), dtype=dtype, device=device)

                # Ackermann steering: tire_delta = atan( (L * tan(delta)) / (L - tire_y * tan(delta)) )
                
                tan_d = torch.tan(delta_safe)
                numerator = L * tan_d
                denominator = L - tire_y * tan_d
                
                # Safeguard: prevent division by zero
                eps_denom = torch.tensor(1e-6, dtype=dtype, device=device)
                # Use a more robust safeguard
                denom_abs = torch.abs(denominator)
                denominator_safe = torch.where(
                    denom_abs > eps_denom,
                    denominator,
                    torch.where(
                        denominator >= 0,
                        eps_denom,
                        -eps_denom
                    )
                )
                
                tire_delta = torch.atan(numerator / denominator_safe)
                
                # Check for NaN
                if torch.isnan(tire_delta).any():
                    print(f"[VehicleTorch.apply_steering] NaN in tire_delta for tire {tire.y}")
                    print(f"  delta_safe={delta_safe}, tan_d={tan_d}")
                    print(f"  L={L}, tire_y={tire_y}")
                    print(f"  numerator={numerator}, denominator={denominator}")
                    print(f"  denominator_safe={denominator_safe}")
                    raise ValueError("NaN in Ackermann steering calculation")
            else:
                tire_delta = torch.tensor(0.0, dtype=dtype, device=device)
                
            delta_list.append(tire_delta)
            
        # Debug: Check for NaN in delta_list
        for i, d in enumerate(delta_list):
            if torch.isnan(d).any():
                print(f"[VehicleTorch.apply_steering] NaN in delta_list[{i}]")
                print(f"  Tire steerable={self.tires[i].steerable}, y={self.tires[i].y}")
                raise ValueError(f"NaN in steering angle for tire {i}")
        
        return delta_list
    
    def apply_lean(self, vx, r, gamma, gamma_dot, m, h_cg):
        """Calculates roll acceleration (gamma_ddot) based on moments."""
        # Centripetal acceleration (v^2/R)
        ay = vx * r 
        g = 9.81
        
        # Torque: Centrifugal Overturning - Gravity Restoring
        # Mx = m * ay * h * cos(gamma) - m * g * h * sin(gamma)
        Mx = (m * ay * h_cg * torch.cos(gamma)) - (m * g * h_cg * torch.sin(gamma))
        
        # Roll inertia (simplified as point mass at height h)
        Ix = m * (h_cg**2) + 1e-6
        
        # Use learnable roll damping (clamp to positive values)
        l_damp = torch.clamp(self.l_damp, min=0.1, max=100.0)
        
        gamma_ddot = (Mx - l_damp * gamma_dot) / Ix
        return gamma_ddot
    
    def forward(self, vx, vy, r, gamma, gamma_dot, omega, delta, dt):
        """Single timestep forward pass with dynamic lean"""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        # 1. Clamp inputs and parameters
        vx = torch.clamp(vx, min=0.1, max=50.0)
        vy = torch.clamp(vy, min=-10.0, max=10.0)
        r = torch.clamp(r, min=-5.0, max=5.0)
        
        m = torch.clamp(self.m, constants.MIN_MASS, constants.MAX_MASS)
        Iz = torch.clamp(self.Iz, constants.MIN_IZ, constants.MAX_IZ)
        h_cg = torch.clamp(self.h_cg, 0.1, 1.5)

        # 2. Update tires with current lean angle BEFORE force calculation
        if self.can_lean:
            gamma = torch.clamp(gamma, min=-1.0, max=1.0)
        else:
            gamma = torch.tensor(0.0, dtype=dtype, device=device)

        # 3. Geometric and Load Pre-calculations
        Fz_list = self.load_transfer(vx, vy, r)
        delta_list = self.apply_steering(delta)

        # Initialize accumulators with batch shape from input
        batch_shape = vx.shape
        Fx_total = torch.zeros(batch_shape, dtype=dtype, device=device)
        Fy_total = torch.zeros(batch_shape, dtype=dtype, device=device)
        Mz_total = torch.zeros(batch_shape, dtype=dtype, device=device)
        
        # 4. Tire Force Loop
        for i, tire in enumerate(self.tires):
            Fx_tire, Fy_tire, Mz_tire, delta_tire = tire(vx, vy, r, omega, delta_list[i], gamma, Fz_list[i], self.lf + self.lr)
            
            # Debug: Check for NaN in tire forces
            if torch.isnan(Fx_tire).any() or torch.isnan(Fy_tire).any():
                print(f"[VehicleTorch] NaN detected in tire {i} forces!")
                print(f"  Inputs: vx={vx}, vy={vy}, r={r}, omega={omega}, delta={delta_list[i]}, gamma={gamma}")
                print(f"  Fz={Fz_list[i]}, L={self.lf + self.lr}")
                print(f"  Fx_tire has {torch.isnan(Fx_tire).sum()} NaN, Fy_tire has {torch.isnan(Fy_tire).sum()} NaN")
                raise ValueError(f"NaN in tire {i} forces")
            
            # Transform tire forces to body frame
            cos_d = torch.cos(delta_tire)
            sin_d = torch.sin(delta_tire)
            Fx_body = Fx_tire * cos_d - Fy_tire * sin_d
            Fy_body = Fx_tire * sin_d + Fy_tire * cos_d

            # Moment arm calculation
            Mz_cg = self.align_gain * Mz_tire + float(tire.x) * Fy_body - float(tire.y) * Fx_body
        
            Fx_total += Fx_body
            Fy_total += Fy_body
            Mz_total += Mz_cg

        # 5. Dynamic Lean Integration
        if self.can_lean:
            gamma_ddot = self.apply_lean(vx, r, gamma, gamma_dot, m, h_cg)
            
            # Semi-implicit Euler integration
            next_gamma_dot = gamma_dot + gamma_ddot * dt
            next_gamma = gamma + next_gamma_dot * dt
            
            # Smooth Differentiable Clamp (approx 45 degrees)
            max_l = torch.tensor(0.78, device=device, dtype=dtype)
            next_gamma = max_l * torch.tanh(next_gamma / max_l)
        else:
            next_gamma = gamma
            next_gamma_dot = gamma_dot

        # 6. Accelerations
        ax_body = Fx_total / m + vy * r
        ay_body = Fy_total / m - vx * r
        r_dot = Mz_total / Iz - self.r_damp * r
        
        # Clamp accelerations to prevent explosion
        ax_body = torch.clamp(ax_body, min=-50.0, max=50.0)
        ay_body = torch.clamp(ay_body, min=-50.0, max=50.0)
        r_dot = torch.clamp(r_dot, min=-10.0, max=10.0)

        return ax_body, ay_body, r_dot, next_gamma, next_gamma_dot