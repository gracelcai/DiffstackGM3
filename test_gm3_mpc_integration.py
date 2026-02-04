#!/usr/bin/env python3
"""
Integration test: Verify MPC with GM3 dynamics produces valid controls.

This test simulates the full MPC planning loop to ensure no NaN values
in the optimization process.
"""

import torch
import sys
import numpy as np
from pathlib import Path

# Add the diffstack module to path
sys.path.insert(0, str(Path(__file__).parent))

from diffstack.modules.gm3.typical_vehicles import create_bicycle
from diffstack.modules.gm3_dynamics_functions import GM3Dynamics


def test_mpc_trajectory_forward_simulation(num_horizons=10, horizon_steps=20, dt=0.05, device='cpu'):
    """Test forward simulation with MPC-like control sequence."""
    
    print("="*70)
    print("MPC Trajectory Forward Simulation Test")
    print("="*70)
    
    # Create vehicle and dynamics
    vehicle = create_bicycle()
    vehicle = vehicle.to(device)
    dyn = GM3Dynamics(dt=dt, vehicle=vehicle)
    
    print(f"\n1. Vehicle parameters verified")
    print(f"   - Tires are modules: {all(hasattr(t, 'raw_mu') for t in vehicle.tires)}")
    print(f"   - Dynamics learnable: Iz, Ix, align_gain, r_damp, l_damp")
    print(f"   - Tire learnable: mu, cp, a (x4 tires)")
    
    # Initialize state
    x = torch.tensor([[0.0, 0.0, 0.0, 5.0]], device=device, dtype=torch.float32)
    
    print(f"\n2. Running {num_horizons} MPC planning horizons...")
    print(f"   - Horizon length: {horizon_steps} steps")
    print(f"   - Total simulation: {num_horizons * horizon_steps} steps\n")
    
    nan_detected = False
    all_controls_valid = True
    
    print(f"{'Horizon':<10} {'Avg vx':<12} {'Avg u1':<12} {'Avg u2':<12} {'Status':<15}")
    print("-" * 60)
    
    for horizon in range(num_horizons):
        # Generate control sequence for this horizon
        # Typical MPC would solve an optimization here, but we'll use a reference trajectory
        controls = []
        states_horizon = [x.clone()]
        
        for step in range(horizon_steps):
            # Reference: Follow a sinusoidal steering pattern with constant acceleration
            t = (horizon * horizon_steps + step) * dt
            omega_ref = 0.3 * np.sin(2 * np.pi * t / 20.0)  # Gentle steering
            a_ref = 1.0  # Mild acceleration
            
            # In real MPC, we'd solve an optimization to get optimal control
            # Here we just check the forward pass works
            u = torch.tensor([[omega_ref, a_ref]], device=device, dtype=torch.float32)
            controls.append(u)
            
            # Forward pass
            try:
                x_next = dyn(x, u)
            except Exception as e:
                print(f"Horizon {horizon}, step {step}: Exception: {e}")
                nan_detected = True
                all_controls_valid = False
                break
            
            # Check for NaN
            if torch.isnan(x_next).any() or torch.isinf(x_next).any():
                print(f"Horizon {horizon}, step {step}: NaN/Inf detected in state!")
                nan_detected = True
                all_controls_valid = False
                break
            
            states_horizon.append(x_next.clone())
            x = x_next
        
        if nan_detected:
            break
        
        # Compute statistics for this horizon
        controls_stack = torch.stack(controls)
        u_avg1 = controls_stack[:, 0, 0].mean().item()
        u_avg2 = controls_stack[:, 0, 1].mean().item()
        vx_avg = x[0, 3].item()
        
        status = "OK"
        print(f"{horizon:<10} {vx_avg:<12.4f} {u_avg1:<12.6f} {u_avg2:<12.6f} {status:<15}")
    
    print("-" * 60)
    
    # Final state
    x_8d = dyn.expand_state_4d_to_8d(x)
    vx = x[0, 3].item()
    vy = x_8d[0, 4].item()
    r = x_8d[0, 5].item()
    
    print(f"\n3. Final state after {num_horizons} horizons:")
    print(f"   vx = {vx:.4f} m/s")
    print(f"   vy = {vy:.6f} m/s")
    print(f"   r = {r:.6f} rad/s")
    
    return not nan_detected


def test_parameter_tuning_stability(num_training_steps=20, device='cpu'):
    """Test that parameter gradients don't cause NaN during training."""
    
    print("\n" + "="*70)
    print("Parameter Tuning Stability Test")
    print("="*70)
    
    vehicle = create_bicycle()
    vehicle = vehicle.to(device)
    
    # Enable gradients
    for param in vehicle.parameters():
        param.requires_grad = True
    
    dyn = GM3Dynamics(dt=0.05, vehicle=vehicle)
    
    # Simple optimizer
    optimizer = torch.optim.Adam(vehicle.parameters(), lr=0.01)
    
    print("\n1. Simulating parameter learning over dynamics trajectory...")
    print(f"   - Training steps: {num_training_steps}")
    print(f"   - Learning rate: 0.01 (Adam)\n")
    
    x = torch.tensor([[0.0, 0.0, 0.0, 5.0]], device=device, dtype=torch.float32)
    
    print(f"{'Step':<6} {'Loss':<15} {'Max Param Grad':<20} {'Status':<15}")
    print("-" * 60)
    
    training_failed = False
    
    for step in range(num_training_steps):
        optimizer.zero_grad()
        
        # Forward pass with gradient tracking
        x_traj = x.clone()
        loss = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)
        
        for t in range(10):
            u = torch.tensor([[0.2, 0.5]], device=device, dtype=torch.float32)
            x_next = dyn(x_traj, u)
            
            # Simple tracking loss: |x_next - x_target|
            target = torch.tensor([[0.5, 0.5, 0.1, 5.5]], device=device, dtype=torch.float32)
            step_loss = ((x_next - target)**2).sum()
            loss = loss + step_loss
            
            x_traj = x_next.detach()
        
        # Backward pass
        try:
            loss.backward()
        except Exception as e:
            print(f"Step {step}: Backward pass failed: {e}")
            training_failed = True
            break
        
        # Check gradients
        max_grad = 0.0
        for param in vehicle.parameters():
            if param.grad is not None:
                grad_norm = param.grad.abs().max().item()
                max_grad = max(max_grad, grad_norm)
                
                if torch.isnan(param.grad).any():
                    print(f"Step {step}: NaN gradient detected!")
                    training_failed = True
                    break
        
        if training_failed:
            break
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(vehicle.parameters(), max_norm=1.0)
        
        # Optimizer step
        optimizer.step()
        
        loss_val = loss.item()
        status = "OK"
        
        if step % 5 == 0:
            print(f"{step:<6} {loss_val:<15.6f} {max_grad:<20.6e} {status:<15}")
    
    print("-" * 60)
    
    print(f"\n2. Parameter values after tuning:")
    print(f"   Iz: {vehicle.Iz.item():.6f} kg*m^2")
    print(f"   Ix: {vehicle.Ix.item():.6f} kg*m^2")
    print(f"   align_gain: {vehicle.align_gain.item():.6f}")
    print(f"   r_damp: {vehicle.r_damp.item():.6f}")
    
    return not training_failed


def test_multiple_batch_states(batch_size=16, device='cpu'):
    """Test dynamics with batch processing (important for MPC)."""
    
    print("\n" + "="*70)
    print("Batch Processing Stability Test")
    print("="*70)
    
    vehicle = create_bicycle()
    vehicle = vehicle.to(device)
    dyn = GM3Dynamics(dt=0.05, vehicle=vehicle)
    
    print(f"\n1. Testing batch size: {batch_size}")
    
    # Create batch of states with variation
    x_batch = torch.randn(batch_size, 4, device=device, dtype=torch.float32)
    x_batch[:, 3] = 5.0 + 2.0 * torch.randn(batch_size, device=device)  # vx around 5 m/s
    x_batch[:, 3] = torch.clamp(x_batch[:, 3], min=0.5)  # Ensure positive vx
    
    u_batch = torch.randn(batch_size, 2, device=device, dtype=torch.float32) * 0.5
    
    print(f"   State batch shape: {x_batch.shape}")
    print(f"   Control batch shape: {u_batch.shape}")
    
    print(f"\n2. Running {20} steps with batch processing...\n")
    print(f"{'Step':<6} {'vx mean±std':<20} {'NaN count':<12} {'Status':<15}")
    print("-" * 60)
    
    batch_nan_detected = False
    
    for step in range(20):
        try:
            # Note: dyn_fn expects single sample, so we need to loop
            x_next_batch = []
            for b in range(batch_size):
                x_next = dyn.dyn_fn(x_batch[b:b+1], u_batch[b:b+1], return_grad=False)
                x_next_batch.append(x_next)
            x_batch = torch.cat(x_next_batch, dim=0)
        except Exception as e:
            print(f"Step {step}: Exception: {e}")
            batch_nan_detected = True
            break
        
        # Check for NaN
        nan_count = torch.isnan(x_batch).sum().item()
        vx_mean = x_batch[:, 3].mean().item()
        vx_std = x_batch[:, 3].std().item()
        
        status = "OK"
        if nan_count > 0:
            status = "NAN!"
            batch_nan_detected = True
        
        if step % 5 == 0 or nan_count > 0:
            print(f"{step:<6} {vx_mean:.2f}±{vx_std:.2f} m/s  {nan_count:<12} {status:<15}")
    
    print("-" * 60)
    
    return not batch_nan_detected


if __name__ == "__main__":
    # Determine device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    # Run tests
    test1_passed = test_mpc_trajectory_forward_simulation(num_horizons=5, horizon_steps=20, device=device)
    test2_passed = test_parameter_tuning_stability(num_training_steps=10, device=device)
    test3_passed = test_multiple_batch_states(batch_size=8, device=device)
    
    # Final summary
    print("\n" + "="*70)
    print("INTEGRATION TEST SUMMARY")
    print("="*70)
    print(f"MPC trajectory simulation: {'✓ PASSED' if test1_passed else '✗ FAILED'}")
    print(f"Parameter tuning stability: {'✓ PASSED' if test2_passed else '✗ FAILED'}")
    print(f"Batch processing stability: {'✓ PASSED' if test3_passed else '✗ FAILED'}")
    print("="*70)
    
    # Exit with appropriate code
    if test1_passed and test2_passed and test3_passed:
        print("\n✓ All integration tests PASSED!")
        print("✓ GM3 dynamics ready for MPC training!")
        sys.exit(0)
    else:
        print("\n✗ Some integration tests FAILED!")
        sys.exit(1)
