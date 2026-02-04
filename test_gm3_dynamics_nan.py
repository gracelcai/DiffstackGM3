#!/usr/bin/env python3
"""
Test script to verify GM3 dynamics don't accumulate NaN values.

This script tests the vehicle dynamics over multiple timesteps with various
control inputs to ensure numerical stability.
"""

import torch
import sys
import numpy as np
from pathlib import Path

# Add the diffstack module to path
sys.path.insert(0, str(Path(__file__).parent))

from diffstack.modules.gm3.typical_vehicles import create_bicycle
from diffstack.modules.gm3_dynamics_functions import GM3Dynamics


def test_dynamics_no_nan(num_steps=100, dt=0.05, device='cpu'):
    """Test that dynamics don't produce NaN over multiple timesteps."""
    
    print("="*70)
    print("Testing GM3 Dynamics for NaN Accumulation")
    print("="*70)
    
    # Create vehicle and dynamics
    print("\n1. Creating bicycle vehicle model...")
    vehicle = create_bicycle()
    vehicle = vehicle.to(device)
    
    print("   Vehicle parameters:")
    print(f"   - Mass: {vehicle.m.item():.2f} kg")
    print(f"   - Wheelbase (lf+lr): {(vehicle.lf + vehicle.lr).item():.2f} m")
    print(f"   - Iz (yaw inertia): {vehicle.Iz.item():.4f} kg*m^2")
    print(f"   - Ix (roll inertia): {vehicle.Ix.item():.4f} kg*m^2")
    print(f"   - align_gain: {vehicle.align_gain.item():.4f}")
    print(f"   - r_damp: {vehicle.r_damp.item():.4f}")
    
    # Create dynamics wrapper
    dyn = GM3Dynamics(dt=dt, vehicle=vehicle)
    print(f"\n2. Created GM3Dynamics with dt={dt}s")
    
    # Initialize state: [x_pos, y_pos, heading, vx]
    # Start with moderate speed and zero other states
    x = torch.tensor([[0.0, 0.0, 0.0, 5.0]], device=device, dtype=torch.float32)
    print(f"\n3. Initial state: x_pos=0, y_pos=0, heading=0, vx=5 m/s")
    
    nan_detected = False
    inf_detected = False
    step_nan_detected = []
    
    print(f"\n4. Running {num_steps} steps of dynamics...\n")
    print(f"{'Step':<6} {'vx (m/s)':<12} {'vy (m/s)':<12} {'r (rad/s)':<12} {'Status':<15}")
    print("-" * 60)
    
    for step in range(num_steps):
        # Vary control inputs over time
        # Oscillate steering and acceleration
        t = step * dt
        omega_desired = 0.5 * np.sin(2 * np.pi * t / 10.0)  # Sinusoidal yaw rate command
        a = 0.5 + 0.3 * np.cos(2 * np.pi * t / 15.0)  # Varying acceleration
        
        u = torch.tensor([[omega_desired, a]], device=device, dtype=torch.float32)
        
        # Forward dynamics
        try:
            x_next = dyn(x, u)
        except Exception as e:
            print(f"Step {step}: Exception during dynamics: {e}")
            nan_detected = True
            step_nan_detected.append(step)
            break
        
        # Check for NaN and Inf
        has_nan = torch.isnan(x_next).any().item()
        has_inf = torch.isinf(x_next).any().item()
        
        if has_nan or has_inf:
            nan_detected = True
            if has_nan:
                inf_detected = False
                step_nan_detected.append(step)
            else:
                inf_detected = True
        
        # Extract state components for display
        x_pos, y_pos, heading, vx = x_next[0].tolist()
        
        # Expand to full 8D state to get vy and r
        x_8d = dyn.expand_state_4d_to_8d(x_next)
        _, _, _, vx_8d, vy, r, _, _ = x_8d[0].tolist()
        
        status = "OK"
        if has_nan:
            status = "NAN DETECTED!"
        elif has_inf:
            status = "INF DETECTED!"
        
        # Print every Nth step to avoid clutter
        if step % max(1, num_steps // 10) == 0 or has_nan or has_inf:
            print(f"{step:<6} {vx:<12.6f} {vy:<12.6f} {r:<12.6f} {status:<15}")
        
        x = x_next
    
    print("-" * 60)
    
    # Final state
    x_pos, y_pos, heading, vx = x[0].tolist()
    x_8d = dyn.expand_state_4d_to_8d(x)
    _, _, _, vx_8d, vy, r, gamma, gamma_dot = x_8d[0].tolist()
    
    print(f"\n5. Final state after {num_steps} steps:")
    print(f"   Position: ({x_pos:.2f}, {y_pos:.2f}) m")
    print(f"   Heading: {heading:.4f} rad ({heading*180/np.pi:.2f} deg)")
    print(f"   Velocity: vx={vx:.4f}, vy={vy:.6f} m/s")
    print(f"   Yaw rate: r={r:.6f} rad/s")
    print(f"   Roll: gamma={gamma:.6f} rad, gamma_dot={gamma_dot:.6f} rad/s")
    
    # Summary
    print("\n" + "="*70)
    if nan_detected:
        print(f"FAILED: NaN detected at steps: {step_nan_detected}")
        return False
    elif inf_detected:
        print("FAILED: Inf detected during dynamics")
        return False
    else:
        print(f"SUCCESS: Dynamics ran for {num_steps} steps without NaN/Inf")
        return True


def test_edge_cases(device='cpu'):
    """Test dynamics with edge case scenarios."""
    
    print("\n" + "="*70)
    print("Testing Edge Cases")
    print("="*70)
    
    vehicle = create_bicycle()
    vehicle = vehicle.to(device)
    dyn = GM3Dynamics(dt=0.05, vehicle=vehicle)
    
    test_cases = [
        ("Very low velocity (0.1 m/s)", torch.tensor([[0.0, 0.0, 0.0, 0.1]], device=device, dtype=torch.float32)),
        ("Zero velocity (0.0 m/s)", torch.tensor([[0.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)),
        ("High velocity (20 m/s)", torch.tensor([[0.0, 0.0, 0.0, 20.0]], device=device, dtype=torch.float32)),
        ("Large steering command", torch.tensor([[0.0, 0.0, 0.0, 5.0]], device=device, dtype=torch.float32)),
    ]
    
    all_passed = True
    
    for test_name, x_init in test_cases:
        print(f"\nTesting: {test_name}")
        x = x_init.clone()
        
        passed = True
        for step in range(20):
            # Different control for each case
            if "steering" in test_name:
                omega_desired = 2.0  # Large steering
                a = 0.5
            else:
                omega_desired = 0.3
                a = 0.2
            
            u = torch.tensor([[omega_desired, a]], device=device, dtype=torch.float32)
            
            try:
                x = dyn(x, u)
                if torch.isnan(x).any() or torch.isinf(x).any():
                    print(f"  Step {step}: NaN/Inf detected")
                    passed = False
                    all_passed = False
                    break
            except Exception as e:
                print(f"  Step {step}: Exception: {e}")
                passed = False
                all_passed = False
                break
        
        if passed:
            vx = x[0, 3].item()
            print(f"  ✓ PASSED (final vx={vx:.4f} m/s)")
        else:
            print(f"  ✗ FAILED")
    
    return all_passed


def test_parameter_gradients(device='cpu'):
    """Test that gradients can flow through dynamics (not required but good to check)."""
    
    print("\n" + "="*70)
    print("Testing Parameter Gradients")
    print("="*70)
    
    vehicle = create_bicycle()
    vehicle = vehicle.to(device)
    
    # Enable gradient tracking
    for param in vehicle.parameters():
        param.requires_grad = True
    
    dyn = GM3Dynamics(dt=0.05, vehicle=vehicle)
    
    print("\nTesting gradient flow through dynamics...")
    
    x = torch.tensor([[0.0, 0.0, 0.0, 5.0]], device=device, dtype=torch.float32, requires_grad=False)
    u = torch.tensor([[0.3, 0.5]], device=device, dtype=torch.float32, requires_grad=False)
    
    try:
        x_next = dyn(x, u)
        
        # Compute a simple loss
        loss = x_next.sum()
        loss.backward()
        
        # Check if gradients are valid
        param_count = 0
        has_valid_grad = False
        has_nan_grad = False
        
        for name, param in vehicle.named_parameters():
            if param.grad is not None:
                param_count += 1
                if torch.isnan(param.grad).any():
                    has_nan_grad = True
                    print(f"  NaN gradient detected in {name}")
                elif not torch.isinf(param.grad).any():
                    has_valid_grad = True
        
        print(f"\nParameter gradients:")
        print(f"  - Total parameters with gradients: {param_count}")
        print(f"  - Has valid gradients: {has_valid_grad}")
        print(f"  - Has NaN gradients: {has_nan_grad}")
        
        if has_valid_grad and not has_nan_grad:
            print("  ✓ PASSED - Gradients are valid")
            return True
        else:
            print("  ✗ FAILED - Gradient issues detected")
            return False
            
    except Exception as e:
        print(f"  ✗ FAILED with exception: {e}")
        return False


if __name__ == "__main__":
    # Determine device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    # Run tests
    test1_passed = test_dynamics_no_nan(num_steps=200, dt=0.05, device=device)
    test2_passed = test_edge_cases(device=device)
    test3_passed = test_parameter_gradients(device=device)
    
    # Final summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Main dynamics test: {'✓ PASSED' if test1_passed else '✗ FAILED'}")
    print(f"Edge cases test: {'✓ PASSED' if test2_passed else '✗ FAILED'}")
    print(f"Parameter gradients test: {'✓ PASSED' if test3_passed else '✗ FAILED'}")
    print("="*70)
    
    # Exit with appropriate code
    if test1_passed and test2_passed and test3_passed:
        print("\n✓ All tests PASSED!")
        sys.exit(0)
    else:
        print("\n✗ Some tests FAILED!")
        sys.exit(1)
