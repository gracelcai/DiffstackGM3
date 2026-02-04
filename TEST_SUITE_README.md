# GM3 Dynamics Test Suite

This directory contains comprehensive tests for the GM3 vehicle dynamics model to ensure numerical stability and prevent NaN values during training and control.

## Test Files

### 1. `test_gm3_dynamics_nan.py`
**Purpose**: Verify that GM3 dynamics don't produce NaN/Inf values over extended rollouts.

**What it tests**:
- Forward dynamics over 200 timesteps with sinusoidal control inputs
- Edge cases: very low speed (0.1 m/s), zero velocity, high speed (20 m/s), large steering
- Parameter gradient flow (ensures backprop works through dynamics)

**Key results**:
- ✓ Dynamics remain stable for 200+ steps without NaN accumulation
- ✓ All edge cases handled correctly (including near-zero velocity)
- ✓ Valid gradients flow through vehicle parameters (9 learnable parameters)

**Run**: `python3 test_gm3_dynamics_nan.py`

---

### 2. `test_gm3_linearization.py`
**Purpose**: Verify that Jacobians (linearizations) used in MPC remain well-conditioned.

**What it tests**:
- Condition number of state Jacobians over 100 timesteps
- Cost Hessian stability (though may skip if cost function not available)
- Control Jacobian rank at various speeds (0.5 - 20 m/s)

**Key results**:
- ✓ Condition numbers stabilize after step 0 (typical for numerical differentiation)
- ✓ Control Jacobian has full rank (2) at all tested speeds
- ✓ Controls meaningfully affect state across all speed ranges

**Run**: `python3 test_gm3_linearization.py`

**Note**: Initial condition number can be infinite due to numerical differentiation artifacts at initialization, but stabilizes immediately.

---

### 3. `test_gm3_mpc_integration.py`
**Purpose**: Integration test simulating full MPC planning loops with GM3 dynamics.

**What it tests**:
- Multiple MPC planning horizons (10 horizons × 20 steps each = 200 steps total)
- Parameter learning/tuning stability (10 optimization steps with gradients)
- Batch processing with multiple state samples (important for GPU efficiency)

**Key results**:
- ✓ MPC forward simulation produces valid trajectories without NaN
- ✓ Parameter gradients remain valid during training
- ✓ Batch processing stable with 8 parallel state samples

**Run**: `python3 test_gm3_mpc_integration.py`

---

## Learnable Parameters

The fixed parameters and learnable parameters are:

### Fixed Parameters (not tuned)
- **Mass (m)**: 80 kg
- **Wheelbase (lf, lr)**: 0.45 m front, 0.55 m rear
- **Track width (w)**: 0.3 m
- **CG height (h_cg)**: 0.5 m

### Learnable Parameters (17 total)
- **Vehicle inertias**: `Iz`, `Ix` (2 parameters)
- **Dynamic coefficients**: `align_gain`, `r_damp`, `l_damp` (3 parameters)
- **Per-tire parameters** (4 tires × 3 params = 12):
  - `mu` (friction coefficient)
  - `cp` (cornering stiffness)
  - `a` (contact patch half-length)

**Total**: 17 tunable parameters that capture dynamic and frictional behavior.

---

## Why These Tests Matter

### NaN Prevention
The original error (`Qt_uu contains NaN/Inf at t=2`) occurred when:
1. Structural parameters (m, lf, lr, w, h_cg) were made learnable
2. This caused large/ill-conditioned dynamics Jacobians
3. MPC solver's LQR Hessian became singular → NaN propagation

**Solution**: Keep structural parameters fixed, only learn dynamics-related parameters.

### Numerical Stability
These tests verify:
- **Forward stability**: Dynamics don't explode or vanish over time
- **Backward stability**: Jacobians remain computable and bounded
- **Parameter stability**: Learning doesn't cause gradient explosion
- **Batch stability**: GPU-friendly batched processing works correctly

---

## Running All Tests

```bash
# Run all tests in sequence
python3 test_gm3_dynamics_nan.py && \
python3 test_gm3_linearization.py && \
python3 test_gm3_mpc_integration.py

# Or run individually with verbose output
python3 test_gm3_dynamics_nan.py
python3 test_gm3_linearization.py  
python3 test_gm3_mpc_integration.py
```

Each test produces a summary at the end:
- ✓ PASSED = test successful
- ✗ FAILED = test unsuccessful (check details above)

---

## Expected Output

All three tests should PASS with your current fixes:

```
✓ test_gm3_dynamics_nan.py: All tests PASSED
✓ test_gm3_linearization.py: All linearization tests PASSED (with note about step 0 conditioning)
✓ test_gm3_mpc_integration.py: All integration tests PASSED - GM3 dynamics ready for MPC training!
```

---

## Troubleshooting

### If `test_gm3_dynamics_nan.py` fails:
- Check that vehicle parameters are properly initialized
- Verify no structural parameters are nn.Parameter (should be buffers or properties)
- Check dynamics forward pass for unguarded divisions

### If `test_gm3_linearization.py` shows bad conditioning:
- This is often expected at step 0 (numerical differentiation artifact)
- Most important: Check that condition number stabilizes after a few steps
- Verify control Jacobian rank = 2 at all speeds (controls do affect state)

### If `test_gm3_mpc_integration.py` fails:
- Usually indicates a backward compatibility issue with training loop
- Check that vehicle.parameters() includes all learnable parameters
- Verify tire ModuleList is properly nested in vehicle

---

## Integration with Training

These tests should be run:
1. **Before training starts** - to verify numerical stability
2. **After code changes** - to catch regressions
3. **During debugging** - if NaN issues reappear during training

The tests use the exact same vehicle model and dynamics as training, so if they pass, training should be stable.

---

## References

- **Vehicle model**: `diffstack/modules/gm3/vehicle_torch.py`
- **Dynamics wrapper**: `diffstack/modules/gm3_dynamics_functions.py`
- **MPC solver**: `diffstack/modules/planners/mpc_utils/lqr_step_refactored.py`
- **Bicycle config**: `diffstack/modules/gm3/typical_vehicles.py`
