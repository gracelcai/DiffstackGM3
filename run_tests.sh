#!/bin/bash
# Run all GM3 dynamics tests to verify numerical stability

set -e  # Exit on any error

echo "========================================================================"
echo "Running GM3 Dynamics Test Suite"
echo "========================================================================"
echo ""

PYTHON=${PYTHON:-python3}
VENV_DIR="diffstack-env"

# Check if we need to activate virtual environment
if [ -d "$VENV_DIR" ]; then
    echo "Activating virtual environment: $VENV_DIR"
    source "$VENV_DIR/bin/activate"
    echo ""
fi

# Run tests
echo "Test 1/3: Dynamics NaN Accumulation Test"
echo "=========================================="
$PYTHON test_gm3_dynamics_nan.py
TEST1=$?
echo ""

echo "Test 2/3: Linearization Stability Test"
echo "======================================="
$PYTHON test_gm3_linearization.py
TEST2=$?
echo ""

echo "Test 3/3: MPC Integration Test"
echo "=============================="
$PYTHON test_gm3_mpc_integration.py
TEST3=$?
echo ""

# Summary
echo "========================================================================"
echo "Final Test Summary"
echo "========================================================================"
echo ""

if [ $TEST1 -eq 0 ]; then
    echo "✓ Test 1 (Dynamics NaN): PASSED"
else
    echo "✗ Test 1 (Dynamics NaN): FAILED"
fi

if [ $TEST2 -eq 0 ]; then
    echo "✓ Test 2 (Linearization): PASSED"
else
    echo "✗ Test 2 (Linearization): FAILED"
fi

if [ $TEST3 -eq 0 ]; then
    echo "✓ Test 3 (MPC Integration): PASSED"
else
    echo "✗ Test 3 (MPC Integration): FAILED"
fi

echo ""

if [ $TEST1 -eq 0 ] && [ $TEST2 -eq 0 ] && [ $TEST3 -eq 0 ]; then
    echo "✓ All tests PASSED!"
    echo "✓ GM3 dynamics are numerically stable"
    echo "✓ Ready for training"
    exit 0
else
    echo "✗ Some tests FAILED"
    exit 1
fi
