EPS_VX = 1e-6

# Vehicle Parameters
# Bicycle + rider: ~12kg bike + ~75kg rider = ~87kg
# Car: ~1000-2000kg
MIN_MASS = 50.0
MAX_MASS = 2500.0

# Moment of inertia about vertical axis
# Bicycle + rider: ~10-30 kg*m^2
# Car: ~1500-3500 kg*m^2
MIN_IZ = 5.0
MAX_IZ = 5000.0

# Center of gravity height
# Bicycle: ~0.8-1.2m (seated rider)
# Car: ~0.4-0.7m
MIN_H_CG = 0.1
MAX_H_CG = 2.0

# Tire parameters

# Friction coefficient (rubber on asphalt)
# Dry: 0.7-1.0, Wet: 0.4-0.7
MIN_MU = 0.3
MAX_MU = 1.2

# Contact patch half-length
# Bicycle: ~0.02-0.05m
# Car: ~0.1-0.2m
MIN_A = 0.01
MAX_A = 0.25

# Cornering stiffness
# Bicycle tire: ~5000-20000 N/rad
# Car tire: ~50000-150000 N/rad
MIN_CP = 1000.0
MAX_CP = 200000.0
