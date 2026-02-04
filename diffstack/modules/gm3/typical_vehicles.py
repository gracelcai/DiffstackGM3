"""
Typical vehicle configurations for common car types.
"""
import torch
import torch.nn as nn
from typing import Tuple
from .vehicle_torch import VehicleTorch
from .tire_torch import TireTorch


def create_typical_sedan() -> VehicleTorch:
    """
    Create a typical mid-size sedan vehicle model.
    
    Parameters based on:
    - Mass: 1500 kg (typical sedan)
    - Wheelbase: 2.7 m (typical sedan)
    - Track width: 1.6 m
    - Height CG: 0.55 m
    - Yaw inertia: 2500 kg*m^2
    
    Returns:
        VehicleTorch: Initialized vehicle model
    """
    # Vehicle parameters
    m = 1500.0  # kg
    lf = 1.35   # m (front axle to CG)
    lr = 1.35   # m (rear axle to CG) - wheelbase is lf + lr = 2.7m
    w = 1.6     # m (track width)
    Iz = 2500.0 # kg*m^2 (yaw moment of inertia)
    h_cg = 0.55 # m (height of center of gravity)
    
    # Tire parameters (x, y positions relative to CG)
    # Front: +x direction, Rear: -x direction
    # Left: +y direction, Right: -y direction
    tire_radius = 0.33  # m (typical car tire radius)
    tire_mu = 0.9       # friction coefficient (dry asphalt)
    tire_cp = 150000.0  # N (cornering stiffness)
    tire_a = 0.08       # m (contact patch half-length)
    
    tires = [
        # Front left
        TireTorch(
            x=lf, y=w/2, 
            R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
            gamma=0.0, steerable=True, driven=False, can_lean=False
        ),
        # Front right
        TireTorch(
            x=lf, y=-w/2,
            R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
            gamma=0.0, steerable=True, driven=False, can_lean=False
        ),
        # Rear left
        TireTorch(
            x=-lr, y=w/2,
            R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
            gamma=0.0, steerable=False, driven=True, can_lean=False
        ),
        # Rear right
        TireTorch(
            x=-lr, y=-w/2,
            R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
            gamma=0.0, steerable=False, driven=True, can_lean=False
        ),
    ]
    
    # Roll inertia (estimated for sedan)
    Ix = m * (h_cg**2)  # kg*m^2 (simplified as point mass at CG height)
    
    vehicle = VehicleTorch(
        m=m, lf=lf, lr=lr, w=w, Iz=Iz, Ix=Ix, h_cg=h_cg,
        tires=tires, can_lean=False
    )
    
    return vehicle


def create_bicycle() -> VehicleTorch:
    """
    Create a bicycle vehicle model with measured parameters.

    Parameters based on calibrated bicycle dynamics:
    - Align gain: 0.178646
    - Roll damping: 0.380672
    - Yaw inertia: 0.693148 kg*m^2
    - Front tire: mu=0.741278, cp=12.0 N/rad, a=0.034446 m
    - Rear tire: mu=0.676926, cp=12.0 N/rad, a=0.026482 m

    Returns:
        VehicleTorch: Initialized bicycle model
    """
    # Bicycle parameters (estimated for typical bicycle)
    m = 80.0        # kg (rider + bicycle combined)
    lf = 0.45        # m (front axle to CG)
    lr = 0.55        # m (rear axle to CG)
    w = 0.3         # m (track width)
    Iz = 14.625182   # kg*m^2 (measured moment of inertia)
    h_cg = 0.5      # m (height of center of gravity)

    # Align gain and yaw damping for steering response
    # align_gain = 0.621917
    # r_damp = 0.5
    align_gain = 0.178646
    r_damp = 0.380672

    # Tire parameters (measured from calibration)
    tire_radius = 0.35  # m (typical bicycle tire)

    # Front tire
    front_mu = 0.744776
    front_cp = 13000.906250   # N/rad (cornering stiffness)
    front_a = 0.034446  # m (contact patch)

    # Rear tire
    rear_mu = 0.744776
    rear_cp = 13000.906250   # N/rad (cornering stiffness)
    rear_a = 0.026482  # m (contact patch)

    tires = [
        # Front 
        TireTorch(
            x=lf, y=0.0,
            R=tire_radius, mu=front_mu, cp=front_cp, a=front_a,
            gamma=0.0, steerable=True, driven=False, can_lean=True
        ),
        # Rear 
        TireTorch(
            x=-lr, y=0.0,
            R=tire_radius, mu=rear_mu, cp=rear_cp, a=rear_a,
            gamma=0.0, steerable=False, driven=True, can_lean=True
        ),
    ]

    # Roll inertia (estimated for bicycle with rider)
    Ix = m * (h_cg**2)  # kg*m^2 (simplified as point mass at CG height)
    
    vehicle = VehicleTorch(
        m=m, lf=lf, lr=lr, w=w, Iz=Iz, Ix=Ix, h_cg=h_cg,
        tires=tires, can_lean=True
    )
    
    # Optionally override default learnable parameters with calibrated values
    # vehicle.align_gain = nn.Parameter(torch.tensor(align_gain, dtype=torch.float32))
    # vehicle.r_damp = nn.Parameter(torch.tensor(r_damp, dtype=torch.float32))

    return vehicle

def create_typical_suv() -> VehicleTorch:
    """
    Create a typical mid-size SUV vehicle model.
    
    Parameters based on:
    - Mass: 2000 kg (heavier than sedan)
    - Wheelbase: 2.9 m
    - Track width: 1.7 m
    - Height CG: 0.65 m (higher than sedan)
    - Yaw inertia: 3500 kg*m^2
    
    Returns:
        VehicleTorch: Initialized vehicle model
    """
    # Vehicle parameters
    m = 2000.0   # kg
    lf = 1.45    # m
    lr = 1.45    # m - wheelbase is 2.9m
    w = 1.7      # m
    Iz = 3500.0  # kg*m^2
    h_cg = 0.65  # m (higher CG for SUV)
    
    # Tire parameters
    tire_radius = 0.35  # m (slightly larger tires)
    tire_mu = 0.85      # friction coefficient (slightly lower due to weight/tire)
    tire_cp = 140000.0  # N (slightly lower cornering stiffness)
    tire_a = 0.09       # m
    
    tires = [
        TireTorch(x=lf, y=w/2, R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
                 gamma=0.0, steerable=True, driven=False, can_lean=False),
        TireTorch(x=lf, y=-w/2, R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
                 gamma=0.0, steerable=True, driven=False, can_lean=False),
        TireTorch(x=-lr, y=w/2, R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
                 gamma=0.0, steerable=False, driven=True, can_lean=False),
        TireTorch(x=-lr, y=-w/2, R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
                 gamma=0.0, steerable=False, driven=True, can_lean=False),
    ]
    
    # Roll inertia (estimated for SUV)
    Ix = m * (h_cg**2)  # kg*m^2 (simplified as point mass at CG height)
    
    vehicle = VehicleTorch(
        m=m, lf=lf, lr=lr, w=w, Iz=Iz, Ix=Ix, h_cg=h_cg,
        tires=tires, can_lean=False
    )
    
    return vehicle


def create_typical_sports_car() -> VehicleTorch:
    """
    Create a typical sports car vehicle model.
    
    Parameters based on:
    - Mass: 1300 kg (lighter)
    import torch.nn as nn

    - Wheelbase: 2.5 m (shorter)
    - Track width: 1.5 m
    - Height CG: 0.45 m (lower CG)
    - Yaw inertia: 1800 kg*m^2 (lower due to lighter/compact design)
    
    Returns:
        VehicleTorch: Initialized vehicle model
    """
    # Vehicle parameters
    m = 1300.0   # kg
    lf = 1.25    # m
    lr = 1.25    # m - wheelbase is 2.5m
    w = 1.5      # m
    Iz = 1800.0  # kg*m^2
    h_cg = 0.45  # m (lower CG for better handling)
    
    # Tire parameters
    tire_radius = 0.32  # m (performance tires, smaller radius)
    tire_mu = 1.0       # friction coefficient (high performance tires)
    tire_cp = 180000.0  # N (higher cornering stiffness for sports car)
    tire_a = 0.07       # m
    
    tires = [
        TireTorch(x=lf, y=w/2, R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
                 gamma=0.0, steerable=True, driven=False, can_lean=False),
        TireTorch(x=lf, y=-w/2, R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
                 gamma=0.0, steerable=True, driven=False, can_lean=False),
        TireTorch(x=-lr, y=w/2, R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
                 gamma=0.0, steerable=False, driven=True, can_lean=False),
        TireTorch(x=-lr, y=-w/2, R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
                 gamma=0.0, steerable=False, driven=True, can_lean=False),
    ]
    
    # Roll inertia (estimated for sports car)
    Ix = m * (h_cg**2)  # kg*m^2 (simplified as point mass at CG height)
    
    vehicle = VehicleTorch(
        m=m, lf=lf, lr=lr, w=w, Iz=Iz, Ix=Ix, h_cg=h_cg,
        tires=tires, can_lean=False
    )
    
    return vehicle


def create_custom_vehicle(
    m: float = 1500.0,
    lf: float = 1.35,
    lr: float = 1.35,
    w: float = 1.6,
    Iz: float = 2500.0,
    h_cg: float = 0.55,
    tire_radius: float = 0.33,
    tire_mu: float = 0.9,
    tire_cp: float = 150000.0,
    tire_a: float = 0.08,
) -> VehicleTorch:
    """
    Create a custom vehicle with specified parameters.
    
    Args:
        m: Mass in kg
        lf: Distance from CG to front axle in m
        lr: Distance from CG to rear axle in m
        w: Track width in m
        Iz: Yaw moment of inertia in kg*m^2
        h_cg: Height of center of gravity in m
        tire_radius: Tire radius in m
        tire_mu: Tire friction coefficient
        tire_cp: Tire cornering stiffness in N
        tire_a: Tire contact patch half-length in m
        
    Returns:
        VehicleTorch: Initialized vehicle model
    """
    tires = [
        TireTorch(x=lf, y=w/2, R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
                 gamma=0.0, steerable=True, driven=False, can_lean=False),
        TireTorch(x=lf, y=-w/2, R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
                 gamma=0.0, steerable=True, driven=False, can_lean=False),
        TireTorch(x=-lr, y=w/2, R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
                 gamma=0.0, steerable=False, driven=True, can_lean=False),
        TireTorch(x=-lr, y=-w/2, R=tire_radius, mu=tire_mu, cp=tire_cp, a=tire_a,
                 gamma=0.0, steerable=False, driven=True, can_lean=False),
    ]

    # Roll inertia (estimated from mass and CG height)
    Ix = m * (h_cg**2)  # kg*m^2 (simplified as point mass at CG height)

    vehicle = VehicleTorch(
        m=m, lf=lf, lr=lr, w=w, Iz=Iz, Ix=Ix, h_cg=h_cg,
        tires=tires, can_lean=False
    )
    
    return vehicle
