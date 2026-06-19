#!/usr/bin/env python3
"""
CUMCM 2022 Problem A — Wave Energy Maximum Output Power Design
Shared utility module: physical parameters, ODE systems, frequency-domain solvers,
power calculations, and data I/O.

Physics convention:
  - All units SI (kg, m, s, N, rad)
  - Heave: positive downward (x, z)
  - Pitch: positive clockwise
  - Frequency ω is circular frequency (rad/s)
"""

import numpy as np
from scipy.integrate import solve_ivp
import openpyxl
import os

# ==============================================================================
# 1. FIXED PHYSICAL PARAMETERS (附件4)
# ==============================================================================

# Float geometry
R_FLOAT = 1.0          # Float base radius (m)
H_CYL = 3.0            # Float cylinder height (m)
H_CONE = 0.8           # Float cone height (m)

# Oscillator geometry
R_OSC = 0.5            # Oscillator radius (m)
H_OSC = 0.5            # Oscillator height (m)

# Masses
M_FLOAT = 4866.0       # Float mass (kg)
M_OSC = 2433.0         # Oscillator mass (kg)

# Environment
RHO = 1025.0           # Seawater density (kg/m^3)
G = 9.8                # Gravity (m/s^2)

# PTO springs
K_S = 80000.0          # Spring stiffness (N/m)
K_T = 250000.0         # Torsional spring stiffness (N·m)

# Spring natural length (for reference)
SPRING_NATURAL_LENGTH = 0.5  # (m)

# Hydrostatic restoring
K_P = 8890.7           # Hydrostatic restoring moment coefficient (N·m) — given

# ==============================================================================
# 2. DERIVED PARAMETERS
# ==============================================================================

# Waterplane area (circular cross-section at waterline)
A_WP = np.pi * R_FLOAT**2   # = π m²

# Hydrostatic heave stiffness: k_h = ρ g A_wp
K_H = RHO * G * A_WP        # = 1025 × 9.8 × π ≈ 31561

# Float volume
V_CYL = np.pi * R_FLOAT**2 * H_CYL       # Cylinder volume
V_CONE = (1/3) * np.pi * R_FLOAT**2 * H_CONE  # Cone volume
V_FLOAT = V_CYL + V_CONE

# Equilibrium draft: mass = displaced water mass
# Float: cylinder (r=1, h=3) + cone (r=1, h=0.8), total height 3.8
# Cone apex at bottom. Draft from bottom.
# Draft = M_FLOAT / (ρ × A_wp) if waterline is in the cylindrical section
DRAFT = M_FLOAT / (RHO * A_WP)  # ≈ 1.511 m (in cylinder section, above cone)

# Float center of mass (from bottom)
# Uniform thin-shell mass distribution
# Cylinder side area: 2πrh = 2π·1·3 = 6π
# Cylinder top area: πr² = π
# Cone side area: πr·√(r²+h²) = π·1·√(1+0.64) = π·1.2806
A_CYL_SIDE = 2 * np.pi * R_FLOAT * H_CYL
A_CYL_TOP = np.pi * R_FLOAT**2
A_CONE_SIDE = np.pi * R_FLOAT * np.sqrt(R_FLOAT**2 + H_CONE**2)
A_TOTAL_SHELL = A_CYL_SIDE + A_CYL_TOP + A_CONE_SIDE

# Mass per unit area (uniform shell)
MASS_PER_AREA = M_FLOAT / A_TOTAL_SHELL

# Component masses
M_CYL_SIDE = MASS_PER_AREA * A_CYL_SIDE
M_CYL_TOP = MASS_PER_AREA * A_CYL_TOP
M_CONE_SIDE = MASS_PER_AREA * A_CONE_SIDE

# CM of each component from bottom
Z_CM_CYL_SIDE = H_CONE + H_CYL / 2      # Middle of cylinder
Z_CM_CYL_TOP = H_CONE + H_CYL           # Top of cylinder
Z_CM_CONE = H_CONE / 4                   # CM of thin cone from base (apex at 0)

# Float CM from bottom
Z_CM_FLOAT = (M_CYL_SIDE * Z_CM_CYL_SIDE +
              M_CYL_TOP * Z_CM_CYL_TOP +
              M_CONE_SIDE * Z_CM_CONE) / M_FLOAT

# Float moment of inertia about pitch axis through CM
# Cylinder side about its own center: I_cm_cyl_side = M_cyl_side * R² (thin shell)
I_CYL_SIDE_OWN = M_CYL_SIDE * R_FLOAT**2
# Cylinder top (thin disk) about diameter: I = M·R²/4
I_CYL_TOP_OWN = M_CYL_TOP * R_FLOAT**2 / 4
# Cone side about its base center: approximate
I_CONE_OWN = M_CONE_SIDE * (R_FLOAT**2 / 4 + H_CONE**2 / 2)

# Parallel axis theorem: transfer to float CM
D_CYL_SIDE = Z_CM_CYL_SIDE - Z_CM_FLOAT
D_CYL_TOP = Z_CM_CYL_TOP - Z_CM_FLOAT
D_CONE = Z_CM_CONE - Z_CM_FLOAT

I_FLOAT = (I_CYL_SIDE_OWN + M_CYL_SIDE * D_CYL_SIDE**2 +
           I_CYL_TOP_OWN + M_CYL_TOP * D_CYL_TOP**2 +
           I_CONE_OWN + M_CONE_SIDE * D_CONE**2)

# Oscillator moment of inertia (solid cylinder, transverse axis through CM)
I_OSC = M_OSC * (3 * R_OSC**2 + H_OSC**2) / 12  # = 202.8

# Oscillator equilibrium position along shaft from pivot
# Pivot at partition (cylinder-cone interface, at height H_CONE=0.8 from bottom)
# Float CM is at z_cm_f from bottom.
# Oscillator equilibrium: on shaft inside float.  Estimate oscillator center
# near mid-cylinder, about 1.5-2m above pivot.
# Pivot is at z = H_CONE = 0.8 from bottom
# Float CM is at z_cm_f ≈ 2.2 from bottom
# With the shaft extending upward from the pivot, the oscillator sits somewhere
# along the shaft. For small pitch, the distance from pivot to oscillator CM
# is the lever arm s0.
# Estimate: oscillator is roughly at float CM height for balance
S0 = abs(Z_CM_FLOAT - H_CONE)  # ≈ 1.41 m (CM above pivot)

# ==============================================================================
# 3. WAVE PARAMETER DATA (附件3)
# ==============================================================================

def load_wave_params(problem_number):
    """
    Load wave parameters for a given problem number (1-4).
    Returns dict with keys:
      omega, mu_h, mu_p, lambda_h, lambda_p, f_amp, L_amp
    """
    data_file = os.path.join(os.path.dirname(__file__), '..', '..', 'data', '附件3.xlsx')
    # Try relative path from project root
    if not os.path.exists(data_file):
        data_file = '/home/user/workspace/data/附件3.xlsx'

    wb = openpyxl.load_workbook(data_file)
    ws = wb.active

    # Row mapping: row 2 = problem 1, row 3 = problem 2, etc.
    problem_labels = {1: '问题1', 2: '问题2', 3: '问题3', 4: '问题4'}
    target = problem_labels[problem_number]

    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] == target:
            return {
                'omega': float(row[1]),        # Wave frequency (rad/s)
                'mu_h': float(row[2]),         # Heave added mass (kg)
                'mu_p': float(row[3]),         # Pitch added inertia (kg·m²)
                'lambda_h': float(row[4]),     # Heave wave damping (N·s/m)
                'lambda_p': float(row[5]),     # Pitch wave damping (N·m·s)
                'f_amp': float(row[6]),        # Excitation force amplitude (N)
                'L_amp': float(row[7]),        # Excitation moment amplitude (N·m)
            }
    raise ValueError(f"Problem {problem_number} not found in data file")


def get_all_params():
    """Return all physical parameters as a dict."""
    return {
        'M_float': M_FLOAT, 'M_osc': M_OSC,
        'R_float': R_FLOAT, 'H_cyl': H_CYL, 'H_cone': H_CONE,
        'R_osc': R_OSC, 'H_osc': H_OSC,
        'rho': RHO, 'g': G,
        'k_s': K_S, 'k_t': K_T,
        'k_h': K_H, 'k_p': K_P,
        'I_float': I_FLOAT, 'I_osc': I_OSC,
        's0': S0, 'A_wp': A_WP,
        'draft': DRAFT, 'z_cm_float': Z_CM_FLOAT,
    }


# ==============================================================================
# 4. FREQUENCY-DOMAIN SOLVERS
# ==============================================================================

def heave_2dof_fd(omega, mu_h, lambda_h, c, k_h=None, k_s=None, m_osc=None, M_float=None, f_amp=None):
    """
    Frequency-domain solution for 2-DOF heave system (Problems 1-2 linear).

    System:
      (M+μ_h)ẍ + λ_hẋ + k_h x + k_s(x-y) + c(ẋ-ẏ) = f cos(ωt)
      m ÿ + k_s(y-x) + c(ẏ-ẋ) = 0

    Using complex phasor notation: s = Re{ŝ e^{jωt}}

    Returns:
      X, Y: complex amplitudes of float and oscillator heave displacement
    """
    if k_h is None: k_h = K_H
    if k_s is None: k_s = K_S
    if m_osc is None: m_osc = M_OSC
    if M_float is None: M_float = M_FLOAT
    if f_amp is None: f_amp = 1.0  # normalized

    M_total = M_float + mu_h

    # Build the 2×2 complex matrix: [K - ω²M + jωC] ŝ = F
    # Mass matrix
    M_mat = np.array([[M_total, 0.0],
                      [0.0, m_osc]])

    # Damping matrix
    C_mat = np.array([[lambda_h + c, -c],
                      [-c, c]])

    # Stiffness matrix
    K_mat = np.array([[k_h + k_s, -k_s],
                      [-k_s, k_s]])

    # System matrix: Z = K - ω²M + jωC
    Z = K_mat - omega**2 * M_mat + 1j * omega * C_mat

    # Right-hand side
    F = np.array([f_amp, 0.0])

    # Solve
    S = np.linalg.solve(Z, F)

    return S[0], S[1]  # X, Y (complex)


def heave_pitch_4dof_fd(omega, mu_h, mu_p, lambda_h, lambda_p,
                         k_h, k_p, k_s, k_t, m_osc, I_float, s0,
                         c_l, c_r, f_amp, L_amp):
    """
    Frequency-domain solution for 4-DOF heave+pitch system (Problems 3-4).

    The system decouples into two 2×2 subsystems:

    Heave subsystem (x, z):
      (M+μ_h)ẍ + λ_hẋ + k_h x + k_s z + c_l ż = f cos(ωt)
      m(z̈+ẍ) + k_s z + c_l ż = 0

    Pitch subsystem (θ, φ):
      (I+μ_p)θ̈ + λ_pθ̇ + k_p θ - k_t(φ-θ) - c_r(φ̇-θ̇) = L cos(ωt)
      m·s0² φ̈ + k_t(φ-θ) + c_r(φ̇-θ̇) = 0

    Returns:
      X, Theta, Z, Phi: complex amplitudes
    """
    M_total = M_float + mu_h
    I_total = I_float + mu_p

    # --- Heave subsystem: [x, z] ---
    M_heave = np.array([[M_total, 0.0],
                        [m_osc, m_osc]])

    C_heave = np.array([[lambda_h + c_l, c_l],
                        [c_l, c_l]])

    K_heave = np.array([[k_h + k_s, k_s],
                        [k_s, k_s]])

    Z_heave = K_heave - omega**2 * M_heave + 1j * omega * C_heave
    F_heave = np.array([f_amp, 0.0])

    S_heave = np.linalg.solve(Z_heave, F_heave)
    X = S_heave[0]
    Z = S_heave[1]  # Oscillator heave displacement (relative to equilibrium)

    # --- Pitch subsystem: [θ, φ] ---
    # Note: The torsional PTO acts on the relative angle (φ-θ)
    # Equations:
    #   (I+μ_p)θ̈ + λ_pθ̇ + k_pθ + k_t(θ-φ) + c_r(θ̇-φ̇) = L cos(ωt)
    #   m·s0²·φ̈ + k_t(φ-θ) + c_r(φ̇-θ̇) = 0

    M_pitch = np.array([[I_total, 0.0],
                        [0.0, m_osc * s0**2]])

    C_pitch = np.array([[lambda_p + c_r, -c_r],
                        [-c_r, c_r]])

    K_pitch = np.array([[k_p + k_t, -k_t],
                        [-k_t, k_t]])

    Z_pitch = K_pitch - omega**2 * M_pitch + 1j * omega * C_pitch
    F_pitch = np.array([L_amp, 0.0])

    S_pitch = np.linalg.solve(Z_pitch, F_pitch)
    Theta = S_pitch[0]
    Phi = S_pitch[1]

    return X, Theta, Z, Phi


# ==============================================================================
# 5. TIME-DOMAIN ODE RIGHT-HAND SIDE FUNCTIONS
# ==============================================================================

def heave_2dof_ode(t, s, params):
    """
    RHS for 2-DOF heave system ODE (for solve_ivp).

    State vector s = [x, y, x_dot, y_dot]

    Supports both linear and nonlinear damping.
    params should contain:
      M_float, mu_h, lambda_h, k_h, k_s, m_osc, omega, f_amp
      damper_type: 'linear' or 'nonlinear'
      For 'linear': c (constant)
      For 'nonlinear': k_damp (proportionality), p (exponent)
    """
    x, y, x_dot, y_dot = s

    M_total = params['M_float'] + params['mu_h']
    v_rel = x_dot - y_dot

    # Compute damper force
    if params['damper_type'] == 'linear':
        c = params['c']
        F_damp = c * v_rel
    elif params['damper_type'] == 'nonlinear':
        k_damp = params['k_damp']
        p = params['p']
        # F_damp = k * |v_rel|^p * sign(v_rel)
        # Equivalent to k * |v_rel|^p * (v_rel/|v_rel|) = k * |v_rel|^(p-1) * v_rel
        # For numerical stability: use k * sign(v_rel) * |v_rel|^p
        F_damp = k_damp * np.sign(v_rel) * np.abs(v_rel)**p
    else:
        raise ValueError(f"Unknown damper_type: {params['damper_type']}")

    # Wave excitation
    F_wave = params['f_amp'] * np.cos(params['omega'] * t)

    # Float acceleration
    x_ddot = (F_wave
              - params['lambda_h'] * x_dot
              - params['k_h'] * x
              - params['k_s'] * (x - y)
              - F_damp) / M_total

    # Oscillator acceleration
    y_ddot = (-params['k_s'] * (y - x) + F_damp) / params['m_osc']

    return [x_dot, y_dot, x_ddot, y_ddot]


def heave_pitch_4dof_ode(t, s, params):
    """
    RHS for 4-DOF heave+pitch system ODE.

    State vector s = [x, theta, z, phi, x_dot, theta_dot, z_dot, phi_dot]

    params:
      M_float, mu_h, lambda_h, k_h, k_s, m_osc,
      I_float, mu_p, lambda_p, k_p, k_t, s0,
      c_l, c_r, omega, f_amp, L_amp
    """
    x, theta, z, phi, x_dot, theta_dot, z_dot, phi_dot = s

    M_total = params['M_float'] + params['mu_h']
    I_total = params['I_float'] + params['mu_p']

    # Wave excitation
    F_wave = params['f_amp'] * np.cos(params['omega'] * t)
    L_wave = params['L_amp'] * np.cos(params['omega'] * t)

    # PTO forces
    F_pto_linear = params['k_s'] * z + params['c_l'] * z_dot  # spring + damper force along shaft
    T_pto_rotational = (params['k_t'] * (phi - theta) +
                        params['c_r'] * (phi_dot - theta_dot))  # torque on shaft

    # Float heave acceleration
    x_ddot = (F_wave
              - params['lambda_h'] * x_dot
              - params['k_h'] * x
              - F_pto_linear) / M_total

    # Oscillator heave acceleration (along shaft)
    # m(z̈ + ẍ) + k_s z + c_l ż = 0
    z_ddot = -F_pto_linear / params['m_osc'] - x_ddot

    # Float pitch acceleration
    theta_ddot = (L_wave
                  - params['lambda_p'] * theta_dot
                  - params['k_p'] * theta
                  + T_pto_rotational) / I_total

    # Shaft + oscillator pitch acceleration
    # m·s0²·φ̈ + k_t(φ-θ) + c_r(φ̇-θ̇) = 0
    phi_ddot = -T_pto_rotational / (params['m_osc'] * params['s0']**2)

    return [x_dot, theta_dot, z_dot, phi_dot,
            x_ddot, theta_ddot, z_ddot, phi_ddot]


# ==============================================================================
# 6. POWER CALCULATION
# ==============================================================================

def compute_power_2dof(t, s, params):
    """
    Compute instantaneous PTO power from 2-DOF state array.
    s shape: (4, n_steps) = [x, y, x_dot, y_dot] at each timestep.
    """
    x_dot = s[2]
    y_dot = s[3]
    v_rel = x_dot - y_dot

    if params['damper_type'] == 'linear':
        c = params['c']
        P_inst = c * v_rel**2
    elif params['damper_type'] == 'nonlinear':
        k_damp = params['k_damp']
        p = params['p']
        P_inst = k_damp * np.abs(v_rel)**p * v_rel**2
    else:
        raise ValueError(f"Unknown damper_type: {params['damper_type']}")

    return P_inst


def compute_avg_power_2dof(t, s, params, burn_in_periods, T):
    """Compute average power over last N periods after burn-in."""
    t_burn = burn_in_periods * T
    mask = t >= t_burn
    P_inst = compute_power_2dof(t[mask], s[:, mask], params)
    if len(P_inst) < 2:
        return 0.0
    return np.trapz(P_inst, t[mask]) / (t[mask][-1] - t[mask][0])


def compute_power_4dof_from_complex(omega, c_l, c_r, Z, Phi, Theta):
    """
    Compute average PTO power from complex amplitudes (4-DOF system).

    P_avg = (1/2)·c_l·ω²·|Z|² + (1/2)·c_r·ω²·|Φ-Θ|²
    """
    P_heave = 0.5 * c_l * omega**2 * np.abs(Z)**2
    P_pitch = 0.5 * c_r * omega**2 * np.abs(Phi - Theta)**2
    P_total = P_heave + P_pitch
    return P_heave, P_pitch, P_total


def compute_power_2dof_from_complex(omega, c, X, Y):
    """
    Compute average PTO power from complex amplitudes (2-DOF heave).

    P_avg = (1/2)·c·ω²·|X-Y|²
    """
    return 0.5 * c * omega**2 * np.abs(X - Y)**2


# ==============================================================================
# 7. TIME SERIES RECONSTRUCTION
# ==============================================================================

def reconstruct_time_series(complex_amp, omega, t):
    """
    Reconstruct time-domain signal from complex amplitude.

    s(t) = |A| cos(ωt + ∠A)
    """
    amp = np.abs(complex_amp)
    phase = np.angle(complex_amp)
    return amp * np.cos(omega * t + phase)


def reconstruct_velocity(complex_amp, omega, t):
    """
    Reconstruct velocity from displacement complex amplitude.

    v(t) = -ω|A| sin(ωt + ∠A) = ω|A| cos(ωt + ∠A + π/2)
    """
    amp = np.abs(complex_amp)
    phase = np.angle(complex_amp)
    return -omega * amp * np.sin(omega * t + phase)


# ==============================================================================
# 8. UTILITY FUNCTIONS
# ==============================================================================

def print_params():
    """Print all key parameters for verification."""
    print("=" * 60)
    print("Derived Physical Parameters")
    print("=" * 60)
    print(f"Waterplane area A_wp:       {A_WP:.4f} m²")
    print(f"Hydrostatic heave stiffness k_h: {K_H:.2f} N/m")
    print(f"Hydrostatic pitch stiffness k_p: {K_P:.2f} N·m")
    print(f"Float volume:               {V_FLOAT:.4f} m³")
    print(f"Equilibrium draft:          {DRAFT:.4f} m")
    print(f"Float CM from bottom:       {Z_CM_FLOAT:.4f} m")
    print(f"Float pitch inertia I_f:    {I_FLOAT:.2f} kg·m²")
    print(f"Oscillator pitch inertia I_o: {I_OSC:.2f} kg·m²")
    print(f"Pivot (partition) height:   {H_CONE:.4f} m")
    print(f"Shaft lever arm s0:         {S0:.4f} m")
    print(f"Mass per area:              {MASS_PER_AREA:.2f} kg/m²")
    print(f"  Cylinder side mass:       {M_CYL_SIDE:.2f} kg")
    print(f"  Cylinder top mass:        {M_CYL_TOP:.2f} kg")
    print(f"  Cone side mass:           {M_CONE_SIDE:.2f} kg")
    print(f"Total float mass check:     {M_CYL_SIDE+M_CYL_TOP+M_CONE_SIDE:.2f} kg (should be {M_FLOAT})")


if __name__ == '__main__':
    print_params()

    # Test: load wave params for all 4 problems
    for pn in range(1, 5):
        wp = load_wave_params(pn)
        print(f"\nProblem {pn}: ω={wp['omega']:.4f}, f={wp['f_amp']:.1f} N, L={wp['L_amp']:.1f} N·m")

    # Test: 2-DOF frequency-domain solver
    wp1 = load_wave_params(1)
    X, Y = heave_2dof_fd(wp1['omega'], wp1['mu_h'], wp1['lambda_h'],
                          c=10000.0, f_amp=wp1['f_amp'])
    print(f"\nProblem 1 FD test (c=10000):")
    print(f"  X = {np.abs(X):.6f} ∠ {np.angle(X):.4f} rad")
    print(f"  Y = {np.abs(Y):.6f} ∠ {np.angle(Y):.4f} rad")
    P = compute_power_2dof_from_complex(wp1['omega'], 10000.0, X, Y)
    print(f"  P_avg = {P:.2f} W")
