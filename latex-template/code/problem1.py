#!/usr/bin/env python3
"""
CUMCM 2022 Problem A — Problem 1: Heave-Only Motion Simulation
================================================================
Two cases:
  (1) Linear damper:   c = 10000 N·s/m
  (2) Nonlinear damper: c = 10000 × |v_rel|^0.5

Method: Frequency-domain analytical + RK4 time-domain validation (linear);
        RK4 time-domain (nonlinear).

Outputs:
  - result1-1.xlsx: t, x, y, x_dot, y_dot, v_rel, P_inst for case (1)
  - result1-2.xlsx: t, x, y, x_dot, y_dot, v_rel, P_inst for case (2)
  - 10 publication-quality figures in texfile/figures/
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import seaborn as sns
import openpyxl
import os
import sys

# Import shared utilities
sys.path.insert(0, os.path.dirname(__file__))
from utils import (
    load_wave_params, get_all_params,
    heave_2dof_fd, heave_2dof_ode,
    compute_power_2dof, compute_power_2dof_from_complex,
    compute_avg_power_2dof,
    reconstruct_time_series, reconstruct_velocity,
    M_FLOAT, M_OSC, K_S, K_H, G, RHO
)
from scipy.integrate import solve_ivp

# ==============================================================================
# Setup
# ==============================================================================

# Seaborn style for better-looking plots
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})

# Paths
FIG_DIR = os.path.join(os.path.dirname(__file__), '..', 'texfile', 'figures')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'output')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load parameters
wp = load_wave_params(1)
all_params = get_all_params()

omega = wp['omega']
T_period = 2 * np.pi / omega
mu_h = wp['mu_h']
lambda_h = wp['lambda_h']
f_amp = wp['f_amp']

# Time settings
N_PERIODS = 40
t_end = N_PERIODS * T_period
dt_out = 0.2
t_eval = np.arange(0, t_end + dt_out/2, dt_out)

print(f"Problem 1 Setup:")
print(f"  ω = {omega:.4f} rad/s, T = {T_period:.4f} s")
print(f"  μ_h = {mu_h:.3f} kg, λ_h = {lambda_h:.4f} N·s/m")
print(f"  f_amp = {f_amp:.1f} N")
print(f"  Simulation: {N_PERIODS} periods, dt = {dt_out} s, {len(t_eval)} time points")

# Steady-state check times
check_times = [10, 20, 40, 60, 100]

# ==============================================================================
# Case (1): Linear Damper c = 10000 N·s/m
# ==============================================================================

print("\n" + "="*60)
print("Case (1): Linear damper c = 10000 N·s/m")
print("="*60)

c1 = 10000.0

# Frequency-domain solution
X1, Y1 = heave_2dof_fd(omega, mu_h, lambda_h, c=c1, f_amp=f_amp)

# Reconstruct time series from FD
x_fd = reconstruct_time_series(X1, omega, t_eval)
y_fd = reconstruct_time_series(Y1, omega, t_eval)
x_dot_fd = reconstruct_velocity(X1, omega, t_eval)
y_dot_fd = reconstruct_velocity(Y1, omega, t_eval)
v_rel_fd = x_dot_fd - y_dot_fd
P_inst_fd = c1 * v_rel_fd**2

P_avg_fd = compute_power_2dof_from_complex(omega, c1, X1, Y1)

print(f"FD solution:")
print(f"  |X| = {np.abs(X1):.6f} m, ∠X = {np.angle(X1):.4f} rad")
print(f"  |Y| = {np.abs(Y1):.6f} m, ∠Y = {np.angle(Y1):.4f} rad")
print(f"  |v_rel| = {omega * np.abs(X1-Y1):.6f} m/s")
print(f"  P_avg = {P_avg_fd:.4f} W")

# Time-domain (RK4) validation
params_linear = {
    'M_float': M_FLOAT, 'mu_h': mu_h, 'lambda_h': lambda_h,
    'k_h': K_H, 'k_s': K_S, 'm_osc': M_OSC,
    'omega': omega, 'f_amp': f_amp,
    'damper_type': 'linear', 'c': c1
}

s0_linear = [0.0, 0.0, 0.0, 0.0]  # start from rest

print("Running RK4 time-domain validation...")
sol_linear = solve_ivp(
    heave_2dof_ode, [0, t_end], s0_linear,
    args=(params_linear,),
    t_eval=t_eval,
    method='RK45',
    rtol=1e-8, atol=1e-10,
    max_step=0.05
)

x_td = sol_linear.y[0]
y_td = sol_linear.y[1]
x_dot_td = sol_linear.y[2]
y_dot_td = sol_linear.y[3]
v_rel_td = x_dot_td - y_dot_td
P_inst_td = c1 * v_rel_td**2

# Average power from last 10 periods (periods 30-40)
P_avg_td = compute_avg_power_2dof(t_eval, sol_linear.y, params_linear, 30, T_period)

print(f"TD validation:")
print(f"  P_avg (last 10 periods) = {P_avg_td:.4f} W")
print(f"  FD vs TD P_avg difference = {abs(P_avg_fd - P_avg_td)/P_avg_fd*100:.4f}%")

# Save result1-1.xlsx
print("\nSaving result1-1.xlsx...")
wb1 = openpyxl.Workbook()
ws1 = wb1.active
ws1.title = "Linear damper c=10000"
headers1 = ['t (s)', 'x (m)', 'y (m)', 'x_dot (m/s)', 'y_dot (m/s)', 'v_rel (m/s)', 'P_inst (W)']
for j, h in enumerate(headers1, 1):
    ws1.cell(row=1, column=j, value=h)
for i in range(len(t_eval)):
    ws1.cell(row=i+2, column=1, value=round(t_eval[i], 6))
    ws1.cell(row=i+2, column=2, value=round(float(x_fd[i]), 8))
    ws1.cell(row=i+2, column=3, value=round(float(y_fd[i]), 8))
    ws1.cell(row=i+2, column=4, value=round(float(x_dot_fd[i]), 8))
    ws1.cell(row=i+2, column=5, value=round(float(y_dot_fd[i]), 8))
    ws1.cell(row=i+2, column=6, value=round(float(v_rel_fd[i]), 8))
    ws1.cell(row=i+2, column=7, value=round(float(P_inst_fd[i]), 6))
outpath1 = os.path.join(OUTPUT_DIR, 'result1-1.xlsx')
wb1.save(outpath1)
print(f"  Saved to {outpath1}")

# Print values at check times
print("\n  Time       x(m)        y(m)        x_dot(m/s)  y_dot(m/s)")
for ct in check_times:
    if ct <= t_end:
        idx = np.argmin(np.abs(t_eval - ct))
        print(f"  {ct:5.1f}s  {x_fd[idx]:10.6f}  {y_fd[idx]:10.6f}  {x_dot_fd[idx]:10.6f}  {y_dot_fd[idx]:10.6f}")

# ==============================================================================
# Case (2): Nonlinear Damper k=10000, p=0.5
# ==============================================================================

print("\n" + "="*60)
print("Case (2): Nonlinear damper k=10000, p=0.5")
print("="*60)

k2 = 10000.0
p2 = 0.5

params_nonlinear = {
    'M_float': M_FLOAT, 'mu_h': mu_h, 'lambda_h': lambda_h,
    'k_h': K_H, 'k_s': K_S, 'm_osc': M_OSC,
    'omega': omega, 'f_amp': f_amp,
    'damper_type': 'nonlinear', 'k_damp': k2, 'p': p2
}

s0_nonlinear = [0.0, 0.0, 0.0, 0.0]

print("Running RK4 time-domain simulation (nonlinear)...")
sol_nonlinear = solve_ivp(
    heave_2dof_ode, [0, t_end], s0_nonlinear,
    args=(params_nonlinear,),
    t_eval=t_eval,
    method='RK45',
    rtol=1e-8, atol=1e-10,
    max_step=0.02  # finer for nonlinear
)

x_nl = sol_nonlinear.y[0]
y_nl = sol_nonlinear.y[1]
x_dot_nl = sol_nonlinear.y[2]
y_dot_nl = sol_nonlinear.y[3]
v_rel_nl = x_dot_nl - y_dot_nl

# Instantaneous power: P = k * |v_rel|^p * v_rel^2
P_inst_nl = k2 * np.abs(v_rel_nl)**p2 * v_rel_nl**2

# Average power (last 10 periods)
P_avg_nl = compute_avg_power_2dof(t_eval, sol_nonlinear.y, params_nonlinear, 30, T_period)

# Also compute effective damping and average power from last 10 periods more carefully
mask_ss = t_eval >= 30 * T_period
P_avg_nl_ss = np.trapz(P_inst_nl[mask_ss], t_eval[mask_ss]) / (t_eval[mask_ss][-1] - t_eval[mask_ss][0])

print(f"Nonlinear results:")
print(f"  P_avg = {P_avg_nl:.4f} W (from util), {P_avg_nl_ss:.4f} W (direct)")
print(f"  Max |x| = {np.max(np.abs(x_nl[mask_ss])):.6f} m")
print(f"  Max |y| = {np.max(np.abs(y_nl[mask_ss])):.6f} m")
print(f"  Max |v_rel| = {np.max(np.abs(v_rel_nl[mask_ss])):.6f} m/s")

# Save result1-2.xlsx
print("\nSaving result1-2.xlsx...")
wb2 = openpyxl.Workbook()
ws2 = wb2.active
ws2.title = "Nonlinear damper k=10000 p=0.5"
headers2 = ['t (s)', 'x (m)', 'y (m)', 'x_dot (m/s)', 'y_dot (m/s)', 'v_rel (m/s)', 'P_inst (W)']
for j, h in enumerate(headers2, 1):
    ws2.cell(row=1, column=j, value=h)
for i in range(len(t_eval)):
    ws2.cell(row=i+2, column=1, value=round(t_eval[i], 6))
    ws2.cell(row=i+2, column=2, value=round(float(x_nl[i]), 8))
    ws2.cell(row=i+2, column=3, value=round(float(y_nl[i]), 8))
    ws2.cell(row=i+2, column=4, value=round(float(x_dot_nl[i]), 8))
    ws2.cell(row=i+2, column=5, value=round(float(y_dot_nl[i]), 8))
    ws2.cell(row=i+2, column=6, value=round(float(v_rel_nl[i]), 8))
    ws2.cell(row=i+2, column=7, value=round(float(P_inst_nl[i]), 6))
outpath2 = os.path.join(OUTPUT_DIR, 'result1-2.xlsx')
wb2.save(outpath2)
print(f"  Saved to {outpath2}")

# Print values at check times
print("\n  Time       x(m)        y(m)        x_dot(m/s)  y_dot(m/s)")
for ct in check_times:
    if ct <= t_end:
        idx = np.argmin(np.abs(t_eval - ct))
        print(f"  {ct:5.1f}s  {x_nl[idx]:10.6f}  {y_nl[idx]:10.6f}  {x_dot_nl[idx]:10.6f}  {y_dot_nl[idx]:10.6f}")

# ==============================================================================
# FIGURES
# ==============================================================================

# Time range for plotting (last 5 periods for steady state)
t_plot_start = 35 * T_period
mask_plot = t_eval >= t_plot_start
t_plot = t_eval[mask_plot] - t_plot_start

# ====== Figure 1: Linear damper displacement ======
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(t_plot, x_fd[mask_plot], 'b-', linewidth=1.5, label='Float $x(t)$')
ax1.plot(t_plot, y_fd[mask_plot], 'r--', linewidth=1.5, label='Oscillator $y(t)$')
ax1.set_xlabel('Time $t$ (s)')
ax1.set_ylabel('Displacement (m)')
ax1.set_title('Problem 1 — Linear Damper: Heave Displacements (Steady State)')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p1_linear_disp.pdf'))
plt.close(fig)

# ====== Figure 2: Linear damper velocity ======
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(t_plot, x_dot_fd[mask_plot], 'b-', linewidth=1.5, label='Float $\\dot{x}(t)$')
ax1.plot(t_plot, y_dot_fd[mask_plot], 'r--', linewidth=1.5, label='Oscillator $\\dot{y}(t)$')
ax1.set_xlabel('Time $t$ (s)')
ax1.set_ylabel('Velocity (m/s)')
ax1.set_title('Problem 1 — Linear Damper: Heave Velocities (Steady State)')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p1_linear_vel.pdf'))
plt.close(fig)

# ====== Figure 3: Nonlinear damper displacement ======
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(t_plot, x_nl[mask_plot], 'b-', linewidth=1.5, label='Float $x(t)$')
ax1.plot(t_plot, y_nl[mask_plot], 'r--', linewidth=1.5, label='Oscillator $y(t)$')
ax1.set_xlabel('Time $t$ (s)')
ax1.set_ylabel('Displacement (m)')
ax1.set_title('Problem 1 — Nonlinear Damper: Heave Displacements (Steady State)')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p1_nonlinear_disp.pdf'))
plt.close(fig)

# ====== Figure 4: Nonlinear damper velocity ======
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(t_plot, x_dot_nl[mask_plot], 'b-', linewidth=1.5, label='Float $\\dot{x}(t)$')
ax1.plot(t_plot, y_dot_nl[mask_plot], 'r--', linewidth=1.5, label='Oscillator $\\dot{y}(t)$')
ax1.set_xlabel('Time $t$ (s)')
ax1.set_ylabel('Velocity (m/s)')
ax1.set_title('Problem 1 — Nonlinear Damper: Heave Velocities (Steady State)')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p1_nonlinear_vel.pdf'))
plt.close(fig)

# ====== Figure 5: Displacement comparison (linear vs nonlinear) ======
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.plot(t_plot, x_fd[mask_plot], 'b-', linewidth=1.2, alpha=0.8, label='Linear (c=10000)')
ax1.plot(t_plot, x_nl[mask_plot], 'r--', linewidth=1.2, alpha=0.8, label='Nonlinear (k=10000, p=0.5)')
ax1.set_ylabel('Float $x(t)$ (m)')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
ax2.plot(t_plot, y_fd[mask_plot], 'b-', linewidth=1.2, alpha=0.8, label='Linear (c=10000)')
ax2.plot(t_plot, y_nl[mask_plot], 'r--', linewidth=1.2, alpha=0.8, label='Nonlinear (k=10000, p=0.5)')
ax2.set_xlabel('Time $t$ (s)')
ax2.set_ylabel('Oscillator $y(t)$ (m)')
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)
fig.suptitle('Problem 1 — Linear vs Nonlinear Damper: Displacement Comparison')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p1_comparison_disp.pdf'))
plt.close(fig)

# ====== Figure 6: Relative velocity comparison ======
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(t_plot, np.abs(v_rel_fd[mask_plot]), 'b-', linewidth=1.5, alpha=0.8, label='Linear: $|\\dot{x}-\\dot{y}|$')
ax1.plot(t_plot, np.abs(v_rel_nl[mask_plot]), 'r--', linewidth=1.5, alpha=0.8, label='Nonlinear: $|\\dot{x}-\\dot{y}|$')
ax1.set_xlabel('Time $t$ (s)')
ax1.set_ylabel('Relative Velocity Magnitude (m/s)')
ax1.set_title('Problem 1 — Relative Velocity Comparison (Key for Power)')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p1_comparison_relvel.pdf'))
plt.close(fig)

# ====== Figure 7: Instantaneous power time series ======
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(t_plot, P_inst_fd[mask_plot], 'b-', linewidth=1.2, alpha=0.8, label=f'Linear (avg={P_avg_fd:.2f} W)')
ax1.plot(t_plot, P_inst_nl[mask_plot], 'r--', linewidth=1.2, alpha=0.8, label=f'Nonlinear (avg={P_avg_nl:.2f} W)')
ax1.set_xlabel('Time $t$ (s)')
ax1.set_ylabel('Instantaneous Power $P(t)$ (W)')
ax1.set_title('Problem 1 — PTO Instantaneous Power (Steady State)')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p1_power_time.pdf'))
plt.close(fig)

# ====== Figure 8: Average power bar chart ======
fig, ax1 = plt.subplots(figsize=(6, 5))
cases = ['Linear\n(c=10000)', 'Nonlinear\n(k=10000, p=0.5)']
powers = [P_avg_fd, P_avg_nl]
colors = ['#3498db', '#e74c3c']
bars = ax1.bar(cases, powers, color=colors, width=0.5, edgecolor='black', linewidth=0.8)
for bar, val in zip(bars, powers):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(powers)*0.02,
             f'{val:.2f} W', ha='center', fontsize=12, fontweight='bold')
ax1.set_ylabel('Average Power (W)')
ax1.set_title('Problem 1 — Average PTO Power Comparison')
ax1.grid(True, alpha=0.2, axis='y')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p1_power_avg_bar.pdf'))
plt.close(fig)

# ====== Figure 9: Phase portraits (2x2 subplot) ======
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Linear float
axes[0, 0].plot(x_fd[mask_plot], x_dot_fd[mask_plot], 'b-', linewidth=1.0, alpha=0.7)
axes[0, 0].set_xlabel('$x$ (m)')
axes[0, 0].set_ylabel('$\\dot{x}$ (m/s)')
axes[0, 0].set_title('Linear: Float Phase Portrait')
axes[0, 0].grid(True, alpha=0.3)

# Linear oscillator
axes[0, 1].plot(y_fd[mask_plot], y_dot_fd[mask_plot], 'b-', linewidth=1.0, alpha=0.7)
axes[0, 1].set_xlabel('$y$ (m)')
axes[0, 1].set_ylabel('$\\dot{y}$ (m/s)')
axes[0, 1].set_title('Linear: Oscillator Phase Portrait')
axes[0, 1].grid(True, alpha=0.3)

# Nonlinear float
axes[1, 0].plot(x_nl[mask_plot], x_dot_nl[mask_plot], 'r-', linewidth=1.0, alpha=0.7)
axes[1, 0].set_xlabel('$x$ (m)')
axes[1, 0].set_ylabel('$\\dot{x}$ (m/s)')
axes[1, 0].set_title('Nonlinear: Float Phase Portrait')
axes[1, 0].grid(True, alpha=0.3)

# Nonlinear oscillator
axes[1, 1].plot(y_nl[mask_plot], y_dot_nl[mask_plot], 'r-', linewidth=1.0, alpha=0.7)
axes[1, 1].set_xlabel('$y$ (m)')
axes[1, 1].set_ylabel('$\\dot{y}$ (m/s)')
axes[1, 1].set_title('Nonlinear: Oscillator Phase Portrait')
axes[1, 1].grid(True, alpha=0.3)

fig.suptitle('Problem 1 — Phase Portraits: Linear vs Nonlinear Damper')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p1_phase_portrait.pdf'))
plt.close(fig)

# ====== Figure 10: FD vs TD validation (linear case) — displacement envelope ======
# Show that time-domain converges to frequency-domain after transients
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

# Full time history with envelope
t_full = t_eval
ax1.plot(t_full, x_fd, 'b-', linewidth=0.8, alpha=0.6, label='FD (steady-state)')
ax1.plot(t_full, x_td, 'r-', linewidth=0.8, alpha=0.6, label='TD (with transients)')
ax1.set_xlabel('Time $t$ (s)')
ax1.set_ylabel('Float $x(t)$ (m)')
ax1.set_title('FD vs TD Validation: Float Displacement (Full 40 Periods)')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
ax1.axvline(x=30*T_period, color='gray', linestyle=':', alpha=0.5, label='Burn-in end')
ax1.text(30*T_period + 1, ax1.get_ylim()[1]*0.9, 'Steady state', fontsize=9, color='gray')

# Zoom: last 5 periods — should match perfectly
ax2.plot(t_plot, x_fd[mask_plot], 'b-', linewidth=1.5, label='FD')
ax2.plot(t_plot, x_td[mask_plot], 'r--', linewidth=1.5, label='TD')
ax2.set_xlabel('Time $t$ (s)')
ax2.set_ylabel('Float $x(t)$ (m)')
ax2.set_title('FD vs TD Validation: Float Displacement (Steady State Zoom)')
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p1_fd_vs_td.pdf'))
plt.close(fig)

# ====== Summary ======
print("\n" + "="*60)
print("Problem 1 Complete!")
print("="*60)
print(f"Case (1) Linear (c=10000):    P_avg = {P_avg_fd:.4f} W")
print(f"Case (2) Nonlinear (k=10000, p=0.5): P_avg = {P_avg_nl:.4f} W")
print(f"FD-TD validation (linear):    ΔP = {abs(P_avg_fd - P_avg_td)/P_avg_fd*100:.4f}%")
print(f"\nOutput files:")
print(f"  {outpath1}")
print(f"  {outpath2}")
print(f"\nFigures saved to: {FIG_DIR}/")
for f in ['fig_p1_linear_disp.pdf', 'fig_p1_linear_vel.pdf',
          'fig_p1_nonlinear_disp.pdf', 'fig_p1_nonlinear_vel.pdf',
          'fig_p1_comparison_disp.pdf', 'fig_p1_comparison_relvel.pdf',
          'fig_p1_power_time.pdf', 'fig_p1_power_avg_bar.pdf',
          'fig_p1_phase_portrait.pdf', 'fig_p1_fd_vs_td.pdf']:
    print(f"  {f}")
