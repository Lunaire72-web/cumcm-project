#!/usr/bin/env python3
"""
CUMCM 2022 Problem A — Problem 2: Optimal Damper Design (Heave-Only)
=====================================================================
Two cases:
  (1) Constant damping coefficient c ∈ [0, 100000] — optimize c
  (2) Nonlinear damping: c = k × |v_rel|^p, k ∈ [0, 100000], p ∈ [0, 1]
      — optimize (k, p)

Method: Grid search + differential evolution for both cases.

Outputs:
  - Optimal parameters and maximum power printed
  - 8 publication-quality figures
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os, sys, time
from multiprocessing import Pool, cpu_count
from functools import partial

sys.path.insert(0, os.path.dirname(__file__))
from utils import (
    load_wave_params, get_all_params,
    heave_2dof_fd, heave_2dof_ode,
    compute_power_2dof_from_complex, compute_avg_power_2dof,
    M_FLOAT, M_OSC, K_S, K_H
)
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar, differential_evolution

# ==============================================================================
# Setup
# ==============================================================================

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 11,
    'axes.labelsize': 12, 'axes.titlesize': 13, 'legend.fontsize': 10,
    'figure.dpi': 150, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
})

FIG_DIR = os.path.join(os.path.dirname(__file__), '..', 'texfile', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

wp = load_wave_params(2)
omega = wp['omega']
T_period = 2 * np.pi / omega
mu_h = wp['mu_h']
lambda_h = wp['lambda_h']
f_amp = wp['f_amp']

print(f"Problem 2 Setup:")
print(f"  ω = {omega:.4f} rad/s, T = {T_period:.4f} s")
print(f"  μ_h = {mu_h:.3f} kg, λ_h = {lambda_h:.4f} N·s/m")
print(f"  f_amp = {f_amp:.1f} N")

# ==============================================================================
# Case (1): Constant Damper c ∈ [0, 100000]
# ==============================================================================

print("\n" + "="*60)
print("Case (1): Optimal constant damper c")
print("="*60)

# Coarse grid search (log-spaced)
c_grid = np.logspace(0, 5, 2000)  # 1 to 100000
P_grid = np.zeros_like(c_grid)

for i, ci in enumerate(c_grid):
    X, Y = heave_2dof_fd(omega, mu_h, lambda_h, c=ci, f_amp=f_amp)
    P_grid[i] = compute_power_2dof_from_complex(omega, ci, X, Y)

c_coarse_opt = c_grid[np.argmax(P_grid)]
P_coarse_max = np.max(P_grid)

print(f"Coarse grid (2000 pts): c_opt ≈ {c_coarse_opt:.2f}, P_max = {P_coarse_max:.4f} W")

# Refined optimization near coarse optimum
def neg_P_linear(c):
    c = float(np.atleast_1d(c)[0])
    X, Y = heave_2dof_fd(omega, mu_h, lambda_h, c=c, f_amp=f_amp)
    return -compute_power_2dof_from_complex(omega, c, X, Y)

result_bounded = minimize_scalar(
    neg_P_linear,
    bounds=(max(1, c_coarse_opt*0.3), min(100000, c_coarse_opt*3)),
    method='bounded'
)
c_opt_1 = result_bounded.x
P_max_1 = -result_bounded.fun

print(f"Refined: c_opt = {c_opt_1:.2f} N·s/m, P_max = {P_max_1:.4f} W")

# Differential evolution validation
print("Running differential evolution...")
bounds_de = [(1, 100000)]
result_de_1 = differential_evolution(
    neg_P_linear, bounds_de,
    maxiter=100, popsize=15, tol=1e-8, seed=42,
    polish=True
)
c_de_1 = result_de_1.x[0]
P_de_1 = -result_de_1.fun

print(f"DE: c_opt = {c_de_1:.2f} N·s/m, P_max = {P_de_1:.4f} W")
print(f"Grid vs DE: c diff = {abs(c_opt_1 - c_de_1)/c_opt_1*100:.4f}%, "
      f"P diff = {abs(P_max_1 - P_de_1)/P_max_1*100:.6f}%")

# ==============================================================================
# Case (2): Nonlinear Damper k ∈ [0, 100000], p ∈ [0, 1]
# ==============================================================================

print("\n" + "="*60)
print("Case (2): Optimal nonlinear damper (k, p)")
print("="*60)

# ODE solver for a single (k, p)
def simulate_nonlinear(k, p, omega, mu_h, lambda_h, f_amp):
    """Run ODE for nonlinear damper and return average power (last 10 of 40 periods)."""
    T = 2 * np.pi / omega
    t_end = 40 * T
    # Ensure t_eval does not exceed t_span due to floating point
    n_pts = int(np.floor(t_end / 0.2)) + 1
    t_eval = np.linspace(0, n_pts * 0.2, n_pts + 1)
    t_eval = t_eval[t_eval <= t_end + 1e-12]

    params = {
        'M_float': M_FLOAT, 'mu_h': mu_h, 'lambda_h': lambda_h,
        'k_h': K_H, 'k_s': K_S, 'm_osc': M_OSC,
        'omega': omega, 'f_amp': f_amp,
        'damper_type': 'nonlinear', 'k_damp': k, 'p': p
    }

    # Edge case: no damping
    if k < 1e-6:
        return 0.0

    try:
        sol = solve_ivp(
            heave_2dof_ode, [0, t_end], [0, 0, 0, 0],
            args=(params,),
            t_eval=t_eval,
            method='RK45', rtol=1e-6, atol=1e-8,
            max_step=0.05
        )

        # Average power over last 10 periods
        burn_in = 30 * T
        mask = t_eval >= burn_in
        if np.sum(mask) < 10:
            return -1.0
        v_rel = sol.y[2, mask] - sol.y[3, mask]
        # Use max(|v_rel|, epsilon) for p near 0 stability
        eps = 1e-10
        P_inst = k * np.maximum(np.abs(v_rel), eps)**p * v_rel**2
        P_avg = np.trapz(P_inst, t_eval[mask]) / (t_eval[mask][-1] - t_eval[mask][0])
        return float(P_avg)
    except Exception as e:
        # Don't spam output for expected failures
        return -1.0

# Coarse grid: k log-spaced, p linear
N_K_COARSE = 20
N_P_COARSE = 21
k_coarse = np.logspace(1, 5, N_K_COARSE)  # 10 to 100000
p_coarse = np.linspace(0, 1, N_P_COARSE)

print(f"Coarse grid: {N_K_COARSE}×{N_P_COARSE} = {N_K_COARSE*N_P_COARSE} points")
print(f"Using {cpu_count()} CPU cores for parallel evaluation")

# Parallel evaluation
t_start = time.time()
tasks = [(k, p, omega, mu_h, lambda_h, f_amp)
         for k in k_coarse for p in p_coarse]

with Pool(processes=max(1, cpu_count()-1)) as pool:
    P_coarse_flat = pool.starmap(simulate_nonlinear, tasks)

P_coarse = np.array(P_coarse_flat).reshape(N_K_COARSE, N_P_COARSE)
t_elapsed = time.time() - t_start
print(f"Coarse grid complete in {t_elapsed:.1f}s ({t_elapsed/len(tasks):.2f}s per eval)")

# Find coarse optimum
idx_coarse = np.argmax(P_coarse)
k_idx, p_idx = np.unravel_index(idx_coarse, P_coarse.shape)
k_coarse_opt = k_coarse[k_idx]
p_coarse_opt = p_coarse[p_idx]
P_coarse_max = P_coarse[k_idx, p_idx]
print(f"Coarse optimum: k={k_coarse_opt:.2f}, p={p_coarse_opt:.3f}, P={P_coarse_max:.4f} W")

# Fine grid around coarse optimum
k_range = [max(10, k_coarse_opt*0.3), min(100000, k_coarse_opt*3)]
p_range = [max(0, p_coarse_opt-0.15), min(1, p_coarse_opt+0.15)]

N_K_FINE = 30
N_P_FINE = 21
k_fine = np.linspace(k_range[0], k_range[1], N_K_FINE)
p_fine = np.linspace(p_range[0], p_range[1], N_P_FINE)

print(f"Fine grid: {N_K_FINE}×{N_P_FINE} = {N_K_FINE*N_P_FINE} points")
print(f"  k ∈ [{k_range[0]:.1f}, {k_range[1]:.1f}]")
print(f"  p ∈ [{p_range[0]:.3f}, {p_range[1]:.3f}]")

t_start2 = time.time()
tasks_fine = [(k, p, omega, mu_h, lambda_h, f_amp)
              for k in k_fine for p in p_fine]

with Pool(processes=max(1, cpu_count()-1)) as pool:
    P_fine_flat = pool.starmap(simulate_nonlinear, tasks_fine)

P_fine = np.array(P_fine_flat).reshape(N_K_FINE, N_P_FINE)
t_elapsed2 = time.time() - t_start2
print(f"Fine grid complete in {t_elapsed2:.1f}s")

# Find fine optimum
idx_fine = np.argmax(P_fine)
k_idx_f, p_idx_f = np.unravel_index(idx_fine, P_fine.shape)
k_opt_2 = k_fine[k_idx_f]
p_opt_2 = p_fine[p_idx_f]
P_max_2 = P_fine[k_idx_f, p_idx_f]
print(f"Fine optimum: k={k_opt_2:.2f}, p={p_opt_2:.4f}, P={P_max_2:.4f} W")

# ==============================================================================
# FIGURES
# ==============================================================================

# ====== Figure 1: P(c) curve for constant damper ======
fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(c_grid, P_grid, 'b-', linewidth=1.5, alpha=0.8)
ax1.axvline(x=c_opt_1, color='r', linestyle='--', linewidth=1.5,
            label=f'Optimum: $c^*$ = {c_opt_1:.1f} N·s/m')
ax1.axhline(y=P_max_1, color='r', linestyle=':', linewidth=1, alpha=0.5)
ax1.plot(c_opt_1, P_max_1, 'ro', markersize=8)
ax1.set_xscale('log')
ax1.set_xlabel('Damping Coefficient $c$ (N·s/m)')
ax1.set_ylabel('Average Power $P_{avg}$ (W)')
ax1.set_title('Problem 2(1) — Average Power vs Linear Damping Coefficient')
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3)
ax1.text(c_opt_1*1.1, P_max_1*0.95,
         f'$P_{{\\rm max}}$ = {P_max_1:.2f} W\n$c^*$ = {c_opt_1:.1f} N·s/m',
         fontsize=10, bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8))
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p2_linear_power_vs_c.pdf'))
plt.close(fig)

# ====== Figure 2: P(k,p) filled contour ======
fig, ax1 = plt.subplots(figsize=(10, 7))
K_mesh, P_mesh = np.meshgrid(k_coarse, p_coarse)
contour = ax1.contourf(K_mesh, P_mesh, P_coarse.T, levels=30, cmap='viridis')
ax1.plot(k_opt_2, p_opt_2, 'r*', markersize=15, markeredgecolor='white', markeredgewidth=1.5)
cbar = fig.colorbar(contour, ax=ax1, label='Average Power (W)')
ax1.set_xscale('log')
ax1.set_xlabel('Proportionality Coefficient $k$ (N·s$^{1-p}$/m$^{1-p}$)')
ax1.set_ylabel('Power Exponent $p$')
ax1.set_title('Problem 2(2) — Average Power vs $(k, p)$ (Coarse Grid)')
ax1.text(k_opt_2*1.2, p_opt_2,
         f'$k^*$={k_opt_2:.1f}, $p^*$={p_opt_2:.3f}\n$P_{{\\rm max}}$={P_max_2:.3f} W',
         fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p2_nonlinear_grid_contour.pdf'))
plt.close(fig)

# ====== Figure 3: P(k,p) 3D surface ======
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')
K_mesh3, P_mesh3 = np.meshgrid(k_coarse, p_coarse)
surf = ax.plot_surface(np.log10(K_mesh3), P_mesh3, P_coarse.T,
                       cmap='viridis', edgecolor='none', alpha=0.9)
ax.plot([np.log10(k_opt_2)], [p_opt_2], [P_max_2], 'r*', markersize=15)
ax.set_xlabel('$\\log_{10}(k)$')
ax.set_ylabel('$p$')
ax.set_zlabel('$P_{avg}$ (W)')
ax.set_title('Problem 2(2) — Power Surface $P(k, p)$')
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='W')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p2_nonlinear_grid_3d.pdf'))
plt.close(fig)

# ====== Figure 4: k cross-section at optimal p ======
fig, ax1 = plt.subplots(figsize=(10, 5))
# Find the p index closest to optimal
p_idx_opt = np.argmin(np.abs(p_fine - p_opt_2))
P_k_slice = P_fine[:, p_idx_opt]
ax1.plot(k_fine, P_k_slice, 'b-', linewidth=1.5)
ax1.axvline(x=k_opt_2, color='r', linestyle='--', label=f'$k^*$ = {k_opt_2:.1f}')
ax1.plot(k_opt_2, P_max_2, 'ro', markersize=8)
ax1.set_xlabel('Proportionality Coefficient $k$')
ax1.set_ylabel('Average Power $P_{avg}$ (W)')
ax1.set_title(f'Problem 2(2) — Power vs $k$ at $p$ = {p_opt_2:.4f}')
ax1.legend()
ax1.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p2_k_cross_section.pdf'))
plt.close(fig)

# ====== Figure 5: p cross-section at optimal k ======
k_idx_opt = np.argmin(np.abs(k_fine - k_opt_2))
P_p_slice = P_fine[k_idx_opt, :]
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(p_fine, P_p_slice, 'b-', linewidth=1.5)
ax1.axvline(x=p_opt_2, color='r', linestyle='--', label=f'$p^*$ = {p_opt_2:.4f}')
ax1.plot(p_opt_2, P_max_2, 'ro', markersize=8)
ax1.set_xlabel('Power Exponent $p$')
ax1.set_ylabel('Average Power $P_{avg}$ (W)')
ax1.set_title(f'Problem 2(2) — Power vs $p$ at $k$ = {k_opt_2:.1f}')
ax1.legend()
ax1.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p2_p_cross_section.pdf'))
plt.close(fig)

# ====== Figure 6: Optimal dumper comparison (linear vs nonlinear) ======
fig, ax1 = plt.subplots(figsize=(7, 5))
cases = ['Linear Optimal\n(c=' + f'{c_opt_1:.0f}' + ')',
         'Nonlinear Optimal\n(k=' + f'{k_opt_2:.0f}' + ', p=' + f'{p_opt_2:.3f}' + ')']
powers = [P_max_1, P_max_2]
colors = ['#2980b9', '#e67e22']
bars = ax1.bar(cases, powers, color=colors, width=0.5, edgecolor='black', linewidth=0.8)
for bar, val in zip(bars, powers):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(powers)*0.02,
             f'{val:.2f} W', ha='center', fontsize=12, fontweight='bold')
ax1.set_ylabel('Maximum Average Power (W)')
ax1.set_title('Problem 2 — Optimal Power: Linear vs Nonlinear Damper')
ax1.grid(True, alpha=0.2, axis='y')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p2_opt_vs_linear_comparison.pdf'))
plt.close(fig)

# ====== Figure 7: DE convergence curve ======
# Re-run DE with tracking
print("\nRe-running DE with convergence tracking...")
de_history = []
def callback_de(xk, convergence):
    val = -neg_P_linear(xk)
    de_history.append(val)

result_de_tracked = differential_evolution(
    neg_P_linear, bounds_de,
    maxiter=100, popsize=15, tol=1e-8, seed=42,
    polish=False, callback=callback_de
)

fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(de_history, 'b-', linewidth=1.5)
ax1.axhline(y=P_max_1, color='r', linestyle='--', alpha=0.5, label=f'Grid optimum: {P_max_1:.2f} W')
ax1.set_xlabel('DE Iteration')
ax1.set_ylabel('Best Fitness (Average Power, W)')
ax1.set_title('Problem 2(1) — Differential Evolution Convergence')
ax1.legend()
ax1.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p2_de_convergence.pdf'))
plt.close(fig)

# ====== Figure 8: Optimal time series (linear case) ======
X_opt, Y_opt = heave_2dof_fd(omega, mu_h, lambda_h, c=c_opt_1, f_amp=f_amp)

T = T_period
t_plot = np.linspace(0, 5*T, 500)
x_opt = np.abs(X_opt) * np.cos(omega * t_plot + np.angle(X_opt))
y_opt = np.abs(Y_opt) * np.cos(omega * t_plot + np.angle(Y_opt))
x_dot_opt = -omega * np.abs(X_opt) * np.sin(omega * t_plot + np.angle(X_opt))
y_dot_opt = -omega * np.abs(Y_opt) * np.sin(omega * t_plot + np.angle(Y_opt))
v_rel_opt = x_dot_opt - y_dot_opt
P_opt_inst = c_opt_1 * v_rel_opt**2

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

ax1.plot(t_plot, x_opt, 'b-', linewidth=1.5, label='Float $x(t)$')
ax1.plot(t_plot, y_opt, 'r--', linewidth=1.5, label='Oscillator $y(t)$')
ax1.set_ylabel('Displacement (m)')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)

ax2.plot(t_plot, v_rel_opt, 'g-', linewidth=1.5)
ax2.set_ylabel('Relative Velocity (m/s)')
ax2.grid(True, alpha=0.3)

ax3.plot(t_plot, P_opt_inst, 'purple', linewidth=1.5)
ax3.axhline(y=P_max_1, color='gray', linestyle=':', label=f'$P_{{\\rm avg}}$ = {P_max_1:.2f} W')
ax3.set_xlabel('Time $t$ (s)')
ax3.set_ylabel('Power $P(t)$ (W)')
ax3.legend(loc='upper right')
ax3.grid(True, alpha=0.3)

fig.suptitle(f'Problem 2(1) — Optimal Response: $c^*$ = {c_opt_1:.1f} N·s/m')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig_p2_optimal_timeseries.pdf'))
plt.close(fig)

# ==============================================================================
# Summary
# ==============================================================================

print("\n" + "="*60)
print("Problem 2 Complete!")
print("="*60)
print(f"Case (1) Constant damper:")
print(f"  Grid search:   c* = {c_opt_1:.2f} N·s/m, P_max = {P_max_1:.4f} W")
print(f"  DE validation: c* = {c_de_1:.2f} N·s/m, P_max = {P_de_1:.4f} W")
print(f"  Agreement:     Δc = {abs(c_opt_1-c_de_1)/c_opt_1*100:.4f}%, ΔP = {abs(P_max_1-P_de_1)/P_max_1*100:.6f}%")
print(f"")
print(f"Case (2) Nonlinear damper:")
print(f"  Coarse grid:   k* = {k_coarse_opt:.2f}, p* = {p_coarse_opt:.3f}, P_max = {P_coarse_max:.4f} W")
print(f"  Fine grid:     k* = {k_opt_2:.2f}, p* = {p_opt_2:.4f}, P_max = {P_max_2:.4f} W")
print(f"")
print(f"Comparison: Linear optimal ({P_max_1:.4f} W) vs Nonlinear optimal ({P_max_2:.4f} W)")
print(f"  Difference: {(P_max_2-P_max_1)/P_max_1*100:.2f}%")
