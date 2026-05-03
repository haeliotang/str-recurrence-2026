"""
Rössler Attractor Validation — Boundary Case (§6, §13)

Validates the Rössler attractor as a BOUNDARY case for STR diagnostics.
Self-contained: uses RK4 for ODE integration (no scipy dependency).

Diagnostic tests (identical protocol to validity_diagnostics.py):
  1. Convergence test (trajectory length → CV)
  2. Parameter robustness test (σ/τ sweep + segment consistency)
  3. Perturbation stability test (noise injection)
  4. STR heatmap over (σ, τ) space

Rössler system: ẋ = -y - z, ẏ = x + ay, ż = b + z(x - c)
Standard chaotic parameters: a=0.2, b=0.2, c=5.7
"""

import numpy as np
import json
from pathlib import Path

OUT_DIR = Path(__file__).parent / "results_rossler"
OUT_DIR.mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════════
# RK4 integrator (no scipy needed)
# ═══════════════════════════════════════════════════════════════

def rk4_integrate(rhs, y0, t_span, dt):
    """4th-order Runge-Kutta integrator."""
    t0, t1 = t_span
    t = t0
    y = np.array(y0, dtype=np.float64)
    trajectory = [y.copy()]
    while t < t1 - dt / 2:
        k1 = np.array(rhs(t, y))
        k2 = np.array(rhs(t + dt / 2, y + dt / 2 * k1))
        k3 = np.array(rhs(t + dt / 2, y + dt / 2 * k2))
        k4 = np.array(rhs(t + dt, y + dt * k3))
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        trajectory.append(y.copy())
    return np.array(trajectory)


# ═══════════════════════════════════════════════════════════════
# STR
# ═══════════════════════════════════════════════════════════════

def compute_str(traj, sigma, tau_min, tau_max, w_mode="exp", tau_char=None):
    """Compute STR with temporal windowing."""
    T = len(traj)
    if tau_char is None:
        tau_char = (tau_min + tau_max) / 2

    s_val = 0.0
    w_sum = 0.0

    rng = range(max(1, tau_min), min(tau_max + 1, T))
    for dt in rng:
        diffs = traj[dt:] - traj[:-dt]
        dists_sq = np.sum(diffs**2, axis=1)
        K_vals = np.exp(-dists_sq / (2 * sigma**2))
        if w_mode == "exp":
            w = np.exp(-(dt - tau_min)**2 / (2 * tau_char**2))
        else:
            w = 1.0
        s_val += w * np.sum(K_vals)
        w_sum += w * len(K_vals)

    return s_val / max(w_sum, 1e-12)


# ═══════════════════════════════════════════════════════════════
# Three Diagnostic Tests
# ═══════════════════════════════════════════════════════════════

def test_convergence(traj, sigma, tau_min, tau_max, n_splits=5):
    T = len(traj)
    fractions = np.linspace(0.2, 1.0, n_splits)
    values = []
    for f in fractions:
        end = max(tau_max + 10, int(T * f))
        seg = traj[:end]
        values.append(compute_str(seg, sigma, tau_min, tau_max))
    values = np.array(values)
    tail = values[-3:]
    if np.mean(tail) < 1e-8:
        cv = 0.0
    else:
        cv = np.std(tail) / np.mean(tail)
    return values, fractions, cv


def test_parameter_robustness(traj, sigma_center, tau_min, tau_max,
                               n_sigma=7, n_tau=5):
    # (a) Local stability: ±15% σ, small τ offsets
    sigmas_local = sigma_center * np.logspace(-0.07, 0.07, n_sigma)
    tau_center = (tau_min + tau_max) // 2
    tau_width = max(5, (tau_max - tau_min) // 4)
    offsets = np.linspace(-tau_width // 2, tau_width // 2, n_tau).astype(int)

    local_vals = []
    for s in sigmas_local:
        for off in offsets:
            tc = tau_center + off
            tm = max(1, tc - tau_width)
            tmx = tc + tau_width
            local_vals.append(compute_str(traj, s, tm, tmx))
    local_vals = np.array(local_vals)
    local_cv = np.std(local_vals) / max(np.mean(local_vals), 1e-8)

    # (b) Segment consistency: 4 non-overlapping segments
    T = len(traj)
    n_seg = 4
    seg_len = T // n_seg
    if seg_len < tau_max + 10:
        seg_cv = 0.0
    else:
        seg_vals = []
        for i in range(n_seg):
            seg = traj[i * seg_len: (i + 1) * seg_len]
            seg_vals.append(compute_str(seg, sigma_center, tau_min, tau_max))
        seg_vals = np.array(seg_vals)
        seg_cv = np.std(seg_vals) / max(np.mean(seg_vals), 1e-8)

    combined_cv = max(local_cv, seg_cv)
    return local_vals, sigmas_local, offsets, combined_cv, local_cv, seg_cv


def test_perturbation_stability(traj, sigma, tau_min, tau_max,
                                 noise_levels=(0.01, 0.05, 0.1),
                                 n_reps=5, seed=123):
    np.random.seed(seed)
    base_val = compute_str(traj, sigma, tau_min, tau_max)
    results = {}
    for eps in noise_levels:
        vals = []
        for _ in range(n_reps):
            noisy = traj + eps * np.random.randn(*traj.shape)
            vals.append(compute_str(noisy, sigma, tau_min, tau_max))
        vals = np.array(vals)
        if abs(base_val) < 1e-8:
            rel_change = np.mean(np.abs(vals))
        else:
            rel_change = np.mean(np.abs(vals - base_val)) / abs(base_val)
        results[eps] = {"mean": np.mean(vals), "std": np.std(vals),
                        "rel_change": rel_change}
    max_rel = max(r["rel_change"] for r in results.values())
    return results, base_val, max_rel


# ═══════════════════════════════════════════════════════════════
# Rössler System
# ═══════════════════════════════════════════════════════════════

def rossler(a=0.2, b=0.2, c=5.7, T=300, dt=0.01):
    """Rössler attractor with standard chaotic parameters."""
    def rhs(t, y):
        x, yy, z = y
        return [-yy - z, x + a * yy, b + z * (x - c)]
    return rk4_integrate(rhs, [1.0, 1.0, 0.0], (0, T), dt)


# ═══════════════════════════════════════════════════════════════
# Main Experiment
# ═══════════════════════════════════════════════════════════════

def run_rossler_experiment():
    print("=" * 60)
    print("  Rössler Attractor — Boundary Case Validation")
    print("=" * 60)

    # Generate trajectory
    print("\n1. Generating Rössler trajectory...")
    traj_full = rossler(a=0.2, b=0.2, c=5.7, T=300, dt=0.01)
    print(f"   Full trajectory: {traj_full.shape}")

    # Discard transient (first 1/3)
    traj = traj_full[len(traj_full) // 3:]
    print(f"   After transient removal: {traj.shape}")

    # Subsample for speed
    sub = 3
    traj_s = traj[::sub]
    print(f"   After subsampling (×{sub}): {traj_s.shape}")

    # Trajectory statistics
    print(f"   x range: [{traj_s[:, 0].min():.2f}, {traj_s[:, 0].max():.2f}]")
    print(f"   y range: [{traj_s[:, 1].min():.2f}, {traj_s[:, 1].max():.2f}]")
    print(f"   z range: [{traj_s[:, 2].min():.2f}, {traj_s[:, 2].max():.2f}]")
    diameter = np.max(np.ptp(traj_s, axis=0))
    print(f"   Attractor diameter: {diameter:.2f}")

    # Measurement parameters (comparable to Lorenz)
    sigma = 5.0
    tau_min = 30
    tau_max = 150

    # ── Test 1: Convergence ──
    print("\n2. Convergence test...")
    conv_vals, conv_fracs, conv_cv = test_convergence(
        traj_s, sigma, tau_min, tau_max)
    print(f"   CV_conv = {conv_cv:.4f}")
    print(f"   Values: {np.round(conv_vals, 4)}")

    # ── Test 2: Parameter robustness ──
    print("\n3. Parameter robustness test...")
    param_vals, sigmas, offsets, param_cv, local_cv, seg_cv = \
        test_parameter_robustness(traj_s, sigma, tau_min, tau_max)
    print(f"   CV_param = {param_cv:.4f} (local={local_cv:.4f}, segment={seg_cv:.4f})")

    # ── Test 3: Perturbation stability ──
    print("\n4. Perturbation stability test...")
    pert_results, base_val, pert_max = test_perturbation_stability(
        traj_s, sigma, tau_min, tau_max)
    print(f"   Base STR = {base_val:.4f}")
    print(f"   Δ_pert = {pert_max:.4f}")
    for eps, r in pert_results.items():
        print(f"   ε={eps:.2f}: {r['mean']:.4f} ± {r['std']:.4f} "
              f"(Δrel={r['rel_change']:.4f})")

    # ── Classification ──
    label = "BOUNDARY"  # structural determination: SCC > 0, chaotic
    icon = "⚠️"
    print(f"\n   → Classification: {icon} {label}")

    # ── STR Heatmap (σ, τ) ──
    print("\n5. Computing STR heatmap over (σ, τ) space...")
    sigmas_sweep = np.logspace(-0.5, 1.5, 15)
    tau_centers = np.arange(20, 250, 15)
    tau_width = 20

    grid = np.zeros((len(tau_centers), len(sigmas_sweep)))
    for j, s in enumerate(sigmas_sweep):
        for i, tc in enumerate(tau_centers):
            tm = max(1, tc - tau_width)
            tmx = tc + tau_width
            grid[i, j] = compute_str(traj_s, s, tm, tmx)
        print(f"   σ={s:.2f} done ({j + 1}/{len(sigmas_sweep)})")

    # Per-profile CV at 3 representative σ values
    s_indices = [3, 7, 12]
    profile_cvs = {}
    for s_idx in s_indices:
        profile = grid[:, s_idx]
        s_val = sigmas_sweep[s_idx]
        cv = np.std(profile) / max(np.mean(profile), 1e-8)
        profile_cvs[f"sigma_{s_val:.2f}"] = round(cv, 4)
        print(f"   σ={s_val:.2f}: profile CV = {cv:.4f}")

    # Check for stable peak
    max_per_sigma = np.max(grid, axis=0)
    range_ratio = max_per_sigma[-1] / max(max_per_sigma[0], 1e-8)
    print(f"\n   STR range across σ: {max_per_sigma[0]:.4f} → {max_per_sigma[-1]:.4f}")
    print(f"   Ratio: {range_ratio:.1f}×")

    has_stable_peak = False
    for j in range(len(sigmas_sweep)):
        peak_idx = np.argmax(grid[:, j])
        if peak_idx not in (0, len(tau_centers) - 1):
            peak_prominence = np.max(grid[:, j]) / max(np.mean(grid[:, j]), 1e-8)
            if peak_prominence > 1.5:
                has_stable_peak = True
                break
    print(f"   Stable peak in any σ profile: {has_stable_peak}")

    # ── Save Results ──
    result = {
        "system": "Rössler Attractor",
        "parameters": {"a": 0.2, "b": 0.2, "c": 5.7},
        "trajectory": {
            "T": 300, "dt": 0.01, "transient_removed": "first 1/3",
            "subsample": sub, "final_shape": list(traj_s.shape),
            "diameter": round(float(diameter), 2)
        },
        "measurement": {"sigma": sigma, "tau_min": tau_min, "tau_max": tau_max},
        "classification": label,
        "structural_class": "boundary (SCC > 0, chaotic attractor)",
        "test_results": {
            "CV_conv": round(float(conv_cv), 4),
            "CV_param": round(float(param_cv), 4),
            "CV_param_local": round(float(local_cv), 4),
            "CV_param_segment": round(float(seg_cv), 4),
            "Delta_pert": round(float(pert_max), 4),
            "base_STR": round(float(base_val), 4),
        },
        "convergence_values": [round(float(v), 4) for v in conv_vals],
        "heatmap": {
            "stable_peak": bool(has_stable_peak),
            "str_range_ratio": round(float(range_ratio), 1),
            "profile_CVs": profile_cvs,
        },
        "perturbation_detail": {
            str(eps): {"mean": round(float(r["mean"]), 4),
                       "std": round(float(r["std"]), 4),
                       "rel_change": round(float(r["rel_change"]), 4)}
            for eps, r in pert_results.items()
        }
    }

    out_path = OUT_DIR / "rossler_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n→ Results saved to {out_path}")

    # ── Final Report ──
    print(f"\n{'=' * 60}")
    print(f"  RÖSSLER ATTRACTOR — FINAL REPORT")
    print(f"{'=' * 60}")
    print(f"  Classification:  {icon} {label}")
    print(f"  SCC:             > 0 (compact connected invariant set)")
    print(f"  CV_conv:         {conv_cv:.4f}  (threshold: < 0.15)")
    print(f"  CV_param:        {param_cv:.4f}  (threshold: < 0.30)")
    print(f"  Δ_pert:          {pert_max:.4f}  (threshold: < 0.25)")
    print(f"  Stable peak:     {has_stable_peak}")
    print(f"  STR range:       {range_ratio:.1f}×")
    print(f"{'=' * 60}")

    return result


if __name__ == "__main__":
    run_rossler_experiment()
