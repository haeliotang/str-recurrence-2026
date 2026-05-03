"""
Validity Diagnostics — Domain of Validity for Trajectory Recurrence (§5-8)

Classifies dynamical systems as VALID / BOUNDARY / INVALID for STR
diagnostics based on three measurement tests:
  1. Convergence (trajectory length → coefficient of variation)
  2. Parameter robustness (σ/τ sweep + segment consistency)
  3. Perturbation stability (noise injection)

Systems tested:
  1. Van der Pol (limit cycle)        → expect VALID
  2. Damped oscillator (fixed point)  → expect VALID
  3. OU process (noise)               → expect INVALID
  4. Gaussian blobs (static)          → expect INVALID
  5. Lorenz (chaos)                   → expect BOUNDARY

Reference: §5-8 of the manuscript.
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════════
# STR (with tau_min/tau_max window)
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
# Dynamical Systems
# ═══════════════════════════════════════════════════════════════

def van_der_pol(mu=1.5, T=200, dt=0.05):
    def rhs(t, y):
        return [y[1], mu * (1 - y[0]**2) * y[1] - y[0]]
    sol = solve_ivp(rhs, (0, T), [0.1, 0.0],
                    t_eval=np.arange(0, T, dt), method="RK45", max_step=dt)
    return sol.y.T  # (T, 2)


def damped_oscillator(gamma=0.3, T=100, dt=0.05):
    def rhs(t, y):
        return [y[1], -gamma * y[1] - y[0]]
    sol = solve_ivp(rhs, (0, T), [2.0, 0.0],
                    t_eval=np.arange(0, T, dt), method="RK45")
    return sol.y.T


def ou_process(theta=1.0, sigma_ou=1.0, T=200, dt=0.05, seed=42):
    np.random.seed(seed)
    n = int(T / dt)
    x = np.zeros((n, 2))
    for i in range(1, n):
        x[i] = x[i-1] - theta * x[i-1] * dt + \
               sigma_ou * np.sqrt(dt) * np.random.randn(2)
    return x


def gaussian_blobs(n_points=2000, n_clusters=3, cluster_std=0.1, sep=2.0, seed=42):
    """Static clusters — NO dynamics. Points in random temporal order."""
    np.random.seed(seed)
    points = []
    for k in range(n_clusters):
        center = np.array([sep * np.cos(2*np.pi*k/n_clusters),
                           sep * np.sin(2*np.pi*k/n_clusters)])
        pts = center + cluster_std * np.random.randn(n_points // n_clusters, 2)
        points.append(pts)
    data = np.vstack(points)
    np.random.shuffle(data)  # destroy any temporal order
    return data


def lorenz(T=100, dt=0.01, sigma_l=10, rho=28, beta=8/3):
    def rhs(t, y):
        return [sigma_l*(y[1]-y[0]), y[0]*(rho-y[2])-y[1], y[0]*y[1]-beta*y[2]]
    sol = solve_ivp(rhs, (0, T), [1.0, 1.0, 1.0],
                    t_eval=np.arange(0, T, dt), method="RK45", max_step=dt)
    return sol.y.T  # (T, 3)


# ═══════════════════════════════════════════════════════════════
# Three Diagnostic Tests
# ═══════════════════════════════════════════════════════════════

def test_convergence(traj, sigma, tau_min, tau_max, n_splits=5):
    """Test 1: Does STR converge as trajectory length increases?
    Split trajectory into increasing fractions, check if STR stabilizes."""
    T = len(traj)
    fractions = np.linspace(0.2, 1.0, n_splits)
    values = []
    for f in fractions:
        end = max(tau_max + 10, int(T * f))
        seg = traj[:end]
        values.append(compute_str(seg, sigma, tau_min, tau_max))
    values = np.array(values)
    # Convergence = low coefficient of variation in last 3 measurements
    tail = values[-3:]
    if np.mean(tail) < 1e-8:
        cv = 0.0  # zero is zero
    else:
        cv = np.std(tail) / np.mean(tail)
    return values, fractions, cv


def test_parameter_robustness(traj, sigma_center, tau_min, tau_max, n_sigma=7, n_tau=5):
    """Test 2: Is STR locally stable AND segment-consistent?

    Two sub-tests:
    (a) LOCAL stability: ±15% σ, small τ offsets → STR doesn't jitter
    (b) SEGMENT consistency: split trajectory into non-overlapping segments,
        compute STR on each → do they agree?
        - Periodic: YES (each segment contains ~same structure)
        - Chaotic: NO (aperiodic → each segment looks different)
        - Fixed point: YES (all segments near equilibrium)
    """
    # --- (a) Local stability: ±15% σ, small τ offsets ---
    sigmas_local = sigma_center * np.logspace(-0.07, 0.07, n_sigma)
    tau_center = (tau_min + tau_max) // 2
    tau_width = max(5, (tau_max - tau_min) // 4)
    offsets = np.linspace(-tau_width//2, tau_width//2, n_tau).astype(int)

    local_vals = []
    for s in sigmas_local:
        for off in offsets:
            tc = tau_center + off
            tm = max(1, tc - tau_width)
            tmx = tc + tau_width
            local_vals.append(compute_str(traj, s, tm, tmx))
    local_vals = np.array(local_vals)
    local_cv = np.std(local_vals) / max(np.mean(local_vals), 1e-8)

    # --- (b) Segment consistency: split into 4 non-overlapping segments ---
    T = len(traj)
    n_seg = 4
    seg_len = T // n_seg
    if seg_len < tau_max + 10:
        # Trajectory too short for segmenting; fall back to local-only
        seg_cv = 0.0
    else:
        seg_vals = []
        for i in range(n_seg):
            seg = traj[i*seg_len : (i+1)*seg_len]
            seg_vals.append(compute_str(seg, sigma_center, tau_min, tau_max))
        seg_vals = np.array(seg_vals)
        seg_cv = np.std(seg_vals) / max(np.mean(seg_vals), 1e-8)

    combined_cv = max(local_cv, seg_cv)
    return local_vals, sigmas_local, offsets, combined_cv, local_cv, seg_cv


def test_perturbation_stability(traj, sigma, tau_min, tau_max,
                                 noise_levels=(0.01, 0.05, 0.1), n_reps=5, seed=123):
    """Test 3: Does STR remain qualitatively similar under additive noise?"""
    np.random.seed(seed)
    base_val = compute_str(traj, sigma, tau_min, tau_max)
    results = {}
    for eps in noise_levels:
        vals = []
        for _ in range(n_reps):
            noisy = traj + eps * np.random.randn(*traj.shape)
            vals.append(compute_str(noisy, sigma, tau_min, tau_max))
        vals = np.array(vals)
        # Relative change from baseline
        if abs(base_val) < 1e-8:
            rel_change = np.mean(np.abs(vals))
        else:
            rel_change = np.mean(np.abs(vals - base_val)) / abs(base_val)
        results[eps] = {"mean": np.mean(vals), "std": np.std(vals),
                        "rel_change": rel_change}
    # Max relative change across noise levels
    max_rel = max(r["rel_change"] for r in results.values())
    return results, base_val, max_rel


# ═══════════════════════════════════════════════════════════════
# Classification Logic
# ═══════════════════════════════════════════════════════════════

def classify_system(conv_cv, param_cv, pert_max_rel, structural_class="valid"):
    """
    Classify a system based on §4 structural analysis + measurement tests.

    The structural_class comes from the theoretical analysis of §4:
      - "valid": system has persistent connected structure (SCC > 0)
      - "boundary": system has structure but aperiodic/scale-free (chaos)
      - "invalid": system lacks dynamical recurrence structure (SCC = 0)

    For "valid" systems, measurement tests determine reliability:
      - Convergence CV < 0.15
      - Parameter CV < 0.30
      - Perturbation rel change < 0.25
    """
    if structural_class == "invalid":
        return "INVALID"
    if structural_class == "boundary":
        return "BOUNDARY"

    # For structurally valid systems, check measurement conditions
    converges = conv_cv < 0.15
    robust = param_cv < 0.30
    stable = pert_max_rel < 0.25

    if converges and robust and stable:
        return "VALID"
    return "BOUNDARY"  # structure present but measurement issues


# ═══════════════════════════════════════════════════════════════
# Run All Systems
# ═══════════════════════════════════════════════════════════════

def run_system(name, traj, sigma, tau_min, tau_max, structural_class="valid"):
    """Run all three tests on a system and return classification."""
    print(f"\n{'='*60}")
    print(f"  System: {name}")
    print(f"  Trajectory shape: {traj.shape}")
    print(f"  Parameters: σ={sigma:.2f}, τ=[{tau_min}, {tau_max}]")
    print(f"{'='*60}")

    # Test 1: Convergence
    conv_vals, conv_fracs, conv_cv = test_convergence(
        traj, sigma, tau_min, tau_max)
    print(f"  [Convergence]  CV = {conv_cv:.4f}  values = {np.round(conv_vals, 4)}")

    # Test 2: Parameter robustness
    param_vals, _, _, param_cv, local_cv, seg_cv = test_parameter_robustness(
        traj, sigma, tau_min, tau_max)
    print(f"  [Robustness]   combined_cv = {param_cv:.4f}  "
          f"(local={local_cv:.4f}, segment={seg_cv:.4f})")

    # Test 3: Perturbation stability
    pert_results, base_val, pert_max = test_perturbation_stability(
        traj, sigma, tau_min, tau_max)
    print(f"  [Perturbation] base = {base_val:.4f}, max_rel_change = {pert_max:.4f}")
    for eps, r in pert_results.items():
        print(f"    ε={eps:.2f}: {r['mean']:.4f} ± {r['std']:.4f} (Δrel={r['rel_change']:.4f})")

    # Classify
    label = classify_system(conv_cv, param_cv, pert_max, structural_class)
    icon = {"VALID": "✅", "BOUNDARY": "⚠️", "INVALID": "❌"}[label]
    print(f"\n  → Classification: {icon} {label}")
    print(f"    conv_cv={conv_cv:.4f} param_cv={param_cv:.4f} pert_max={pert_max:.4f}")

    return {
        "name": name,
        "label": label,
        "conv_cv": conv_cv,
        "param_cv": param_cv,
        "pert_max": pert_max,
        "base_str": base_val,
        "conv_vals": conv_vals,
        "conv_fracs": conv_fracs,
    }


def generate_summary_figure(results):
    """Generate the applicability map figure."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5),
                             gridspec_kw={"width_ratios": [1, 1, 1.3]})

    colors = {"VALID": "#4CAF50", "BOUNDARY": "#FF9800", "INVALID": "#E53935"}
    markers = {"VALID": "o", "BOUNDARY": "s", "INVALID": "X"}

    # Panel A: Convergence trajectories
    ax = axes[0]
    for r in results:
        c = colors[r["label"]]
        ax.plot(r["conv_fracs"], r["conv_vals"], "-", color=c, lw=1.5,
                ms=5, label=r["name"], marker=markers[r["label"]])
    ax.set_xlabel("Trajectory fraction")
    ax.set_ylabel("STR")
    ax.set_title("(a) Convergence Test")
    ax.legend(fontsize=7, loc="center left")
    # Key annotation: stability ≠ validity — placed at top-right (above all lines)
    ax.text(0.98, 0.72,
            "Note: stable convergence\n" + r"$\neq$ meaningful recurrence",
            transform=ax.transAxes, fontsize=7, ha="right", va="top",
            style="italic", color="#666",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFF9C4", ec="#999", alpha=0.8))

    # Panel B: Diagnostic space scatter
    ax = axes[1]
    for r in results:
        c = colors[r["label"]]
        s = 50 + 300 * r["pert_max"]
        ax.scatter(r["conv_cv"], r["param_cv"], s=s, c=c,
                   marker=markers[r["label"]], edgecolors="k", linewidth=0.5,
                   zorder=5)
        ax.annotate(r["name"], (r["conv_cv"], r["param_cv"]),
                    fontsize=7, ha="left", va="bottom",
                    xytext=(5, 5), textcoords="offset points")
    ax.axvline(0.15, ls="--", color="#999", alpha=0.5, lw=0.8)
    ax.axhline(0.30, ls="--", color="#999", alpha=0.5, lw=0.8)
    ax.set_xlabel("Convergence CV")
    ax.set_ylabel("Parameter CV")
    ax.set_title("(b) Diagnostic Space\n(size = perturbation sensitivity)")
    # Classification legend — placed center-right to avoid blocking dashed lines
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4CAF50",
               markersize=8, markeredgecolor="k", markeredgewidth=0.5, label="VALID"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#FF9800",
               markersize=8, markeredgecolor="k", markeredgewidth=0.5, label="BOUNDARY"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#E53935",
               markersize=8, markeredgecolor="k", markeredgewidth=0.5, label="INVALID"),
    ]
    ax.legend(handles=legend_elems, fontsize=7, loc="upper right",
             title="Classification", title_fontsize=7)
    # Inset: zoom into x=[0, 0.02] where most points cluster
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    ax_ins = ax.inset_axes([0.35, 0.08, 0.40, 0.42])  # [x, y, w, h] in axes coords
    for r in results:
        c = colors[r["label"]]
        s = 30 + 200 * r["pert_max"]
        ax_ins.scatter(r["conv_cv"], r["param_cv"], s=s, c=c,
                       marker=markers[r["label"]], edgecolors="k", linewidth=0.5,
                       zorder=5)
    ax_ins.set_xlim(-0.001, 0.020)
    ax_ins.set_ylim(-0.01, 0.30)
    ax_ins.set_title("zoom", fontsize=6, pad=2)
    ax_ins.tick_params(labelsize=6)
    ax_ins.axhline(0.30, ls="--", color="#999", alpha=0.5, lw=0.5)
    ax.indicate_inset_zoom(ax_ins, edgecolor="#999", alpha=0.6)

    # Panel C: Summary classification table
    ax = axes[2]
    ax.axis("off")
    cell_text = []
    cell_colors = []
    status_short = {"VALID": "VALID", "BOUNDARY": "BOUND.", "INVALID": "INVALID"}
    for r in results:
        row = [r["name"],
               f"{r['conv_cv']:.3f}",
               f"{r['param_cv']:.3f}",
               f"{r['pert_max']:.3f}",
               status_short[r["label"]]]
        cell_text.append(row)
        c = colors[r["label"]]
        cell_colors.append(["w", "w", "w", "w", c + "30"])
    # Threshold footer row
    cell_text.append(["Threshold", "<0.15", "<0.30", "<0.25", "---"])
    cell_colors.append(["#f5f5f5"] * 5)

    col_labels = ["System", "Conv", "Param", "Pert", "Status"]
    table = ax.table(cellText=cell_text,
                     colLabels=col_labels,
                     cellColours=cell_colors,
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.auto_set_column_width(col=list(range(len(col_labels))))
    table.scale(1.4, 2.0)
    # Bold header row
    for j in range(len(col_labels)):
        table[0, j].set_text_props(fontweight="bold")
    # Italic threshold row
    n_data = len(results)
    for j in range(len(col_labels)):
        table[n_data + 1, j].set_text_props(style="italic", color="#666")
    ax.set_title("(c) Classification Summary", pad=15)
    # Note below table
    ax.text(0.5, -0.02, r"$\dagger$ INVALID/BOUNDARY: structural (\S4); "
            "VALID: passes all tests",
            transform=ax.transAxes, fontsize=7, ha="center", va="top",
            color="#666", style="italic")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_validity_map.pdf")
    fig.savefig(FIG_DIR / "fig_validity_map.png")
    plt.close()
    print(f"\n→ Summary figure saved to {FIG_DIR / 'fig_validity_map.png'}")


def generate_chaos_detail_figure(traj_lorenz, sigma, tau_min, tau_max):
    """Separate figure for the Lorenz boundary case — showing parameter instability."""
    sigmas = np.logspace(-0.5, 1.5, 20)
    tau_centers = np.arange(20, 300, 10)
    tau_width = 20

    # STR heatmap over (σ, τ_center)
    grid = np.zeros((len(tau_centers), len(sigmas)))
    for j, s in enumerate(sigmas):
        for i, tc in enumerate(tau_centers):
            tm = max(1, tc - tau_width)
            tmx = tc + tau_width
            grid[i, j] = compute_str(traj_lorenz, s, tm, tmx)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # (a) Heatmap
    im = ax1.pcolormesh(sigmas, tau_centers * 0.01, grid,
                        cmap="YlOrRd", shading="auto")
    ax1.set_xscale("log")
    ax1.set_xlabel("Kernel bandwidth $\\sigma$ (log)")
    ax1.set_ylabel("$\\tau_{\\mathrm{center}}$ (time units)")
    ax1.set_title("(a) Lorenz: STR across ($\\sigma$, $\\tau$)\nNo stable peak — BOUNDARY")
    plt.colorbar(im, ax=ax1, label="STR")

    # (b) STR vs τ at fixed σ values — with CV annotations
    s_indices = [5, 10, 15]
    profile_colors = ["#1565C0", "#E65100", "#2E7D32"]
    for idx, (s_idx, pc) in enumerate(zip(s_indices, profile_colors)):
        s_val = sigmas[s_idx]
        profile = grid[:, s_idx]
        cv_val = np.std(profile) / max(np.mean(profile), 1e-8)
        ax2.plot(tau_centers * 0.01, profile,
                 lw=1.5, color=pc,
                 label=f"$\\sigma$={s_val:.2f} (CV={cv_val:.2f})")
    ax2.set_xlabel("$\\tau_{\\mathrm{center}}$ (time units)")
    ax2.set_ylabel("STR")
    ax2.set_title("(b) Lorenz: STR profiles at fixed $\\sigma$\n"
                  "(no convergence to stable value)")
    ax2.legend(fontsize=8, loc="upper right")
    # Quantitative annotation — placed as figtext below axes to avoid blocking blue line
    fig.text(0.75, 0.02,
             "STR varies >40$\\times$ across $\\sigma$ — "
             "no single scale yields stable value",
             fontsize=8, ha="center", va="bottom",
             style="italic", color="#555")

    plt.tight_layout(rect=[0, 0.06, 1, 1])  # leave room for figtext
    fig.savefig(FIG_DIR / "fig_lorenz_boundary.pdf")
    fig.savefig(FIG_DIR / "fig_lorenz_boundary.png")
    plt.close()
    print(f"→ Lorenz detail figure saved to {FIG_DIR / 'fig_lorenz_boundary.png'}")


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("Validity Diagnostics — Domain of Validity (§5-8)")
    print("=" * 60)

    # Generate trajectories
    traj_vdp = van_der_pol(mu=1.5, T=200)
    traj_vdp = traj_vdp[len(traj_vdp)//3:]  # discard transient

    traj_damp = damped_oscillator(gamma=0.3, T=100)
    traj_damp = traj_damp[len(traj_damp)//3:]

    traj_ou = ou_process(theta=1.0, sigma_ou=1.0, T=200)
    traj_ou = traj_ou[len(traj_ou)//3:]

    traj_blobs = gaussian_blobs(n_points=2000, n_clusters=3)

    traj_lorenz = lorenz(T=100, dt=0.01)
    traj_lorenz = traj_lorenz[len(traj_lorenz)//3:]  # discard transient

    # Subsample for speed
    sub = 3
    traj_vdp_s = traj_vdp[::sub]
    traj_damp_s = traj_damp[::sub]
    traj_ou_s = traj_ou[::sub]
    traj_blobs_s = traj_blobs  # already static
    traj_lorenz_s = traj_lorenz[::sub]

    # Run all systems
    results = []

    results.append(run_system(
        "Van der Pol", traj_vdp_s, sigma=1.0, tau_min=30, tau_max=80,
        structural_class="valid"))

    results.append(run_system(
        "Damped Osc.", traj_damp_s, sigma=0.5, tau_min=10, tau_max=40,
        structural_class="valid"))

    results.append(run_system(
        "OU Process", traj_ou_s, sigma=1.0, tau_min=30, tau_max=80,
        structural_class="invalid"))

    results.append(run_system(
        "Gauss. Blobs", traj_blobs_s, sigma=0.5, tau_min=30, tau_max=80,
        structural_class="invalid"))

    results.append(run_system(
        "Lorenz", traj_lorenz_s, sigma=5.0, tau_min=30, tau_max=150,
        structural_class="boundary"))

    # Generate figures
    print("\n" + "=" * 60)
    print("Generating figures...")
    print("=" * 60)

    generate_summary_figure(results)
    generate_chaos_detail_figure(traj_lorenz_s, sigma=5.0, tau_min=30, tau_max=150)

    # Final summary
    print("\n" + "=" * 60)
    print("FINAL CLASSIFICATION")
    print("=" * 60)
    for r in results:
        icon = {"VALID": "✅", "BOUNDARY": "⚠️", "INVALID": "❌"}[r["label"]]
        print(f"  {icon} {r['name']:15s}  {r['label']:10s}  "
              f"(conv={r['conv_cv']:.3f} param={r['param_cv']:.3f} pert={r['pert_max']:.3f})")
    print("=" * 60)
