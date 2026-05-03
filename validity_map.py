"""
Validity Map — Diagnostic Summary Figure (§8, Figure 7)

Generates the 3-panel diagnostic summary figure with all 6 systems:
  1. Van der Pol (VALID)
  2. Damped Oscillator (VALID)
  3. OU Process (INVALID)
  4. Gaussian Blobs (INVALID)
  5. Lorenz (BOUNDARY)
  6. Rössler (BOUNDARY)

Output: figures/fig7_validity_map.{pdf,png}
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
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
# STR
# ═══════════════════════════════════════════════════════════════

def compute_str(traj, sigma, tau_min, tau_max, w_mode="exp", tau_char=None):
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
# RK4 (for Rössler — no scipy dependency needed)
# ═══════════════════════════════════════════════════════════════

def rk4_integrate(rhs, y0, t_span, dt):
    t0, t1 = t_span
    t = t0
    y = np.array(y0, dtype=np.float64)
    trajectory = [y.copy()]
    while t < t1 - dt / 2:
        k1 = np.array(rhs(t, y))
        k2 = np.array(rhs(t + dt/2, y + dt/2 * k1))
        k3 = np.array(rhs(t + dt/2, y + dt/2 * k2))
        k4 = np.array(rhs(t + dt, y + dt * k3))
        y = y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        t += dt
        trajectory.append(y.copy())
    return np.array(trajectory)


# ═══════════════════════════════════════════════════════════════
# Systems
# ═══════════════════════════════════════════════════════════════

def van_der_pol(mu=1.5, T=200, dt=0.05):
    def rhs(t, y):
        return [y[1], mu * (1 - y[0]**2) * y[1] - y[0]]
    sol = solve_ivp(rhs, (0, T), [0.1, 0.0],
                    t_eval=np.arange(0, T, dt), method="RK45", max_step=dt)
    return sol.y.T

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
    np.random.seed(seed)
    points = []
    for k in range(n_clusters):
        center = np.array([sep * np.cos(2*np.pi*k/n_clusters),
                           sep * np.sin(2*np.pi*k/n_clusters)])
        pts = center + cluster_std * np.random.randn(n_points // n_clusters, 2)
        points.append(pts)
    data = np.vstack(points)
    np.random.shuffle(data)
    return data

def lorenz(T=100, dt=0.01, sigma_l=10, rho=28, beta=8/3):
    def rhs(t, y):
        return [sigma_l*(y[1]-y[0]), y[0]*(rho-y[2])-y[1], y[0]*y[1]-beta*y[2]]
    sol = solve_ivp(rhs, (0, T), [1.0, 1.0, 1.0],
                    t_eval=np.arange(0, T, dt), method="RK45", max_step=dt)
    return sol.y.T

def rossler(a=0.2, b=0.2, c=5.7, T=300, dt=0.01):
    def rhs(t, y):
        x, yy, z = y
        return [-yy - z, x + a * yy, b + z * (x - c)]
    return rk4_integrate(rhs, [1.0, 1.0, 0.0], (0, T), dt)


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

    T = len(traj)
    n_seg = 4
    seg_len = T // n_seg
    if seg_len < tau_max + 10:
        seg_cv = 0.0
    else:
        seg_vals = []
        for i in range(n_seg):
            seg = traj[i*seg_len : (i+1)*seg_len]
            seg_vals.append(compute_str(seg, sigma_center, tau_min, tau_max))
        seg_vals = np.array(seg_vals)
        seg_cv = np.std(seg_vals) / max(np.mean(seg_vals), 1e-8)

    combined_cv = max(local_cv, seg_cv)
    return combined_cv


def test_perturbation_stability(traj, sigma, tau_min, tau_max,
                                 noise_levels=(0.01, 0.05, 0.1),
                                 n_reps=5, seed=123):
    np.random.seed(seed)
    base_val = compute_str(traj, sigma, tau_min, tau_max)
    max_rel = 0.0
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
        max_rel = max(max_rel, rel_change)
    return base_val, max_rel


def run_system(name, traj, sigma, tau_min, tau_max, structural_class="valid"):
    print(f"  Running: {name} ({traj.shape})...")

    conv_vals, conv_fracs, conv_cv = test_convergence(traj, sigma, tau_min, tau_max)
    param_cv = test_parameter_robustness(traj, sigma, tau_min, tau_max)
    base_val, pert_max = test_perturbation_stability(traj, sigma, tau_min, tau_max)

    if structural_class == "invalid":
        label = "INVALID"
    elif structural_class == "boundary":
        label = "BOUNDARY"
    else:
        converges = conv_cv < 0.15
        robust = param_cv < 0.30
        stable = pert_max < 0.25
        label = "VALID" if (converges and robust and stable) else "BOUNDARY"

    icon = {"VALID": "✅", "BOUNDARY": "⚠️", "INVALID": "❌"}[label]
    print(f"    {icon} {label}  conv_cv={conv_cv:.4f}  param_cv={param_cv:.4f}  "
          f"pert_max={pert_max:.4f}  base_STR={base_val:.4f}")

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


# ═══════════════════════════════════════════════════════════════
# Summary Figure (3-panel)
# ═══════════════════════════════════════════════════════════════

def generate_summary_figure(results):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5),
                             gridspec_kw={"width_ratios": [1, 1, 1.3]})

    colors = {"VALID": "#4CAF50", "BOUNDARY": "#FF9800", "INVALID": "#E53935"}
    markers = {"VALID": "o", "BOUNDARY": "s", "INVALID": "X"}

    # ── Panel A: Convergence ──
    ax = axes[0]
    for r in results:
        c = colors[r["label"]]
        ax.plot(r["conv_fracs"], r["conv_vals"], "-", color=c, lw=1.5,
                ms=5, label=r["name"], marker=markers[r["label"]])
    ax.set_xlabel("Trajectory fraction")
    ax.set_ylabel("STR")
    ax.set_title("(a) Convergence Test")
    ax.legend(fontsize=7, loc="center left")
    ax.text(0.98, 0.72,
            "Note: stable convergence\n" + r"$\neq$ meaningful recurrence",
            transform=ax.transAxes, fontsize=7, ha="right", va="top",
            style="italic", color="#666",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFF9C4", ec="#999", alpha=0.8))

    # ── Panel B: Diagnostic Space ──
    ax = axes[1]
    for r in results:
        c = colors[r["label"]]
        s = 50 + 300 * r["pert_max"]
        ax.scatter(r["conv_cv"], r["param_cv"], s=s, c=c,
                   marker=markers[r["label"]], edgecolors="k", linewidth=0.5,
                   zorder=5)
        # Smarter label placement to avoid overlaps
        offx, offy = 5, 5
        ha = "left"
        if r["name"] == "Rössler":
            offx, offy = 5, -10
            ha = "left"
        elif r["name"] == "Lorenz":
            offx, offy = 5, 5
        elif r["name"] == "Damped Osc.":
            offx, offy = 5, -8
        ax.annotate(r["name"], (r["conv_cv"], r["param_cv"]),
                    fontsize=7, ha=ha, va="bottom",
                    xytext=(offx, offy), textcoords="offset points")

    ax.axvline(0.15, ls="--", color="#999", alpha=0.5, lw=0.8)
    ax.axhline(0.30, ls="--", color="#999", alpha=0.5, lw=0.8)
    ax.set_xlabel("Convergence CV")
    ax.set_ylabel("Parameter CV")
    ax.set_title("(b) Diagnostic Space\n(size = perturbation sensitivity)")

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

    # Inset zoom
    ax_ins = ax.inset_axes([0.35, 0.08, 0.40, 0.42])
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

    # ── Panel C: Summary Table ──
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

    cell_text.append(["Threshold", "<0.15", "<0.30", "<0.25", "---"])
    cell_colors.append(["#f5f5f5"] * 5)

    col_labels = ["System", "Conv", "Param", "Pert", "Status"]
    table = ax.table(cellText=cell_text,
                     colLabels=col_labels,
                     cellColours=cell_colors,
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(col=list(range(len(col_labels))))
    table.scale(1.4, 1.8)
    for j in range(len(col_labels)):
        table[0, j].set_text_props(fontweight="bold")
    n_data = len(results)
    for j in range(len(col_labels)):
        table[n_data + 1, j].set_text_props(style="italic", color="#666")
    ax.set_title("(c) Classification Summary", pad=15)
    ax.text(0.5, -0.02, r"$\dagger$ INVALID/BOUNDARY: structural (§4); "
            "VALID: passes all tests",
            transform=ax.transAxes, fontsize=7, ha="center", va="top",
            color="#666", style="italic")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig7_validity_map.pdf")
    fig.savefig(FIG_DIR / "fig7_validity_map.png")
    plt.close()
    print(f"\n→ Saved to {FIG_DIR / 'fig7_validity_map.png'}")


# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("Validity Map (§8, Figure 7) — 6 systems")
    print("=" * 60)

    # ── Generate trajectories ──
    print("\n1. Generating trajectories...")
    traj_vdp = van_der_pol(mu=1.5, T=200)
    traj_vdp = traj_vdp[len(traj_vdp)//3:]

    traj_damp = damped_oscillator(gamma=0.3, T=100)
    traj_damp = traj_damp[len(traj_damp)//3:]

    traj_ou = ou_process(theta=1.0, sigma_ou=1.0, T=200)
    traj_ou = traj_ou[len(traj_ou)//3:]

    traj_blobs = gaussian_blobs(n_points=2000, n_clusters=3)

    traj_lorenz = lorenz(T=100, dt=0.01)
    traj_lorenz = traj_lorenz[len(traj_lorenz)//3:]

    traj_rossler = rossler(a=0.2, b=0.2, c=5.7, T=300, dt=0.01)
    traj_rossler = traj_rossler[len(traj_rossler)//3:]

    # Subsample
    sub = 3
    traj_vdp_s = traj_vdp[::sub]
    traj_damp_s = traj_damp[::sub]
    traj_ou_s = traj_ou[::sub]
    traj_blobs_s = traj_blobs  # static
    traj_lorenz_s = traj_lorenz[::sub]
    traj_rossler_s = traj_rossler[::sub]

    # ── Run diagnostic tests ──
    print("\n2. Running diagnostic tests...")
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

    results.append(run_system(
        "Rössler", traj_rossler_s, sigma=5.0, tau_min=30, tau_max=150,
        structural_class="boundary"))

    # ── Generate figure ──
    print("\n3. Generating figure...")
    generate_summary_figure(results)

    print("\n" + "=" * 60)
    print("FINAL CLASSIFICATION (6 systems)")
    print("=" * 60)
    for r in results:
        icon = {"VALID": "✅", "BOUNDARY": "⚠️", "INVALID": "❌"}[r["label"]]
        print(f"  {icon} {r['name']:15s}  {r['label']:10s}  "
              f"(conv={r['conv_cv']:.3f} param={r['param_cv']:.3f} pert={r['pert_max']:.3f})")
    print("=" * 60)
