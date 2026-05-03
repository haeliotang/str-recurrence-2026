"""
Dynamical Systems Experiments — STR Scale Selectivity and Validation (§4)

Validates the Soft Topological Return (STR) on four canonical dynamical
systems: Van der Pol limit cycle, Ornstein-Uhlenbeck process, damped
oscillator, and Langevin double-well potential.

Experiments:
  1. Phase portraits (4 systems)
  2. Scale-selective period detection — STR peaks when τ-window matches period
  3. Structured recurrence vs noise — VdP limit cycle vs OU process
  4. Rolling-window STR tracks slow parameter drift (regime switching)
  5. Ablation — temporal weighting (w) removal loses scale selectivity
  6. σ-τ_min sensitivity landscape

Reference: §4 of the manuscript.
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
# STR
# ═══════════════════════════════════════════════════════════════

def compute_str(traj, sigma, tau_min, tau_max, w_mode="exp", tau_char=None):
    T = len(traj)
    if tau_char is None:
        tau_char = (tau_min + tau_max) / 2

    s_val = 0.0
    w_sum = 0.0

    if w_mode == "none":
        rng = range(1, T)
    else:
        rng = range(max(1, tau_min), min(tau_max + 1, T))

    for dt in rng:
        diffs = traj[dt:] - traj[:-dt]
        dists_sq = np.sum(diffs**2, axis=1)
        K_vals = np.exp(-dists_sq / (2 * sigma**2))

        if w_mode == "exp":
            w = np.exp(-(dt - tau_min)**2 / (2 * tau_char**2))
        elif w_mode == "window":
            w = 1.0
        else:
            w = 1.0

        s_val += w * np.sum(K_vals)
        w_sum += w * len(K_vals)

    return s_val / max(w_sum, 1e-12)


# ═══════════════════════════════════════════════════════════════
# Systems
# ═══════════════════════════════════════════════════════════════

def van_der_pol(mu=1.5, T=120, dt=0.05, x0=0.1, v0=0.0):
    def rhs(t, y):
        return [y[1], mu * (1 - y[0]**2) * y[1] - y[0]]
    sol = solve_ivp(rhs, (0, T), [x0, v0],
                    t_eval=np.arange(0, T, dt), method="RK45", max_step=dt)
    return sol.t, np.column_stack([sol.y[0], sol.y[1]])


def ou_process(theta=1.0, sigma_ou=1.0, T=120, dt=0.05, seed=42):
    """Ornstein-Uhlenbeck process — stationary noise, NO periodic structure."""
    np.random.seed(seed)
    n = int(T / dt)
    x = np.zeros((n, 2))
    for i in range(1, n):
        x[i] = x[i-1] - theta * x[i-1] * dt + \
               sigma_ou * np.sqrt(dt) * np.random.randn(2)
    return np.arange(n) * dt, x


def damped_oscillator(gamma=0.3, T=80, dt=0.05):
    def rhs(t, y):
        return [y[1], -gamma * y[1] - y[0]]
    sol = solve_ivp(rhs, (0, T), [2.0, 0.0],
                    t_eval=np.arange(0, T, dt), method="RK45")
    return sol.t, np.column_stack([sol.y[0], sol.y[1]])


def vdp_regime_switch(T=600, dt=0.05):
    """VdP with μ switching: μ=0.5 for t<200, μ=2.5 for 200<=t<400, μ=0.5 for t>=400.
    Creates two clear regime transitions."""
    def mu_schedule(t):
        if t < 200:
            return 0.5
        elif t < 400:
            return 2.5
        else:
            return 0.5

    def rhs(t, y):
        mu_t = mu_schedule(t)
        return [y[1], mu_t * (1 - y[0]**2) * y[1] - y[0]]
    t_eval = np.arange(0, T, dt)
    sol = solve_ivp(rhs, (0, T), [2.0, 0.0],  # start on limit cycle
                    t_eval=t_eval, method="RK45", max_step=dt)
    mu_arr = np.array([mu_schedule(ti) for ti in sol.t])
    return sol.t, np.column_stack([sol.y[0], sol.y[1]]), mu_arr


def langevin_dw(D=0.3, T=50, dt=0.01, seed=42):
    np.random.seed(seed)
    n = int(T / dt)
    x = np.zeros((n, 2)); x[0] = [0.01, 0.01]
    for i in range(1, n):
        grad = -x[i-1] + x[i-1]**3
        x[i] = x[i-1] - grad*dt + np.sqrt(2*D*dt)*np.random.randn(2)
    return np.arange(n)*dt, x


# ═══════════════════════════════════════════════════════════════
# Fig 1: Phase Portraits
# ═══════════════════════════════════════════════════════════════

def fig1():
    print("[Fig 1] Phase portraits...")
    fig, axes = plt.subplots(2, 2, figsize=(8, 7))

    # (a) Damped oscillator
    _, t1 = damped_oscillator()
    ax = axes[0, 0]
    ax.plot(t1[:, 0], t1[:, 1], color="#2196F3", lw=0.6, alpha=0.8)
    ax.plot(t1[0, 0], t1[0, 1], "o", color="#1565C0", ms=5, zorder=5)
    ax.set_title("(a) Damped Oscillator")
    ax.set_xlabel("$x$"); ax.set_ylabel("$\\dot{x}$")

    # (b) VdP limit cycle
    _, t2 = van_der_pol(mu=1.5, T=150)
    ax = axes[0, 1]
    ax.plot(t2[:, 0], t2[:, 1], color="#4CAF50", lw=0.6, alpha=0.8)
    ax.set_title("(b) Van der Pol ($\\mu$=1.5)")
    ax.set_xlabel("$x$"); ax.set_ylabel("$\\dot{x}$")

    # (c) OU process — lower alpha for cloud-like appearance
    _, t3 = ou_process()
    ax = axes[1, 0]
    ax.plot(t3[:, 0], t3[:, 1], color="#FF9800", lw=0.4, alpha=0.35)
    ax.set_title("(c) Ornstein-Uhlenbeck (noise)")
    ax.set_xlabel("$x(t)$"); ax.set_ylabel("$x(t-\\tau)$")

    # (d) Langevin
    _, t4 = langevin_dw()
    ax = axes[1, 1]
    ax.plot(t4[::5, 0], t4[::5, 1], color="#9C27B0", lw=0.4, alpha=0.45)
    ax.set_title("(d) Langevin / Double-Well")
    ax.set_xlabel("$x(t)$"); ax.set_ylabel("$x(t-\\tau)$")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_phase_portraits.pdf")
    fig.savefig(FIG_DIR / "fig1_phase_portraits.png")
    plt.close()
    print("  ✓")


# ═══════════════════════════════════════════════════════════════
# Fig 2: Scale Selectivity — STR peaks when τ-window matches period
# ═══════════════════════════════════════════════════════════════

def fig2():
    """THE KILLER FIGURE. Sweep τ_center across VdP with different μ.
    Each μ has a different natural period. STR should peak when
    τ_center ≈ T_period.
    
    This directly demonstrates SCALE SELECTIVITY (the core claim)."""
    print("[Fig 2] Scale selectivity: τ-window ↔ period matching...")

    # Simulate VdP with different μ → different periods
    mus = [0.5, 1.0, 2.0]
    colors = ["#2196F3", "#4CAF50", "#E53935"]
    labels = []

    sub = 2
    sigma = 1.0  # fixed σ in raw space (limit cycles have similar amplitude)

    # τ_center sweep range (in subsampled steps)
    tau_centers = np.arange(10, 200, 5)
    tau_width = 15  # half-width of Gaussian in τ-space

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for mu, color in zip(mus, colors):
        _, traj = van_der_pol(mu=mu, T=300)
        # Discard transient
        traj = traj[len(traj)//3:]
        traj_s = traj[::sub]

        # Estimate period from zero crossings
        x = traj_s[:, 0]
        crossings = np.where(np.diff(np.sign(x)) > 0)[0]
        if len(crossings) >= 2:
            period = np.mean(np.diff(crossings))
        else:
            period = -1
        period_time = period * sub * 0.05 if period > 0 else -1
        print(f"  μ={mu}: estimated period = {period:.1f} steps = {period_time:.1f} time units")
        labels.append(f"$\\mu$={mu} (T$\\approx${period_time:.1f})")

        str_vals = []
        for tc in tau_centers:
            tm = max(1, int(tc - tau_width))
            tmx = int(tc + tau_width)
            val = compute_str(traj_s, sigma, tm, tmx, "exp", tau_width)
            str_vals.append(val)

        ax.plot(tau_centers * sub * 0.05, str_vals, "-",
                color=color, lw=2, label=labels[-1])

        # Mark the estimated period
        if period > 0:
            ax.axvline(x=period * sub * 0.05, ls=":", color=color,
                       alpha=0.5, lw=1)

    ax.set_xlabel("$\\tau_{\\mathrm{center}}$ (time units)")
    ax.set_ylabel("STR")
    ax.set_title("Scale Selectivity: STR Peaks at Natural Period\n"
                 "(dashed = estimated period from zero crossings)")
    ax.legend()

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_scale_selectivity.pdf")
    fig.savefig(FIG_DIR / "fig2_scale_selectivity.png")
    plt.close()
    print("  ✓")


# ═══════════════════════════════════════════════════════════════
# Fig 3: Structured Recurrence vs Noise
# ═══════════════════════════════════════════════════════════════

def fig3():
    """VdP (structured periodic recurrence) vs OU (stationary noise).
    Both have similar spatial spread. STR should be MUCH higher for VdP
    when τ-window matches the period. For OU — flat/low everywhere."""
    print("[Fig 3] Structured recurrence vs noise...")

    _, traj_vdp = van_der_pol(mu=1.5, T=300)
    _, traj_ou = ou_process(theta=0.5, sigma_ou=1.5, T=300)

    traj_vdp = traj_vdp[len(traj_vdp)//3:]
    traj_ou = traj_ou[len(traj_ou)//3:]

    sub = 2
    tv = traj_vdp[::sub]
    to = traj_ou[::sub]

    sigma = 1.0
    tau_centers = np.arange(10, 200, 5)
    tau_width = 15

    str_vdp = []
    str_ou = []

    for tc in tau_centers:
        tm = max(1, int(tc - tau_width))
        tmx = int(tc + tau_width)
        str_vdp.append(compute_str(tv, sigma, tm, tmx, "exp", tau_width))
        str_ou.append(compute_str(to, sigma, tm, tmx, "exp", tau_width))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(tau_centers * sub * 0.05, str_vdp, "-", color="#4CAF50", lw=2,
            label="Van der Pol (periodic)")
    ax.plot(tau_centers * sub * 0.05, str_ou, "--", color="#FF9800", lw=2,
            label="OU process (noise)")

    # Compute max separation
    sep = np.array(str_vdp) - np.array(str_ou)
    peak_idx = np.argmax(sep)
    peak_x = tau_centers[peak_idx] * sub * 0.05
    peak_y = str_vdp[peak_idx]
    ax.annotate(f"$\\Delta$STR$_{{\\max}}$ = {sep[peak_idx]:.3f}",
                xy=(peak_x, peak_y),
                xytext=(11.0, 0.42),
                arrowprops=dict(arrowstyle="->", color="#E53935", lw=1.2),
                fontsize=10, fontweight="bold", color="#E53935",
                ha="center")

    ax.set_xlabel("$\\tau_{\\mathrm{center}}$ (time units)")
    ax.set_ylabel("STR")
    ax.set_title("Structured Recurrence vs Noise")
    ax.legend(loc="upper left")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_signal_vs_noise.pdf")
    fig.savefig(FIG_DIR / "fig3_signal_vs_noise.png")
    plt.close()
    print("  ✓")


# ═══════════════════════════════════════════════════════════════
# Fig 4: Rolling STR tracks regime switching
# ═══════════════════════════════════════════════════════════════

def fig4():
    """VdP with μ switching: 0.5 → 2.5 → 0.5.
    Rolling STR should show clear level shifts at transitions.
    μ=0.5: near-sinusoidal, period ≈ 2π → high STR at matched τ.
    μ=2.5: relaxation oscillation, different waveform → STR changes."""
    print("[Fig 4] Rolling STR — regime switching...")

    t, traj, mu_arr = vdp_regime_switch(T=600)

    sub = 2
    ts = traj[::sub]
    tt = t[::sub]
    mu_s = mu_arr[::sub]

    sigma = 1.0
    tau_min = 50
    tau_max = 90
    tau_char = 15
    window = 200

    n_win = len(ts) - window + 1
    sr = np.zeros(n_win)
    for start in range(n_win):
        seg = ts[start:start + window]
        sr[start] = compute_str(seg, sigma, tau_min, tau_max, "exp", tau_char)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 7), sharex=True,
                                         gridspec_kw={"height_ratios": [0.8, 1, 0.6]})

    ax1.plot(tt, ts[:, 0], color="#4CAF50", lw=0.5, alpha=0.7)
    ax1.set_ylabel("$x(t)$")
    ax1.set_title("Regime Switching — Rolling-Window STR Tracks Transitions"
                  f" (window = {window} steps)")

    # Add regime shading
    for ax in [ax1, ax2, ax3]:
        ax.axvspan(200, 400, alpha=0.06, color="#E53935")

    ax2.plot(tt[:n_win], sr, color="#E53935", lw=1.5)
    ax2.fill_between(tt[:n_win], sr, alpha=0.1, color="#E53935")
    ax2.set_ylabel("STR (rolling)")

    ax3.plot(tt, mu_s, color="#607D8B", lw=1.5)
    ax3.set_ylabel("$\\mu(t)$")
    ax3.set_xlabel("Time $t$")
    ax3.set_yticks([0.5, 2.5])

    # Annotate
    ax2.text(100, max(sr)*0.9, "$\\mu$=0.5", ha="center", fontsize=9, color="#607D8B")
    ax2.text(300, max(sr)*0.9, "$\\mu$=2.5", ha="center", fontsize=9, color="#E53935")
    ax2.text(500, max(sr)*0.9, "$\\mu$=0.5", ha="center", fontsize=9, color="#607D8B")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_regime_switch.pdf")
    fig.savefig(FIG_DIR / "fig4_regime_switch.png")
    plt.close()
    print("  ✓")


# ═══════════════════════════════════════════════════════════════
# Fig 5: Ablation — w removal kills scale selectivity
# ═══════════════════════════════════════════════════════════════

def fig5():
    """KEY ABLATION: Show that without w, you cannot distinguish
    VdP from OU across different scale selections.
    With w: VdP has a PEAK at its period, OU is flat.
    Without w: both are flat-ish → no scale info."""
    print("[Fig 5] Ablation: w removal...")

    _, traj_vdp = van_der_pol(mu=1.5, T=300)
    _, traj_ou = ou_process(theta=0.5, sigma_ou=1.5, T=300)

    traj_vdp = traj_vdp[len(traj_vdp)//3:]
    traj_ou = traj_ou[len(traj_ou)//3:]

    sub = 2
    tv = traj_vdp[::sub]
    to = traj_ou[::sub]
    sigma = 1.0
    tau_width = 15

    tau_centers = np.arange(10, 200, 5)

    # With w (Gaussian-windowed)
    str_vdp_w = []
    str_ou_w = []
    for tc in tau_centers:
        tm = max(1, int(tc - tau_width))
        tmx = int(tc + tau_width)
        str_vdp_w.append(compute_str(tv, sigma, tm, tmx, "exp", tau_width))
        str_ou_w.append(compute_str(to, sigma, tm, tmx, "exp", tau_width))

    # Without w (all pairs, single number per trajectory)
    str_vdp_nw = compute_str(tv, sigma, 1, len(tv), "none")
    str_ou_nw = compute_str(to, sigma, 1, len(to), "none")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # (a) With w
    ax1.plot(tau_centers * sub * 0.05, str_vdp_w, "-", color="#4CAF50", lw=2,
             label="Van der Pol")
    ax1.plot(tau_centers * sub * 0.05, str_ou_w, "--", color="#FF9800", lw=2,
             label="OU noise")
    ax1.set_xlabel("$\\tau_{\\mathrm{center}}$")
    ax1.set_ylabel("STR")
    ax1.set_title("(a) With temporal weighting $w(\\Delta t)$\n(scale-selective)")
    ax1.legend()

    # (b) Without w: just two horizontal lines
    ax2.axhline(y=str_vdp_nw, color="#4CAF50", lw=2, label=f"VdP = {str_vdp_nw:.4f}")
    ax2.axhline(y=str_ou_nw, color="#FF9800", ls="--", lw=2,
                label=f"OU = {str_ou_nw:.4f}")
    ax2.set_xlabel("")
    ax2.set_ylabel("STR")
    ax2.set_title("(b) Without $w$ (all pairs)\n(no scale selectivity)")
    ax2.legend()
    ax2.set_ylim(0, max(str_vdp_nw, str_ou_nw) * 1.5)

    sep_w = max(np.array(str_vdp_w) - np.array(str_ou_w))
    sep_nw = abs(str_vdp_nw - str_ou_nw)
    print(f"  Max ΔSTR with w: {sep_w:.4f}")
    print(f"  ΔSTR without w: {sep_nw:.4f}")
    print(f"  Gain from w: {sep_w/max(sep_nw, 1e-8):.1f}×")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_ablation_w.pdf")
    fig.savefig(FIG_DIR / "fig5_ablation_w.png")
    plt.close()
    print("  ✓")


# ═══════════════════════════════════════════════════════════════
# Fig 6: σ-τ sensitivity landscape
# ═══════════════════════════════════════════════════════════════

def fig6():
    """ΔSTR between VdP and OU across (σ, τ_center) grid.
    Should show a clear green ridge at σ matching spatial scale
    and τ matching period."""
    print("[Fig 6] Sensitivity landscape...")

    _, traj_vdp = van_der_pol(mu=1.5, T=300)
    _, traj_ou = ou_process(theta=0.5, sigma_ou=1.5, T=300)

    traj_vdp = traj_vdp[len(traj_vdp)//3:]
    traj_ou = traj_ou[len(traj_ou)//3:]

    sub = 3
    tv = traj_vdp[::sub]
    to = traj_ou[::sub]

    sigmas = np.logspace(-0.5, 1.2, 14)  # 0.3 to ~16
    tau_centers = np.arange(10, 120, 5)
    tau_width = 12

    separation = np.zeros((len(tau_centers), len(sigmas)))
    total = len(sigmas) * len(tau_centers)
    done = 0

    for j, sigma in enumerate(sigmas):
        for i, tc in enumerate(tau_centers):
            tm = max(1, int(tc - tau_width))
            tmx = int(tc + tau_width)
            v_v = compute_str(tv, sigma, tm, tmx, "exp", tau_width)
            v_o = compute_str(to, sigma, tm, tmx, "exp", tau_width)
            separation[i, j] = v_v - v_o
            done += 1
            if done % 30 == 0:
                print(f"  {done}/{total}")

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.pcolormesh(sigmas, tau_centers * sub * 0.05,
                        separation, cmap="RdYlGn", shading="auto")
    ax.set_xscale("log")
    ax.set_xlabel("Kernel bandwidth $\\sigma$ (log scale)")
    ax.set_ylabel("$\\tau_{\\mathrm{center}}$ (time units)")
    ax.set_title("STR Separation: Van der Pol $-$ OU Process\n"
                 "(positive = VdP has more recurrence)")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("$\\Delta$STR")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_sensitivity.pdf")
    fig.savefig(FIG_DIR / "fig6_sensitivity.png")
    plt.close()
    print("  ✓")


# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("Dynamical Systems Experiments (§4)")
    print("=" * 60)
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    print("=" * 60)
    print("All figures →", FIG_DIR)
    print("=" * 60)
