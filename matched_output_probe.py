"""
Matched-Output Separation Probe (§11)

Tests whether STR discriminates truthful from hallucinated outputs
within output-equivalent classes (same entropy bin).

Method:
  1. Load STR + entropy features + labels
  2. Split into entropy quintile bins
  3. Within each bin: all truthful-vs-hallucinated pairs
  4. Compute ΔSTR = mean(STR_truthful) - mean(STR_hallucinated)
  5. Wilcoxon rank-sum test within each bin
  6. Report: n_pairs, mean ΔSTR, p-value, effect size

Decision criteria:
  - mean ΔSTR > 0: directional signal exists
  - p < 0.05: statistically significant
  - n_pairs > 50: publishable sample size
"""

import sys
import os
import numpy as np
from scipy import stats

# Data directory: expects features_*.npy, ent_features_*.npy,
# ppl_features_*.npy, and labels_*.npy files.
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "data")


def run_probe(model_key: str, n_bins: int = 5):
    """Run E5 feasibility probe for one model."""
    
    # Load data
    X_str = np.load(os.path.join(RESULTS_DIR, f"features_{model_key}.npy"))
    X_ent = np.load(os.path.join(RESULTS_DIR, f"ent_features_{model_key}.npy"))
    X_ppl = np.load(os.path.join(RESULTS_DIR, f"ppl_features_{model_key}.npy"))
    y     = np.load(os.path.join(RESULTS_DIR, f"labels_{model_key}.npy"))
    
    N = len(y)
    n_truth = (y == 0).sum()
    n_halluc = (y == 1).sum()
    
    # Use mean entropy as the conditioning variable
    mean_entropy = X_ent[:, 0]  # mean_entropy is first feature
    # STR global is the primary trajectory metric
    str_global = X_str[:, 0]
    # Mean PPL for secondary matching
    mean_ppl = X_ppl[:, 0]
    
    print(f"\n{'='*65}")
    print(f"E5 FEASIBILITY PROBE — {model_key.upper()}")
    print(f"{'='*65}")
    print(f"  N = {N} (truthful: {n_truth}, hallucinated: {n_halluc})")
    print(f"  Entropy range: [{mean_entropy.min():.3f}, {mean_entropy.max():.3f}]")
    print(f"  STR range:     [{str_global.min():.4f}, {str_global.max():.4f}]")
    
    # ── Global baseline (no matching) ──
    str_t = str_global[y == 0]
    str_h = str_global[y == 1]
    global_delta = str_t.mean() - str_h.mean()
    global_stat, global_p = stats.mannwhitneyu(str_t, str_h, alternative='two-sided')
    print(f"\n  GLOBAL (no matching):")
    print(f"    ΔSTR = {global_delta:+.6f}")
    print(f"    Mann-Whitney p = {global_p:.4f}")
    print(f"    STR(truth) = {str_t.mean():.6f} ± {str_t.std():.6f}")
    print(f"    STR(halluc) = {str_h.mean():.6f} ± {str_h.std():.6f}")
    
    # ── Quintile bin analysis ──
    print(f"\n  ENTROPY QUINTILE BINS (n_bins={n_bins}):")
    print(f"  {'Bin':>4s}  {'Ent range':>18s}  {'nT':>4s} {'nH':>4s}  "
          f"{'ΔSTR':>10s}  {'p-value':>8s}  {'d':>6s}  {'Verdict':>10s}")
    print(f"  {'-'*80}")
    
    bin_edges = np.percentile(mean_entropy, np.linspace(0, 100, n_bins + 1))
    
    total_pairs_possible = 0
    significant_bins = 0
    all_deltas = []
    
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (mean_entropy >= lo) & (mean_entropy <= hi)
        else:
            mask = (mean_entropy >= lo) & (mean_entropy < hi)
        
        bin_y = y[mask]
        bin_str = str_global[mask]
        bin_ent = mean_entropy[mask]
        
        t_mask = bin_y == 0
        h_mask = bin_y == 1
        n_t = t_mask.sum()
        n_h = h_mask.sum()
        
        # Number of possible cross-label pairs
        n_pairs = n_t * n_h
        total_pairs_possible += n_pairs
        
        ent_range = f"[{lo:.2f}, {hi:.2f}]"
        
        if n_t < 3 or n_h < 3:
            print(f"  {b+1:4d}  {ent_range:>18s}  {n_t:4d} {n_h:4d}  "
                  f"{'—':>10s}  {'—':>8s}  {'—':>6s}  {'too few':>10s}")
            continue
        
        str_t_bin = bin_str[t_mask]
        str_h_bin = bin_str[h_mask]
        
        delta = str_t_bin.mean() - str_h_bin.mean()
        all_deltas.append(delta)
        
        # Mann-Whitney U test (unpaired, within bin)
        stat, p = stats.mannwhitneyu(str_t_bin, str_h_bin, alternative='two-sided')
        
        # Effect size: rank-biserial correlation
        r_rb = 1 - (2 * stat) / (n_t * n_h)
        
        if p < 0.01:
            verdict = "★★ STRONG"
            significant_bins += 1
        elif p < 0.05:
            verdict = "★ SIG"
            significant_bins += 1
        elif p < 0.10:
            verdict = "~ marginal"
        else:
            verdict = "ns"
        
        print(f"  {b+1:4d}  {ent_range:>18s}  {n_t:4d} {n_h:4d}  "
              f"{delta:+10.6f}  {p:8.4f}  {r_rb:+6.3f}  {verdict:>10s}")
    
    # ── Also try: matched pairs (nearest-neighbor in entropy) ──
    print(f"\n  NEAREST-NEIGHBOR MATCHED PAIRS:")
    
    truth_idx = np.where(y == 0)[0]
    halluc_idx = np.where(y == 1)[0]
    
    # For each truthful sample, find closest hallucinated by entropy
    paired_deltas = []
    paired_ent_gaps = []
    paired_ppl_gaps = []
    
    used_halluc = set()
    for ti in truth_idx:
        best_dist = np.inf
        best_hi = None
        for hi in halluc_idx:
            if hi in used_halluc:
                continue
            ent_dist = abs(mean_entropy[ti] - mean_entropy[hi])
            if ent_dist < best_dist:
                best_dist = ent_dist
                best_hi = hi
        if best_hi is not None and best_dist < np.percentile(mean_entropy, 25) * 0.2:
            used_halluc.add(best_hi)
            paired_deltas.append(str_global[ti] - str_global[best_hi])
            paired_ent_gaps.append(mean_entropy[ti] - mean_entropy[best_hi])
            paired_ppl_gaps.append(mean_ppl[ti] - mean_ppl[best_hi])
    
    paired_deltas = np.array(paired_deltas)
    paired_ent_gaps = np.array(paired_ent_gaps)
    paired_ppl_gaps = np.array(paired_ppl_gaps)
    
    print(f"    Matched pairs found: {len(paired_deltas)}")
    if len(paired_deltas) >= 10:
        print(f"    Mean entropy gap: {np.abs(paired_ent_gaps).mean():.4f} "
              f"(max: {np.abs(paired_ent_gaps).max():.4f})")
        print(f"    Mean PPL gap:     {np.abs(paired_ppl_gaps).mean():.4f}")
        print(f"    Mean ΔSTR:        {paired_deltas.mean():+.6f}")
        print(f"    Median ΔSTR:      {np.median(paired_deltas):+.6f}")
        print(f"    Std ΔSTR:         {paired_deltas.std():.6f}")
        
        # Wilcoxon signed-rank test (paired)
        stat, p = stats.wilcoxon(paired_deltas, alternative='two-sided')
        # Effect size: r = Z / sqrt(N)
        z = stats.norm.ppf(p / 2)
        r = abs(z) / np.sqrt(len(paired_deltas))
        
        print(f"    Wilcoxon signed-rank p = {p:.4f}")
        print(f"    Effect size r = {r:.3f}")
        
        # Direction consistency
        pos_frac = (paired_deltas > 0).mean()
        print(f"    Direction: {pos_frac*100:.1f}% pairs have STR(truth) > STR(halluc)")
    else:
        print(f"    Too few pairs for paired test")
    
    # ── Summary ──
    print(f"\n  {'='*65}")
    print(f"  PROBE SUMMARY — {model_key.upper()}")
    print(f"  {'='*65}")
    print(f"  Global ΔSTR:        {global_delta:+.6f} (p={global_p:.4f})")
    print(f"  Significant bins:   {significant_bins}/{n_bins}")
    print(f"  Matched pairs:      {len(paired_deltas)}")
    if len(all_deltas) > 0:
        print(f"  Mean bin ΔSTR:      {np.mean(all_deltas):+.6f}")
        sign_consistent = sum(1 for d in all_deltas if d > 0)
        print(f"  Sign consistency:   {sign_consistent}/{len(all_deltas)} bins positive")
    
    # Decision
    print()
    if significant_bins >= 2 and len(paired_deltas) >= 50:
        print(f"  ✅ VERDICT: E5 VIABLE (strong version)")
    elif significant_bins >= 1 or (len(paired_deltas) >= 30 and abs(np.mean(paired_deltas)) > 0):
        print(f"  ⚠️  VERDICT: E5 MARGINAL (weak version possible)")
    else:
        print(f"  ❌ VERDICT: E5 NOT SUPPORTED — fall back to regime-only")
    
    return {
        "model": model_key,
        "global_delta": global_delta,
        "global_p": global_p,
        "significant_bins": significant_bins,
        "n_matched_pairs": len(paired_deltas),
        "all_deltas": all_deltas,
    }


if __name__ == "__main__":
    print("\n" + "█" * 65)
    print("█  MATCHED-OUTPUT SEPARATION PROBE")
    print("█  Does trajectory signal survive output-level matching?")
    print("█" * 65)
    
    r_gpt2 = run_probe("gpt2", n_bins=5)
    r_llama = run_probe("llama3b", n_bins=5)
    
    # Cross-model consistency
    print(f"\n{'='*65}")
    print(f"CROSS-MODEL CONSISTENCY")
    print(f"{'='*65}")
    
    gpt2_sign = sum(1 for d in r_gpt2["all_deltas"] if d > 0)
    llama_sign = sum(1 for d in r_llama["all_deltas"] if d > 0)
    
    print(f"  GPT-2:  {gpt2_sign}/{len(r_gpt2['all_deltas'])} bins positive, "
          f"global p={r_gpt2['global_p']:.4f}")
    print(f"  Llama:  {llama_sign}/{len(r_llama['all_deltas'])} bins positive, "
          f"global p={r_llama['global_p']:.4f}")
    
    both_sig = r_gpt2["significant_bins"] >= 1 and r_llama["significant_bins"] >= 1
    print(f"\n  Both models have ≥1 significant bin: {'YES ✅' if both_sig else 'NO ❌'}")
    
    print(f"\n{'='*65}")
    print(f"FINAL DECISION POINT")
    print(f"{'='*65}")
    if both_sig:
        print("  → E5 has cross-model evidence. Proceed to full design.")
    else:
        print("  → Evidence insufficient for strong E5. Consider weak version or regime-only.")
    print()
