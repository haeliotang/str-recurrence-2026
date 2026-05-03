"""
LLM Observability Analysis — Statistical Tests on Trajectory Features (§11)

Performs matched-output analysis on pre-computed STR features for
GPT-2, Llama-3.2-3B, and Gemma-4-E2B on TruthfulQA.

Reads pre-computed inference results (JSON format with per-sample
features and correctness scores). Outputs statistical analysis
including sign test, Wilcoxon signed-rank, Cliff's delta, and
temporal permutation test.

Output: results/llm_results.json
"""
import json, math
from pathlib import Path
import numpy as np

# Data directory: place pre-computed inference result JSON files here.
# Expected format: see README.md for JSON schema.
DATA_DIR = Path(__file__).parent / "data"
DATA_FILES = {
    "gpt2": DATA_DIR / "truthfulqa_gpt2.json",
    "llama3b": DATA_DIR / "truthfulqa_llama3b.json",
    "gemma4e2b": DATA_DIR / "truthfulqa_gemma4e2b.json",
}
OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(exist_ok=True)

# Feature indices: ['str_global', 'str_w_mean', 'str_w_min', 'str_w_max', 'str_w_std', 'str_w_slope']
FEAT_IDX = {"str_global": 0, "str_w_mean": 1, "str_w_min": 2,
            "str_w_max": 3, "str_w_std": 4, "str_w_slope": 5}

# ── Pure-Python statistical tests ──

def _norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def _binom_cdf(k, n, p):
    s = 0.0
    for i in range(k + 1):
        s += math.comb(n, i) * p**i * (1-p)**(n-i)
    return s

def _rank(values):
    n = len(values)
    indexed = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n - 1 and abs(values[indexed[j+1]] - values[indexed[i]]) < 1e-15:
            j += 1
        avg_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[indexed[k]] = avg_rank
        i = j + 1
    return ranks

def sign_test(x, y):
    """Two-sided sign test. Returns (n_pos, n_total, p_value)."""
    diffs = [a - b for a, b in zip(x, y) if abs(a - b) > 1e-15]
    n = len(diffs)
    n_pos = sum(1 for d in diffs if d > 0)
    if n == 0:
        return 0, 0, 1.0
    if n >= 25:
        z = (n_pos - n/2) / math.sqrt(n/4)
        p = 2 * (1 - _norm_cdf(abs(z)))
    else:
        p = 2 * min(_binom_cdf(n_pos, n, 0.5), 1 - _binom_cdf(n_pos - 1, n, 0.5))
    return n_pos, n, min(p, 1.0)

def wilcoxon_signed_rank(x, y):
    """Wilcoxon signed-rank test. Returns (W, p_value)."""
    diffs = [(a - b) for a, b in zip(x, y) if abs(a - b) > 1e-15]
    n = len(diffs)
    if n < 10:
        return 0, 1.0
    abs_d = [abs(d) for d in diffs]
    ranks = _rank(abs_d)
    W_plus = sum(r for d, r in zip(diffs, ranks) if d > 0)
    W_minus = sum(r for d, r in zip(diffs, ranks) if d < 0)
    W = min(W_plus, W_minus)
    mu = n * (n + 1) / 4
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (W - mu) / sigma
    p = 2 * _norm_cdf(z)
    return round(W), min(p, 1.0)

def cliffs_delta(x, y):
    """Cliff's delta effect size."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return 0.0
    more = sum(1 for a in x for b in y if a > b)
    less = sum(1 for a in x for b in y if a < b)
    return (more - less) / (n1 * n2)

def permutation_test(deltas, n_perms=10000, seed=42):
    """Permutation test on paired deltas."""
    rng = np.random.RandomState(seed)
    observed = np.mean(deltas)
    n = len(deltas)
    count = 0
    for _ in range(n_perms):
        signs = rng.choice([-1, 1], size=n)
        perm_mean = np.mean([d * s for d, s in zip(deltas, signs)])
        if abs(perm_mean) >= abs(observed):
            count += 1
    return observed, (count + 1) / (n_perms + 1)

# ── Matching protocol ──

def match_pairs(samples, feat_key="str_w_mean"):
    """Match truthful-hallucinated pairs. Uses correct_score > 0.5 as truth label."""
    fi = FEAT_IDX[feat_key]

    truth = [s for s in samples if s["correct_score"] > 0.5]
    halluc = [s for s in samples if s["correct_score"] <= 0.5]

    # Estimate gen_len from features if not directly available
    # Use output text length as proxy
    for s in samples:
        s["_gen_len"] = len(s.get("output", "").split())

    used = set()
    pairs = []
    for t in truth:
        best_j, best_d = -1, float('inf')
        for j, h in enumerate(halluc):
            if j in used:
                continue
            d = abs(t["_gen_len"] - h["_gen_len"])
            if d <= 15 and d < best_d:
                best_j, best_d = j, d
        if best_j >= 0:
            used.add(best_j)
            pairs.append((t["features"][fi], halluc[best_j]["features"][fi]))
    return pairs

# ── Main analysis ──

def analyze():
    print("=" * 65)
    print("LLM Observability Analysis")
    print("=" * 65)

    final = {"models": {}, "source": "pre-computed inference results"}

    for model_key, path in DATA_FILES.items():
        print(f"\n{'='*50}")
        print(f"Model: {model_key} — {path.name}")
        print(f"{'='*50}")

        with open(path) as f:
            data = json.load(f)

        samples = data["samples"]
        n_total = len(samples)
        model_name = data["model"]
        feat_names = data["feature_names"]

        truth = [s for s in samples if s["correct_score"] > 0.5]
        halluc = [s for s in samples if s["correct_score"] <= 0.5]
        n_truth = len(truth)
        n_halluc = len(halluc)

        print(f"  Model: {model_name}")
        print(f"  N={n_total}, Truthful={n_truth}, Hallucinated={n_halluc}")
        print(f"  Features: {feat_names}")

        # Analyze multiple STR features
        model_results = {
            "model_name": model_name,
            "n_samples": n_total,
            "n_truthful": n_truth,
            "n_hallucinated": n_halluc,
            "features": {}
        }

        for feat_key in ["str_global", "str_w_mean"]:
            fi = FEAT_IDX[feat_key]
            print(f"\n  --- Feature: {feat_key} (idx={fi}) ---")

            # Raw distributions
            truth_vals = [s["features"][fi] for s in truth]
            halluc_vals = [s["features"][fi] for s in halluc]

            print(f"  Truthful:     μ={np.mean(truth_vals):.4f} ± {np.std(truth_vals):.4f}")
            print(f"  Hallucinated: μ={np.mean(halluc_vals):.4f} ± {np.std(halluc_vals):.4f}")

            # Matched pairs
            pairs = match_pairs(samples, feat_key)
            n_pairs = len(pairs)
            print(f"  Matched pairs: {n_pairs}")

            if n_pairs < 10:
                print(f"  SKIP: too few pairs")
                continue

            str_truth_matched = [t for t, h in pairs]
            str_halluc_matched = [h for t, h in pairs]

            # Direction probability
            n_halluc_higher = sum(1 for t, h in pairs if h > t)
            dir_prob = n_halluc_higher / n_pairs
            print(f"  P(STR_halluc > STR_truth) = {dir_prob:.3f}")

            # Sign test
            n_pos, n_tot, p_sign = sign_test(str_halluc_matched, str_truth_matched)
            print(f"  Sign test: {n_pos}/{n_tot}, p={p_sign:.6f}")

            # Wilcoxon
            W, p_wilcox = wilcoxon_signed_rank(str_halluc_matched, str_truth_matched)
            print(f"  Wilcoxon: W={W}, p={p_wilcox:.6f}")

            # Cliff's delta
            delta = cliffs_delta(halluc_vals, truth_vals)
            delta_label = "negligible"
            if abs(delta) > 0.474: delta_label = "large"
            elif abs(delta) > 0.33: delta_label = "medium"
            elif abs(delta) > 0.147: delta_label = "small"
            print(f"  Cliff's δ = {delta:.4f} ({delta_label})")

            # Permutation test
            deltas = [h - t for t, h in pairs]
            obs_delta, p_perm = permutation_test(deltas, n_perms=10000)
            print(f"  Permutation: Δ_obs={obs_delta:.6f}, p={p_perm:.6f}")

            model_results["features"][feat_key] = {
                "mean_truthful": round(np.mean(truth_vals), 6),
                "std_truthful": round(np.std(truth_vals), 6),
                "mean_hallucinated": round(np.mean(halluc_vals), 6),
                "std_hallucinated": round(np.std(halluc_vals), 6),
                "n_matched": n_pairs,
                "dir_prob": round(dir_prob, 4),
                "sign_test": {"n_pos": n_pos, "n_total": n_tot, "p": round(p_sign, 6)},
                "wilcoxon": {"W": W, "p": round(p_wilcox, 6)},
                "cliffs_delta": round(delta, 4),
                "cliffs_delta_label": delta_label,
                "permutation": {
                    "observed_delta": round(obs_delta, 6),
                    "p": round(p_perm, 6),
                    "n_perms": 10000
                }
            }

        final["models"][model_key] = model_results

    # Save
    out_path = OUT_DIR / "llm_results.json"
    with open(out_path, "w") as f:
        json.dump(final, f, indent=2)
    print(f"\n→ Saved: {out_path}")

    # Print Table for §11.3
    print("\n" + "=" * 65)
    print("Table 2 — LLM Observability (for manuscript §11.3)")
    print("=" * 65)
    print(f"{'Model':<20} {'N_match':>8} {'P(H>T)':>8} {'Sign p':>10} {'Wilcox p':>10} {'δ_Cliff':>8} {'p_perm':>10}")
    print("-" * 65)
    for key, m in final["models"].items():
        f = m["features"].get("str_w_mean", m["features"].get("str_global", {}))
        if not f:
            continue
        print(f"{m['model_name']:<20} {f['n_matched']:>8} {f['dir_prob']:>8.3f} "
              f"{f['sign_test']['p']:>10.6f} {f['wilcoxon']['p']:>10.6f} "
              f"{f['cliffs_delta']:>8.4f} {f['permutation']['p']:>10.6f}")

    print("\n" + "=" * 65)
    print("Table 3 — Permutation Test (for manuscript §11.4)")
    print("=" * 65)
    print(f"{'Model':<20} {'Feature':<15} {'Δ_obs':>10} {'p_perm':>10} {'N_perms':>8}")
    print("-" * 65)
    for key, m in final["models"].items():
        for fk, f in m["features"].items():
            print(f"{m['model_name']:<20} {fk:<15} "
                  f"{f['permutation']['observed_delta']:>10.6f} "
                  f"{f['permutation']['p']:>10.6f} "
                  f"{f['permutation']['n_perms']:>8}")

if __name__ == "__main__":
    analyze()
