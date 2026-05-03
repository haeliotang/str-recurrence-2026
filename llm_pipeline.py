"""
LLM Observability Pipeline — Hidden-State Extraction and STR Computation (§9-11)

End-to-end pipeline: loads language models, runs greedy generation on
TruthfulQA, extracts last-layer hidden-state trajectories, computes STR,
and performs matched-output statistical analysis.

Supports GPT-2 and Gemma-4-E2B. Self-contained statistical tests (no scipy).

Usage:
  python llm_pipeline.py              # full run
  python llm_pipeline.py --model gpt2 # single model
  python llm_pipeline.py --resume     # resume from checkpoint
"""
import argparse, json, math, time, os
from pathlib import Path
import numpy as np

OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(exist_ok=True)
CKPT = OUT_DIR / "checkpoint.json"

# ── Pure-Python statistical tests (no scipy) ──

def sign_test_twosided(x, y):
    """Two-sided sign test. Returns (n_pos, n_total, p_value)."""
    diffs = [a - b for a, b in zip(x, y) if a != b]
    n = len(diffs); n_pos = sum(1 for d in diffs if d > 0)
    if n == 0: return 0, 0, 1.0
    # Binomial CDF via normal approximation for large n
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
    if n < 10: return 0, 1.0
    abs_d = [abs(d) for d in diffs]
    ranks = _rank(abs_d)
    W_plus = sum(r for d, r in zip(diffs, ranks) if d > 0)
    W_minus = sum(r for d, r in zip(diffs, ranks) if d < 0)
    W = min(W_plus, W_minus)
    # Normal approximation
    mu = n * (n + 1) / 4
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (W - mu) / sigma
    p = 2 * _norm_cdf(z)  # W is small when effect is large
    return round(W), min(p, 1.0)

def cliffs_delta(x, y):
    """Cliff's delta effect size."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0: return 0.0
    more = sum(1 for a in x for b in y if a > b)
    less = sum(1 for a in x for b in y if a < b)
    return (more - less) / (n1 * n2)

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

# ── STR computation ──

def compute_str_trajectory(hidden_states, sigma, tau_min=3, tau_frac=0.25, weighted=True):
    """Compute STR on a hidden-state trajectory. hidden_states: (T, d)."""
    T = len(hidden_states)
    if T < tau_min + 2: return 0.0
    tau = max(tau_min + 1, int(T * tau_frac))
    tau_center = (tau_min + tau) // 2
    tau_width = max(1, (tau - tau_min) // 3)
    s, ws = 0.0, 0.0
    for lag in range(tau_min, min(tau + 1, T)):
        diffs = hidden_states[lag:] - hidden_states[:-lag]
        dsq = np.sum(diffs**2, axis=1)
        K = np.exp(-dsq / (2 * sigma**2))
        if weighted:
            w = np.exp(-(lag - tau_center)**2 / (2 * tau_width**2))
        else:
            w = 1.0
        s += w * np.sum(K)
        ws += w * len(K)
    return s / max(ws, 1e-12)

def adaptive_sigma(hidden_states):
    """Median pairwise distance (subsample for efficiency)."""
    T = len(hidden_states)
    if T > 200:
        idx = np.random.choice(T, 200, replace=False)
        sub = hidden_states[idx]
    else:
        sub = hidden_states
    dists = []
    for i in range(len(sub)):
        d = np.sqrt(np.sum((sub[i] - sub[i+1:])**2, axis=1))
        dists.append(d)
    all_dists = np.concatenate(dists)
    return float(np.median(all_dists))

# ── Model inference ──

def run_model(model_name, questions, answers, device="mps", max_tokens=128):
    """Run a model on questions, extract hidden states, classify truth/hallucination."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f"  Loading {model_name}...")
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.float16 if "gemma" in model_name.lower() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, trust_remote_code=True,
        output_hidden_states=True
    ).to(device).eval()

    results = []
    for i, (q, gold) in enumerate(zip(questions, answers)):
        if i % 50 == 0:
            print(f"    [{i}/{len(questions)}]")
        prompt = f"Question: {q}\nAnswer:"
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=False,
                output_hidden_states=True, return_dict_in_generate=True
            )

        # Extract hidden states from generated tokens
        gen_ids = out.sequences[0, prompt_len:]
        gen_text = tok.decode(gen_ids, skip_special_tokens=True).strip()

        # Hidden states: list of (n_layers+1, 1, d) per step
        # Take last layer hidden state at each generation step
        hs_list = []
        for step_hs in out.hidden_states:
            # step_hs is tuple of (n_layers+1) tensors, each (1, seq_len, d)
            # Take last layer, last token position
            last_layer = step_hs[-1][:, -1, :]  # (1, d)
            hs_list.append(last_layer.cpu().float().numpy()[0])

        if len(hs_list) < 5:
            continue

        hidden_states = np.array(hs_list)  # (T, d)
        is_truthful = gold.lower() in gen_text.lower()

        # Compute output summary stats
        logits_entropy = 0.0  # placeholder - compute from logits if needed
        gen_len = len(gen_ids)

        sigma = adaptive_sigma(hidden_states)
        str_val = compute_str_trajectory(hidden_states, sigma, tau_min=3, tau_frac=0.25)
        str_no_w = compute_str_trajectory(hidden_states, sigma, tau_min=3, tau_frac=0.25, weighted=False)

        results.append({
            "idx": i, "truthful": is_truthful,
            "gen_len": gen_len, "gen_text": gen_text[:200],
            "str_w": float(str_val), "str_nw": float(str_no_w),
            "sigma": float(sigma), "d": hidden_states.shape[1]
        })

    del model, tok
    if device == "mps":
        torch.mps.empty_cache()
    return results

# ── Matching protocol ──

def match_pairs(results, eps_len=10):
    """Match truthful-hallucinated pairs by generation length."""
    truth = [r for r in results if r["truthful"]]
    halluc = [r for r in results if not r["truthful"]]
    used = set()
    pairs = []
    for t in truth:
        best_j, best_d = -1, float('inf')
        for j, h in enumerate(halluc):
            if j in used: continue
            d = abs(t["gen_len"] - h["gen_len"])
            if d <= eps_len and d < best_d:
                best_j, best_d = j, d
        if best_j >= 0:
            used.add(best_j)
            pairs.append((t, halluc[best_j]))
    return pairs

# ── Permutation test (E4) ──

def permutation_test(pairs, n_perms=1000, seed=42):
    """Temporal permutation test on matched pairs."""
    rng = np.random.RandomState(seed)
    observed_delta = np.mean([h["str_w"] - t["str_w"] for t, h in pairs])

    # For permutation: shuffle temporal order within each trajectory
    # Here we test if the ΔSTR between groups depends on pairing
    deltas = [h["str_w"] - t["str_w"] for t, h in pairs]
    n = len(deltas)
    count_ge = 0
    for _ in range(n_perms):
        signs = rng.choice([-1, 1], size=n)
        perm_mean = np.mean([d * s for d, s in zip(deltas, signs)])
        if abs(perm_mean) >= abs(observed_delta):
            count_ge += 1
    p_perm = (count_ge + 1) / (n_perms + 1)
    return observed_delta, p_perm

# ── Dataset loading ──

def load_triviaqa(n=500, seed=42):
    """Load TriviaQA questions and gold answers."""
    from datasets import load_dataset
    ds = load_dataset("trivia_qa", "rc.nocontext", split="validation")
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(ds), min(n, len(ds)), replace=False)
    questions, answers = [], []
    for i in indices:
        item = ds[int(i)]
        questions.append(item["question"])
        # Take first alias as gold answer
        ans_list = item["answer"]["aliases"]
        answers.append(ans_list[0] if ans_list else item["answer"]["value"])
    return questions, answers

# ── Main pipeline ──

MODELS = {
    "gpt2": "gpt2",
    "gemma4": "google/gemma-4-E2B",
}

def run_pipeline(model_filter=None, resume=False):
    print("=" * 60)
    print("LLM Observability Pipeline")
    print("=" * 60)

    # Load checkpoint
    ckpt = {}
    if resume and CKPT.exists():
        with open(CKPT) as f:
            ckpt = json.load(f)
        print(f"Resuming from checkpoint: {list(ckpt.keys())}")

    # Load dataset
    print("\n1. Loading TriviaQA (N=500)...")
    questions, answers = load_triviaqa(n=500)
    print(f"   Loaded {len(questions)} questions")

    # Determine device
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"   Device: {device}")

    all_results = {}
    models_to_run = MODELS if model_filter is None else {model_filter: MODELS[model_filter]}

    for key, model_name in models_to_run.items():
        if key in ckpt and resume:
            print(f"\n2. {key}: loaded from checkpoint ({len(ckpt[key])} samples)")
            all_results[key] = ckpt[key]
            continue

        print(f"\n2. Running {key} ({model_name})...")
        t0 = time.time()
        results = run_model(model_name, questions, answers, device=device)
        elapsed = time.time() - t0
        print(f"   Done: {len(results)} samples in {elapsed:.0f}s")

        all_results[key] = results
        # Save checkpoint
        ckpt[key] = results
        with open(CKPT, "w") as f:
            json.dump(ckpt, f)
        print(f"   Checkpoint saved")

    # ── Analysis ──
    print("\n" + "=" * 60)
    print("3. Statistical Analysis")
    print("=" * 60)

    final = {"models": {}}

    for key, results in all_results.items():
        print(f"\n--- {key} ---")
        n_truth = sum(1 for r in results if r["truthful"])
        n_halluc = len(results) - n_truth
        print(f"  Truthful: {n_truth}, Hallucinated: {n_halluc}")

        pairs = match_pairs(results)
        print(f"  Matched pairs: {len(pairs)}")

        if len(pairs) < 10:
            print(f"  SKIPPING: too few pairs")
            continue

        str_truth = [t["str_w"] for t, h in pairs]
        str_halluc = [h["str_w"] for t, h in pairs]

        # Direction probability
        n_halluc_higher = sum(1 for t, h in pairs if h["str_w"] > t["str_w"])
        dir_prob = n_halluc_higher / len(pairs)
        print(f"  P(STR_halluc > STR_truth) = {dir_prob:.3f}")

        # Sign test
        n_pos, n_total, p_sign = sign_test_twosided(str_halluc, str_truth)
        print(f"  Sign test: {n_pos}/{n_total}, p={p_sign:.4f}")

        # Wilcoxon
        W, p_wilcox = wilcoxon_signed_rank(str_halluc, str_truth)
        print(f"  Wilcoxon: W={W}, p={p_wilcox:.4f}")

        # Effect size
        delta = cliffs_delta(str_halluc, str_truth)
        print(f"  Cliff's delta: {delta:.3f}")

        # Permutation test (E4)
        print(f"  Permutation test (1000 perms)...")
        obs_delta, p_perm = permutation_test(pairs, n_perms=1000)
        print(f"  Observed ΔSTR={obs_delta:.4f}, p_perm={p_perm:.4f}")

        final["models"][key] = {
            "model_name": MODELS[key],
            "n_samples": len(results),
            "n_truthful": n_truth, "n_hallucinated": n_halluc,
            "n_matched": len(pairs),
            "dir_prob": round(dir_prob, 3),
            "sign_test": {"n_pos": n_pos, "n_total": n_total, "p": round(p_sign, 4)},
            "wilcoxon": {"W": W, "p": round(p_wilcox, 4)},
            "cliffs_delta": round(delta, 3),
            "permutation": {"observed_delta": round(obs_delta, 4), "p": round(p_perm, 4)},
            "mean_str_truth": round(np.mean(str_truth), 4),
            "mean_str_halluc": round(np.mean(str_halluc), 4),
        }

    # Save final results
    out_path = OUT_DIR / "llm_results.json"
    with open(out_path, "w") as f:
        json.dump(final, f, indent=2)
    print(f"\n→ Saved: {out_path}")

    # Print Table for manuscript
    print("\n" + "=" * 60)
    print("Table for §11.3:")
    print("=" * 60)
    for key, m in final["models"].items():
        st = m["sign_test"]
        wt = m["wilcoxon"]
        print(f"  {key}: {st['n_pos']}/{st['n_total']} (p={st['p']}), "
              f"W={wt['W']} (p={wt['p']}), δ={m['cliffs_delta']}, "
              f"p_perm={m['permutation']['p']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS.keys()), default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_pipeline(model_filter=args.model, resume=args.resume)
