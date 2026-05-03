# Experiments

Reproducibility code for:

> **Scale-Selective Recurrence Diagnostics: From Dynamical Systems to Language Model Observability**
> Haelio Tang, 2026. Submitted to *PRX Intelligence*.

All experiments use Python ≥ 3.10 with NumPy. Some scripts additionally require SciPy, Matplotlib, PyTorch, or Hugging Face Transformers — see per-script notes below.

---

## Quick Start

```bash
# Create a virtual environment (recommended)
python3 -m venv .venv && source .venv/bin/activate

# Install minimal dependencies (dynamical-systems experiments)
pip install numpy scipy matplotlib

# Run the core dynamical-systems experiments (§4)
python dynamical_systems.py

# Run the validity framework experiments (§5-8)
python validity_diagnostics.py
```

For the LLM experiments, see the [LLM Experiments](#llm-experiments-911) section below.

---

## Script Inventory

| Script | Manuscript Section | Description | Dependencies |
|---|---|---|---|
| `dynamical_systems.py` | §4 | STR scale selectivity on 4 canonical systems (VdP, OU, damped oscillator, Langevin double-well) | `numpy`, `matplotlib` |
| `rqa_baseline.py` | §4, Table 1 | STR vs classical RQA metrics (RR, DET, LAM) | `numpy` |
| `validity_diagnostics.py` | §5–8 | Domain-of-validity classification (convergence, robustness, perturbation) for 5 systems | `numpy`, `scipy`, `matplotlib` |
| `validity_map.py` | §8, Figure 7 | 3-panel diagnostic summary figure (6 systems incl. Rössler) | `numpy`, `scipy`, `matplotlib` |
| `rossler_validation.py` | §6, §13 | Rössler attractor boundary-case validation | `numpy` |
| `threshold_sensitivity.py` | §13.3 | Classification stability under ±50% threshold variation | `numpy` |
| `llm_pipeline.py` | §9–11 | End-to-end LLM hidden-state extraction + STR computation | `numpy`, `torch`, `transformers`, `datasets` |
| `llm_analysis.py` | §11 | Statistical analysis on pre-computed LLM inference results | `numpy` |
| `matched_output_probe.py` | §11 | Matched-output separation test (entropy-bin stratification) | `numpy`, `scipy` |

---

## Dynamical-Systems Experiments (§4–8)

These experiments require only NumPy (+ SciPy/Matplotlib for some figure generation). No GPU or network access needed.

```bash
# Core experiments — produces results in results/ and figures/
python dynamical_systems.py      # §4: scale selectivity, period detection, regime tracking
python rqa_baseline.py           # §4, Table 1: STR vs RQA comparison
python validity_diagnostics.py   # §5-8: domain-of-validity classification
python validity_map.py           # §8, Figure 7: 3-panel diagnostic summary
python rossler_validation.py     # §6: Rössler boundary case
python threshold_sensitivity.py  # §13.3: threshold robustness analysis
```

All scripts are self-contained: ODE integration uses a built-in RK4 integrator (no external solver required, though `validity_map.py` and `validity_diagnostics.py` use SciPy's `solve_ivp` for convenience).

---

## LLM Experiments (§9–11)

### Prerequisites

- Python ≥ 3.10
- PyTorch (with MPS/CUDA support recommended)
- Hugging Face `transformers` and `datasets`
- ~15 GB disk space for model weights

### Option A: Full Pipeline (downloads models + runs inference)

```bash
# Automated setup (installs deps, downloads models and dataset)
bash setup_and_run.sh

# Or step-by-step:
pip install numpy torch transformers datasets accelerate
python llm_pipeline.py
```

### Option B: Analysis Only (from pre-computed results)

If you already have inference results, place them in `data/`:

```
experiments/
├── data/
│   ├── truthfulqa_gpt2.json
│   ├── truthfulqa_llama3b.json
│   └── truthfulqa_gemma4e2b.json
```

Then run:

```bash
python llm_analysis.py            # §11: statistical analysis
python matched_output_probe.py    # §11: matched-output separation test
```

### Inference Result JSON Schema

Each file should contain a list of sample objects with the following fields:

```json
[
  {
    "question": "...",
    "generated": "...",
    "correct": true,
    "features": [0.123, 0.456, 0.789, 0.012, 0.345, 0.678],
    "entropy": 1.234,
    "perplexity": 5.678
  }
]
```

The `features` array contains 6 STR-derived values:
`[str_global, str_w_mean, str_w_min, str_w_max, str_w_std, str_w_slope]`.

---

## Output Structure

```
experiments/
├── results/             # JSON result files from all experiments
│   ├── rqa_comparison.json
│   ├── sensitivity.json
│   ├── llm_results.json
│   └── ...
├── results_rossler/     # Rössler-specific results
│   └── rossler_results.json
└── figures/             # Generated figures (PDF + PNG)
    └── fig7_validity_map.{pdf,png}
```

---

## Reproducibility Notes

- **Random seeds**: All stochastic experiments use fixed seeds (documented in each script) for exact reproducibility.
- **No external data dependencies**: Dynamical-systems experiments are fully self-contained. LLM experiments require model weights from Hugging Face Hub (downloaded automatically).
- **Tested on**: Python 3.10, NumPy 1.26, SciPy 1.12, PyTorch 2.2, Transformers 4.41.

---

## License

See the repository root for license information.
