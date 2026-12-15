# L08 — Translation Evaluation Pipeline (`EN → FR → HE → EN`)

End-to-end evaluation harness for a 3-hop blind translation pipeline in **Political Science**, covering test-set generation, session-leakage testing, deterministic noise injection, automated similarity metrics, an independent LLM QA judge, blind human calibration (confusion matrices), a paired permutation A/B test, and a 10/90 token/cost audit.

## Project Structure

```text
l08/
├── texts/
│   ├── t1.txt                  # Academic abstract (85 words)
│   ├── t2.txt                  # Short news item (86 words)
│   ├── t3.txt                  # Idiom-rich informal paragraph (92 words)
│   └── t4.txt                  # Factual text: names, numbers, date, negations (87 words)
├── .claude/agents/             # Sub-agent definitions (translator-fr/he/en, judge)
├── versions/
│   ├── A/                      # Version A: 1-line translation prompts
│   ├── B/                      # Version B: silent entity/number/date/negation checklist
│   └── judge.md                # Independent QA judge prompt (strict JSON rubric)
├── noise.py                    # Deterministic char & word noise generator (stdlib only)
├── judge_tools.py              # Levenshtein + multilingual MiniLM cosine similarity CLI
├── agy_client.py               # Isolated non-interactive `agy` CLI wrapper
├── run_loop.py                 # Parallel 20-condition grid runner (4 texts × 5 noise levels)
├── plot.py                     # 2-panel noise robustness chart generator
├── confusion.py                # Confusion matrices vs. blind human labels
├── ab_test.py                  # Paired permutation A/B test (10,000 sign flips, seed 0)
├── runs/
│   ├── t1-loop.md              # Blind sub-agent vs. same-session leakage experiment
│   ├── log-A.jsonl             # Full intermediate traces for Version A (20 runs)
│   └── log-B.jsonl             # Full intermediate traces for Version B (20 runs)
├── results/
│   ├── A.csv                   # Version A evaluation metrics & token usage
│   ├── B.csv                   # Version B evaluation metrics & token usage
│   ├── noise-A.png             # Character vs. word noise robustness plot (Version A)
│   ├── human.csv               # 10 blind-labeled rows (seed 1, >=4 from 40% noise)
│   ├── confusion.md            # Confusion matrix metrics report
│   ├── confusion.png           # Confusion matrix heatmaps
│   └── ab.md                   # Paired permutation A/B test report
└── evals.md                    # Concise one-page evaluation summary
```

## Methodology & Experiments

### 1. Test Set (`texts/t1.txt` – `t4.txt`)
Four fictitious Political Science texts (85–92 words each) spanning academic prose, news, idioms, and a factual stress test (`t4.txt`: person names `Elena Vargas` and `Thomas Albright`, numbers `18`, `64%`, `320`, date `March 14, 2021`, and negations `did not`, `never`).

### 2. Blind Sub-Agents & Session-Leakage Experiment (`runs/t1-loop.md`)
Running `EN → FR → HE → EN` via isolated sub-agents (`translator-fr` → `translator-he` → `translator-en`, never showing the original to downstream agents) vs. translating Hebrew back to English in the same session demonstrated clear **context leakage**: the blind loop diverged from the original in 10 lexical/structural places (e.g., `fiscal accountability → fiscal responsibility`, `audit boards → audit committees`), whereas the same-session translation silently recovered 6 original English phrasings not uniquely determined by the Hebrew text.

### 3. Noise Injection (`noise.py`) & Metric Calibration (`judge_tools.py`)
- **`noise.py`** applies deterministic (`--seed 42`) character noise (QWERTY neighbor replacement, deletion, adjacent swap) or word noise (random unrelated English words) while preserving punctuation and numbers.
- **`judge_tools.py`** computes `levenshtein_sim` (`rapidfuzz`) and `cosine_sim` / `cosine_dist` using `paraphrase-multilingual-MiniLM-L12-v2`.
- Sanity check on `ORIG` (*"Dr. Cohen did not approve the budget for 2025, because the report arrived late."*) vs. paraphrase `R1` and corrupted `R3` (*"Dr. Kahn approved the budget for 2025, although the report arrived late."*):

| Pair | `levenshtein_sim` | `cosine_sim` | `cosine_dist` | QA Judge |
| :--- | :---: | :---: | :---: | :---: |
| `ORIG` vs `R1` (valid paraphrase) | `0.734` | `0.984` | `0.016` | — |
| `ORIG` vs `R3` (dropped `"not"` + wrong name) | `0.759` | `0.685` | `0.315` | **1/5** (`meaning_preserved: false`) |

`levenshtein_sim` scored the broken `R3` higher than the valid `R1`, confirming why automated surface metrics must be paired with semantic judging.

### 4. Full Noise Grid (`run_loop.py`) & Robustness Plot (`plot.py`)
Every text (`t1`–`t4`) was evaluated across 5 noise conditions (`none 0%`, `char 20%`, `char 40%`, `word 20%`, `word 40%`; `seed=42`, applied before `translator-fr` only), using isolated non-interactive `agy` CLI calls (`gemini-4-carbon-low` for translators, `gemini-4-neon-high` for the QA judge).

| Condition | A Cosine | B Cosine | A Levenshtein | B Levenshtein | A Judge (/5) | B Judge (/5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `none` (0%) | 0.954 | 0.956 | 0.797 | 0.793 | 4.50 | 4.25 |
| `char` (20%) | 0.956 | 0.968 | 0.823 | 0.844 | 4.00 | 3.75 |
| `char` (40%) | 0.912 | 0.916 | 0.823 | 0.780 | 3.75 | 3.50 |
| `word` (20%) | 0.632 | 0.608 | 0.683 | 0.662 | 1.00 | 1.00 |
| `word` (40%) | 0.446 | 0.451 | 0.560 | 0.551 | 1.00 | 1.00 |
| **Overall Mean** | **0.780** | **0.780** | **0.737** | **0.726** | **2.85** | **2.70** |

![Noise Robustness (Version A)](results/noise-A.png)

**Takeaway**: Word noise degrades translation quality far more severely than character noise—translators recover well from up to 40% typos, whereas 20% word substitutions collapse meaning (`judge_score = 1.0/5`).

### 5. Blind Human Calibration (`results/human.csv`, `confusion.py`)
Ten rows from `results/A.csv` (`seed=1`: 4 from 40%, 4 from 20%, 2 from 0%) were labeled strictly blindly (seeing only `original` and `final`, with no scores or noise tags) and compared against the LLM judge (`meaning_preserved`) and `cosine_sim >= 0.85`:

| Predictor | TP | FP | FN | TN | Accuracy | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LLM Judge (`meaning_preserved`) | 5 | 1 | 0 | 4 | 0.900 | 0.833 | 1.000 |
| Cosine (`cosine_sim >= 0.85`) | 5 | 0 | 0 | 5 | 1.000 | 1.000 | 1.000 |

![Confusion Matrices](results/confusion.png)

On this 10-row sample, `cosine_sim >= 0.85` agreed with all 10 blind labels (`100%`), while the LLM judge produced 1 false positive on `t2_char_0.4` (entity/date drift: `Valdoria → Veloria`, `Tuesday → Thursday`, `Mateo Solis → Matteo Rossi`).

### 6. Paired Permutation A/B Test (`ab_test.py`, `results/ab.md`)
Comparing Version B (silent entity/number/date/negation checklist) against Version A across all 20 paired `(text, noise, level)` rows (10,000 random sign flips, `seed=0`, one-sided $H_0: \mu_{B-A} \le 0$):
- **`judge_score`**: Mean A = `2.8500`, Mean B = `2.7000`, Diff = `-0.1500`, `p = 1.0000`, `d = -0.4094`
- **`cosine_sim`**: Mean A = `0.7801`, Mean B = `0.7797`, Diff = `-0.0004`, `p = 0.5212`, `d = -0.0133`
- **Conclusion**: Because `p >= 0.05` on both metrics, we fail to reject $H_0$ — an improvement of Version B over Version A was not statistically proven.

### 7. 10/90 Token Audit
Across `results/A.csv` and `results/B.csv` (160 isolated `agy` calls; `1,393,037` total tokens; `$0.00` reported cost on subscription quota), **~7.6%** (`~105K` tokens, 12 calls) went to baseline clean translation while **~92.4%** (`~1.29M` tokens, 148 calls) went to QA judging, noisy stress tests, and A/B evaluation. See [evals.md](evals.md) for the full one-page summary.

## Reproducing the Pipeline

```powershell
# 1. Noise demo on texts\t4.txt
uv run noise.py texts\t4.txt --type char --level 0.2 --seed 42
uv run noise.py texts\t4.txt --type word --level 0.2 --seed 42

# 2. Pairwise metrics
uv run judge_tools.py texts\t1.txt texts\t1.txt

# 3. Full evaluation grid (Version A and Version B)
uv run run_loop.py --version A --workers 4
uv run run_loop.py --version B --workers 4

# 4. Charts, confusion matrices, and A/B test
uv run plot.py --input results\A.csv --output results\noise-A.png
uv run confusion.py
uv run ab_test.py
```
