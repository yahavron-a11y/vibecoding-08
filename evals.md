# Translation Evaluation Report (`l08`)

## 1. Setup
- **Pipeline & Agents**: Isolated 3-hop blind translation loop (`EN → FR → HE → EN`) using `translator-fr`, `translator-he`, and `translator-en` (Version A: 1-line prompt; Version B: silent checklist of names/numbers/dates/negations), evaluated by an independent QA `judge` that receives only `ORIGINAL`, `FINAL`, and `judge_tools.py` metrics.
- **Models**: `gemini-4-carbon-low` (translators), `gemini-4-neon-high` (QA judge), and `paraphrase-multilingual-MiniLM-L12-v2` (cosine embeddings) + `rapidfuzz` (Levenshtein).
- **Test Set & Grid**: 4 Political Science English texts (`t1` abstract, `t2` news, `t3` idiom-rich, `t4` factual with names/numbers/date/negations; 85–92 words each, fictitious names) × 5 input-noise conditions (`none 0%`, `char 20%`, `char 40%`, `word 20%`, `word 40%`; `seed=42`, applied before `translator-fr` only) = 20 runs per version.

## 2. Results
Artifacts: [results/noise-A.png](results/noise-A.png) | [results/confusion.md](results/confusion.md) | [results/ab.md](results/ab.md)

| Condition | A Cosine | B Cosine | A Levenshtein | B Levenshtein | A Judge (/5) | B Judge (/5) | A Kept | B Kept |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `none` (0%) | 0.954 | 0.956 | 0.797 | 0.793 | 4.50 | 4.25 | 4/4 | 4/4 |
| `char` (20%) | 0.956 | 0.968 | 0.823 | 0.844 | 4.00 | 3.75 | 3/4 | 4/4 |
| `char` (40%) | 0.912 | 0.916 | 0.823 | 0.780 | 3.75 | 3.50 | 4/4 | 3/4 |
| `word` (20%) | 0.632 | 0.608 | 0.683 | 0.662 | 1.00 | 1.00 | 0/4 | 0/4 |
| `word` (40%) | 0.446 | 0.451 | 0.560 | 0.551 | 1.00 | 1.00 | 0/4 | 0/4 |
| **Overall Mean** | **0.780** | **0.780** | **0.737** | **0.726** | **2.85** | **2.70** | **11/20** | **11/20** |

- **Human Calibration ([results/confusion.md](results/confusion.md))**: On 10 blind-labeled rows from Version A, `cosine_sim >= 0.85` achieved **100% accuracy** (TP=5, FP=0, FN=0, TN=5) vs. LLM Judge **90% accuracy** (TP=5, FP=1 on `t2_char_0.4`, FN=0, TN=4).
- **A/B Test ([results/ab.md](results/ab.md))**: Paired permutation test (10,000 flips, `seed=0`) yields one-sided `p = 1.0000` on `judge_score` (`d = -0.409`) and `p = 0.5212` on `cosine_sim` (`d = -0.013`); improvement of Version B over Version A was **not** statistically proven.

## 3. When Each Metric Lies
- **Levenshtein**: Lies whenever surface word order changes while meaning stays identical (penalizing valid paraphrases like `ORIG vs R1 = 0.734`) or when a few flipped characters invert meaning (rewarding `ORIG vs R3 = 0.759` despite a dropped `"not"` and wrong name).
- **Cosine**: Lies when two sentences share topic vocabulary while reversing polarity or altering key entities (e.g., `ORIG vs R3` still scores `0.685`, and gibberish `t1_word_0.2` scores `0.802`).
- **LLM Judge**: Lies when it is overly lenient on subtle factual or entity drift (e.g., marking `t2_char_0.4` as `meaning_preserved=True` even though `Valdoria → Veloria`, `Tuesday → Thursday`, and `Mateo Solis → Matteo Rossi`).

## 4. 10/90 Audit (from `results/A.csv` & `results/B.csv`)
| Category | Calls | Input Tokens | Output Tokens | Total Tokens | Share | Reported Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Product baseline** (4 clean texts × 3 translators in A; ~3/4 of clean A) | 12 | ~98,757 | ~6,471 | **~105,228** | **7.6%** | `$0.00` |
| **Testing & eval** (all judges + 16 noisy A runs + all 20 B runs) | 148 | ~1,209,767 | ~78,042 | **~1,287,809** | **92.4%** | `$0.00` |
| **Total (`A.csv` + `B.csv`)** | **160** | **1,308,524** | **84,513** | **1,393,037** | **100%** | **`$0.00`** |

*(Note: `agy` CLI reports token counts but `$0.00` cost on subscription quota; by volume, **~92.4%** of tokens went to evaluation/testing vs. **~7.6%** to baseline translation.)*

## 5. Limits
Only **4 texts** (one per genre), **10 human labels** (small sample for confusion metrics), and **1 repeat** (`seed=42`) per noise level, limiting statistical power and variance estimates.

## 6. Next Steps for Homework
1. Expand the corpus to 15–20 Political Science texts across 3+ noise seeds (`seed=42, 43, 44`) to estimate run-to-run variance and boost permutation test power.
2. Add an explicit entity/date/negation extraction check in `judge_tools.py` (or a stricter `judge.md` rubric) to eliminate false positives like `t2_char_0.4`.
3. Test a Version C prompt targeting entity preservation and typo-aware denoising, then re-run `ab_test.py` and re-calibrate against a larger blind human sample (n ≥ 30).
