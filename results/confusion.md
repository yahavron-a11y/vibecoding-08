# Confusion Matrix Evaluation (Version A vs. Blind Human Labels)

Positive class = **meaning kept** (`human_kept == yes`).

## Summary Metrics

| Predictor | TP | FP | FN | TN | Accuracy | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LLM Judge (`meaning_preserved`) | 5 | 1 | 0 | 4 | 0.900 | 0.833 | 1.000 |
| Cosine (`cosine_sim >= 0.85`) | 5 | 0 | 0 | 5 | 1.000 | 1.000 | 1.000 |

## Confusion Matrices

### 1. LLM Judge (`meaning_preserved`) vs. Human

| | Pred: Yes | Pred: No |
| :--- | :---: | :---: |
| **Human: Yes** | TP = 5 | FN = 0 |
| **Human: No** | FP = 1 | TN = 4 |

### 2. Cosine Similarity (`>= 0.85`) vs. Human

| | Pred: Yes | Pred: No |
| :--- | :---: | :---: |
| **Human: Yes** | TP = 5 | FN = 0 |
| **Human: No** | FP = 0 | TN = 5 |

## Per-Row Breakdown

| id | human_kept | judge (`meaning_preserved`) | `cosine_sim` | `cosine >= 0.85` |
| :--- | :---: | :---: | :---: | :---: |
| `t1_word_0.2` | no | no | 0.802 | no |
| `t1_none_0.0` | yes | yes | 0.973 | yes |
| `t1_char_0.4` | yes | yes | 0.982 | yes |
| `t4_none_0.0` | yes | yes | 0.879 | yes |
| `t2_word_0.2` | no | no | 0.671 | no |
| `t4_word_0.4` | no | no | 0.551 | no |
| `t4_char_0.2` | yes | yes | 0.913 | yes |
| `t2_char_0.4` | no | yes | 0.792 | no |
| `t3_word_0.2` | no | no | 0.381 | no |
| `t3_char_0.4` | yes | yes | 0.962 | yes |

## Conclusion

**Cosine similarity (`>= 0.85`)** agrees more with the human labels (accuracy 100.00% vs. 90.00%).
