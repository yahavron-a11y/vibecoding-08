# A/B Paired Permutation Test (Version A vs. Version B)

- **Paired observations**: n = 20 (`(text, noise, level)` pairs)
- **Null hypothesis ($H_0$)**: Version B is not better than Version A ($\mu_{B - A} \le 0$).
- **Test**: One-sided paired permutation test (10,000 random sign flips, `seed=0`).

## Results

| Metric | Mean A | Mean B | Mean Diff (B − A) | SD Diff | One-sided p | Effect Size (d = mean/sd) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `judge_score` | 2.8500 | 2.7000 | -0.1500 | 0.3663 | 1.0000 | -0.4094 |
| `cosine_sim` | 0.7801 | 0.7797 | -0.0004 | 0.0266 | 0.5212 | -0.0133 |

## Conclusion

Because p >= 0.05 on both judge_score (p = 1.0000) and cosine_sim (p = 0.5212), we fail to reject H0: an improvement of Version B over Version A was not statistically proven.
