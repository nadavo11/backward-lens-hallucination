# Data Splits

## How splits were created

All 486 samples from `facts.csv` have pre-computed KL features stored in `cached_features.json`.
The combined feature array (388 original-train + 98 original-val = 486 total) was randomly permuted
using `numpy.random.default_rng(seed).permutation(486)` and split 70/15/15:

- **Train**: first 340 indices (70%)
- **Val**: next 72 indices (15%) — used only for threshold selection
- **Test**: last 74 indices (15%) — held out for final evaluation

## Files

| File | Seed | N_train | N_val | N_test |
|---|---|---|---|---|
| `split_v1_seed42.json`  | 42  | 340 | 72 | 74 |
| `split_v1_seed123.json` | 123 | 340 | 72 | 74 |
| `split_v1_seed777.json` | 777 | 340 | 72 | 74 |

## JSON schema

```json
{
  "seed": 42,
  "n_total": 486,
  "train_frac": 0.6996,
  "val_frac": 0.1481,
  "test_frac": 0.1523,
  "n_train": 340,
  "n_val": 72,
  "n_test": 74,
  "train_indices": [...],
  "val_indices": [...],
  "test_indices": [...]
}
```

## No-leakage guarantee

`run_experiment.py:check_no_leakage()` asserts disjointness of all three index sets before training.
