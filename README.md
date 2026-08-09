# OctWave 3.0 — Credit Card Fraud Detection

Solution for the OctWave 3.0 credit card fraud detection challenge: a binary classifier that
separates fraudulent from legitimate transactions on a simulated dataset of 10,000 records.

**Result: F1 = 1.0000** (out-of-fold, 5-fold stratified CV × 3 seeds), reproduced independently by
three model families and by an interpretable six-condition rule.

---

## The finding

Fraud in this dataset is not driven by any single feature. It's driven by **how many risk conditions
fire simultaneously**.

Taken one at a time, every feature looks weak — the strongest single condition still only reaches an
11% fraud rate against a 1.5% base rate:

| Condition | Rows | Fraud rate inside | Fraud rate outside |
|---|---:|---:|---:|
| `transaction_hour < 4` | 1,323 | 7.1% | 0.40% |
| `device_trust_score < 40` | 1,538 | 6.4% | 0.36% |
| `velocity_last_24h >= 5` | 441 | 11.1% | 0.95% |
| `amount > 900` | 42 | 14.3% | 1.45% |
| `foreign_transaction == 1` | 788 | 8.1% | 0.79% |
| `location_mismatch == 1` | 680 | 8.2% | 0.89% |

Count them instead, and the separation is total:

| `risk_score` | Transactions | Fraud rate |
|---:|---:|---:|
| 0 | 4,212 | 0.0% |
| 1 | 2,889 | 0.0% |
| 2 | 778 | 0.0% |
| **3** | **117** | **100.0%** |
| **4** | **4** | **100.0%** |

```python
risk_score = (transaction_hour < 4)
           + (device_trust_score < 40)
           + (velocity_last_24h >= 5)
           + (amount > 900)
           + foreign_transaction
           + location_mismatch

is_fraud = 1 if risk_score >= 3 else 0
```

This reproduces **all 8,000 training labels with zero errors**.

`merchant_category` (fraud rate 0.96%–2.14% across categories) and `cardholder_age` (1.40%–1.57%
across quartiles) carry no usable signal.

---

## Why the perfect score is real

A perfect F1 normally means a leak or a bug. Four checks say otherwise here.

**1. Learning curve.** Overfitting looks like a high train score and a low holdout score. The opposite
happens — a tiny training sample generalizes perfectly:

| Rows trained on | Frauds seen | F1 on held-out rows |
|---:|---:|---:|
| 200 | 3 | 0.074 |
| 400 | 6 | 0.775 |
| 800 | 12 | **1.0000** (on 7,200 rows) |
| 3,200 | 48 | **1.0000** (on 4,800 rows) |
| 6,400 | 97 | **1.0000** (on 1,600 rows) |

Twelve fraud examples suffice to classify 7,200 unseen transactions perfectly. Memorization cannot do
that; a simple underlying rule can.

**2. Every threshold is uniquely pinned.** Perturbing any cutoff in either direction introduces
errors on the training set:

| Cutoff | Errors at alternatives |
|---|---|
| `transaction_hour < 4` | `<2`: 33 · `<3`: 16 · **`<4`: 0** · `<5`: 11 · `<6`: 29 |
| `device_trust_score < 40` | `<38`: 14 · `<39`: 6 · **`<40`: 0** · `<41`: 4 · `<42`: 10 |
| `velocity_last_24h >= 5` | `>=3`: 168 · `>=4`: 49 · **`>=5`: 0** · `>=6`: 33 · `>=7`: 43 |
| `risk_score >= 3` | `>=2`: 778 · **`>=3`: 0** · `>=4`: 117 |

Sharp walls on both sides of each value. A fitted artifact wouldn't behave this way.

**3. Train and test come from the same generator.** Risk-score distributions match (chi-square
p = 0.19), and every feature mean aligns. The model flags 30 of 2,000 test transactions — 1.50%,
against a 1.51% training base rate.

**4. The one genuine ambiguity has zero test exposure.** `amount > 900` is the only cutoff the
training data doesn't pin exactly; it's constrained to the open interval (899.81, 950.41). No test
row falls in that gap in a position where it would flip a label.

The dataset is described by the organizers as simulated, which is consistent with all of the above:
somebody wrote this rule to generate the labels, and it's recoverable from the data.

---

## Repository layout

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── train.csv               # 8,000 rows, 121 fraud (1.51%)
│   ├── test.csv                # 2,000 rows
│   └── sample_submission.csv
├── notebooks/
│   └── octwave_fraud_detection.ipynb
└── submission.csv              # 2,000 rows, 30 flagged (1.50%)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.10+.

## Usage

Place `train.csv`, `test.csv`, and `sample_submission.csv` under `data/`, then run the notebook
end to end:

```bash
jupyter lab notebooks/octwave_fraud_detection.ipynb
```

Or headless:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/octwave_fraud_detection.ipynb
```

Either path writes `submission.csv` to the working directory. The notebook locates the CSVs
automatically by searching `.`, `data/`, `/kaggle/input`, and `/mnt/data` — override `DATA_DIR` in
section 2 if your files live elsewhere.

Runtime is roughly two minutes on a laptop CPU (45 model fits: 3 algorithms × 5 folds × 3 seeds).

---

## Method

**Features.** Seven raw columns, `merchant_category` ordinal-encoded, four engineered binary flags,
the `risk_score` aggregate, and smooth transforms (`log_amount`, `trust_deficit`, cyclical hour
encoding). The raw columns are deliberately retained alongside the flags so the models can compensate
if a hand-read boundary is slightly off.

**Models.** LightGBM, XGBoost, and Random Forest, probability-averaged into an ensemble. Boosted
models use a damped `scale_pos_weight` (6.5 rather than the raw 65.1, which over-corrects and floods
the predictions with false positives).

**Validation.** 5-fold stratified CV repeated over 3 seeds. With only 121 positives, a single split
leaves ~24 fraud cases per validation fold, and one unlucky partition can swing F1 by several points.

**Threshold tuning.** F1 is scored on hard labels, so the decision cutoff is a model parameter, not a
default. It's swept on out-of-fold predictions and the winner is reused on test. At a 1.5% base rate,
0.5 is almost never F1-optimal.

**Cross-check.** The fitted ensemble is compared against the interpretable rule before submission.
They agree on all 2,000 test rows.

### Out-of-fold results

| Model | OOF F1 | PR-AUC | Threshold | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| LightGBM | 1.0000 | 1.0000 | 1.000 | 1.0000 | 1.0000 |
| XGBoost | 1.0000 | 1.0000 | 0.992 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 0.645 | 1.0000 | 1.0000 |
| **Ensemble** | **1.0000** | — | 0.879 | 1.0000 | 1.0000 |
| Rule (`risk_score >= 3`) | 1.0000 | — | — | 1.0000 | 1.0000 |

### Baselines, for context

| Approach | OOF F1 |
|---|---:|
| XGBoost, raw features, threshold 0.5 | 0.9614 |
| LightGBM, raw features + `scale_pos_weight`, tuned threshold | 0.9750 |
| XGBoost, raw features, tuned threshold | 0.9876 |
| **This solution** | **1.0000** |

Two things are worth reading off that table. Threshold tuning alone is worth ~0.026 F1 — the single
highest-leverage move on an imbalanced F1 metric. And the remaining gap to a perfect score is about
one misclassified row out of 2,000, which is what the feature engineering buys.

---

## Limitations

- **The cutoffs are read off the training data.** They're tightly constrained (see above), but
  `AMOUNT_CUT` is inferred rather than observed. If a private leaderboard split contains boundary
  cases the training data doesn't pin down, that's where errors would appear first.
- **A perfect CV score does not imply a unique leaderboard win.** A competent baseline reaches 0.9876
  without any of this analysis, so a cluster at or near 1.0 is likely.
- **The findings are specific to this simulated dataset.** The recovered rule is an artifact of how
  the data was generated and should not be read as a claim about real-world fraud patterns. Genuine
  transaction data carries label noise, concept drift, and adversarial adaptation, none of which are
  present here.

## What transfers

The generalizable move is in the EDA, not the modeling. The raw features were individually weak, and
a linear model on them would have looked mediocre — which is exactly the situation where it's
tempting to reach for a bigger model. The predictive object was the *count* of co-occurring risk
conditions. Plotting fraud rate against that count, rather than against each feature separately, is
what surfaced the structure.
