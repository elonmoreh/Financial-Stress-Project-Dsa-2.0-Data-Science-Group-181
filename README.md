# Predicting Liquidity Stress in Mobile Money Customers

An end-to-end machine learning project that flags mobile-money customers likely to experience **liquidity stress within the next 30 days**, enabling proactive retention and support interventions.

---

## 1. Business problem

A mobile-money provider loses revenue and customer trust when users hit liquidity stress — they cannot fund transactions, miss repayments, or churn entirely. By the time stress is visible in the data, the customer has usually already disengaged.

The opportunity is to move from **reactive** to **proactive**: score the customer base monthly, identify who is at risk, and intervene before the shortfall occurs. Interventions are inexpensive (a top-up nudge, a soft-limit reminder, an agent check-in), so even a moderately accurate model produces positive expected value.

**Objective:** build a binary classifier that predicts `liquidity_stress_next_30d` from customer profile, activity, six months of transaction behaviour, and balance history.

---

## 2. Dataset

| Item | Detail |
|---|---|
| Unit of observation | A customer snapshot (six-month behavioural window) |
| Target | `liquidity_stress_next_30d` — 1 = stress, 0 = no stress |
| Features | ~180 columns across four groups (see below) |
| Identifier | `ID` — used for submission matching only, never as a feature |
| Column definitions | [`data/data_dictionary.csv`](data/data_dictionary.csv) |

**Feature groups:**

- **Customer profile** — `arpu`, `age`, `gender`, `region`, `smartphone`, `segment`, `earning_pattern`
- **Activity** — `x_90_d_activity_rate` (proportion of active days in the last 90)
- **Behaviour** — six months (M1 = most recent … M6 = oldest) of volume, total value, highest amount, and counterparty counts across seven transaction types: paybill, merchant payments, bank transfers in, P2P sent, P2P received, cash deposits, cash withdrawals
- **Balance** — `m1_daily_avg_bal` … `m6_daily_avg_bal`

> **Data is not committed to this repository** because it contains customer financial records. See [`data/README.md`](data/README.md) for placement instructions. The notebook expects `Train.csv` and `Test.csv` in the project root (or adjust the two `read_csv` paths).

**Known data characteristic:** the same customer profile appears across multiple snapshot rows. Rows are therefore **not fully independent**, which is why a group-aware split is listed under limitations.

---

## 3. Approach

The project follows a standard end-to-end ML workflow. Each stage is documented in the notebook with the reasoning behind it.

| Stage | What was done | Why |
|---|---|---|
| **1. Inspect** | Shape, dtypes, missingness, duplicates, infinities | Establish data quality before modelling |
| **2. Clean** | Replaced infinite values with NaN; dropped exact duplicate rows; excluded `ID` | Infinities break scaling; exact duplicates are data-entry artefacts, not signal |
| **3. EDA** | Target balance; feature distributions by class; stress rate by segment/region/earning pattern; correlation analysis | Every chart tied to a business question — where is risk concentrated, and which behaviours precede it |
| **4. Feature engineering** | Six interpretable derived features (below) | Compress six months of raw columns into stable, explainable summaries |
| **5. Preprocess** | `ColumnTransformer`: median impute + `StandardScaler` for numeric; most-frequent impute + `OneHotEncoder(handle_unknown="ignore")` for categorical | Leak-safe (fitted on train only); `handle_unknown` guards against unseen categories in test |
| **6. Model** | Logistic Regression (`class_weight="balanced"`), Random Forest, Gradient Boosting — each in a `Pipeline` | Three complexity tiers; LR for interpretability, trees for accuracy |
| **7. Validate** | Stratified 80/20 holdout **and** 5-fold stratified cross-validation | CV gives a stable estimate; holdout acts as a final check |
| **8. Evaluate** | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curves | No single metric is trustworthy on imbalanced data |
| **9. Tune** | Threshold sweep for maximum F1 | The 0.5 default is rarely the right business decision rule |
| **10. Interpret** | LR coefficients + tree feature importances | Convert model behaviour into actionable retention rules |
| **11. Predict** | Score `Test.csv`; export `outputs/submission.csv` | Deliverable |

### Engineered features

| Feature | Definition | Rationale |
|---|---|---|
| `avg_balance_6m` | Mean of M1–M6 daily balances | Overall buffer available to the customer |
| `balance_trend` | `m1_daily_avg_bal − m6_daily_avg_bal` | **Direction** of balance — draining vs. building |
| `total_withdraw_6m` | Sum of withdrawal value, M1–M6 | Scale of cash outflow |
| `total_deposit_6m` | Sum of deposit value, M1–M6 | Scale of cash inflow |
| `net_p2p_flow_6m` | P2P received − P2P sent | Whether the customer is a net receiver or net sender of funds |
| `avg_withdraw_value_6m` | `total_withdraw_6m / (withdraw count + 1)` | Size of a typical withdrawal — large withdrawals drain buffers faster |

---

## 4. Results

### Model comparison (holdout set, threshold = 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.690 | 0.283 | **0.698** | 0.403 | 0.754 |
| Random Forest | 0.860 | **0.964** | 0.067 | 0.125 | 0.821 |
| **Gradient Boosting** | **0.866** | 0.712 | 0.178 | 0.284 | **0.845** |

Cross-validation scores tracked the holdout closely, so the ranking is stable rather than a split artefact.

> **Note on Random Forest.** Its high accuracy and precision are misleading — recall of 0.067 means it caught roughly 7 in 100 stressed customers. This is the classic accuracy trap on imbalanced data and the reason ROC-AUC and recall drive model selection here.

### Selected model: Gradient Boosting, threshold tuned to 0.25

| Metric | Value |
|---|---|
| Accuracy | 0.851 |
| Precision | 0.502 |
| Recall | 0.580 |
| **F1** | **0.538** |
| **ROC-AUC** | **0.845** |

Lowering the threshold from 0.5 to 0.25 raised recall from 0.178 to 0.580 — a five-fold improvement in stressed customers caught, for a modest precision cost. The threshold is a **business lever**, not a modelling artefact: it should be set according to the relative cost of a missed customer versus a wasted intervention.

---

## 5. Key insights

1. **Balance trend outperforms balance level.** `balance_trend` was the most important tree feature by a clear margin (0.034 vs. 0.020 for the next feature). A customer draining their balance is at risk even while still holding a healthy amount — and the trend is observable weeks ahead of the shortfall. This is the most actionable finding in the project.

2. **Inflows matter more than outflows.** Grouping top-20 importances by theme, the balance block contributes ≈ 0.153, the deposit block ≈ 0.080, and the withdrawal block ≈ 0.020. Money coming in — and the buffer it builds — carries more predictive weight than money going out.

3. **Correlated features split their importance.** Each individual monthly balance scores only 0.014–0.020, yet collectively they form the largest block. The same multicollinearity causes sign flips in the Logistic Regression coefficients across months. Aggregated features (`avg_balance_6m`, `balance_trend`) are more stable and more explainable for this reason.

4. **Segment is a useful coarse filter.** HVC shows the strongest protective coefficient (−0.92) in the Logistic Regression model; LVC (+0.37) and MVC (+0.32) sit on the risk side. Useful for prioritising the retention queue before model scores are applied.

5. **Threshold choice matters as much as model choice.** The same Gradient Boosting model went from F1 = 0.284 to F1 = 0.538 purely by changing the decision threshold. Deployment decisions on this problem should be threshold-aware.

6. **Interpretability has a cost, but a small one.** Logistic Regression achieved the best recall of the three models and is far easier to explain to stakeholders. Gradient Boosting's edge was on ROC-AUC (0.845 vs. 0.754). If per-customer explanations are required, LR is a defensible alternative.

---

## 6. Recommendations

1. **Pilot before full deployment.** Score a few thousand customers, route the highest-risk decile to the retention team, and compare retention against a held-out control group. The model has been validated on historical data, not in a live intervention.
2. **Lead with balance trend.** A `balance_trend`-triggered nudge (e.g. when the 30-day trend drops below a threshold) is cheap, explainable, and does not require the full model to go live first.
3. **Prioritise by segment × risk score.** Focus first on high-value customers in high-risk segments — the highest expected-value interventions.
4. **Set the threshold explicitly with stakeholders.** Convert the precision/recall trade-off into a monetary one: cost of a missed customer vs. cost of a wasted contact.
5. **Monitor and retrain.** Track recall and score calibration monthly; retrain when the observed stress rate drifts materially.

---

## 7. Limitations

- **Snapshot duplication.** Multiple rows share the same customer profile, so a random split can leak information between train and validation. A `GroupKFold` split keyed on the profile columns would give a stricter, more honest estimate. Results here should be read as **optimistic**.
- **Random, not temporal, split.** Because snapshots are anonymised, we split at random. A time-based split (train on older months, validate on the most recent) would better mirror real deployment.
- **Threshold tuned on the holdout set.** This slightly overstates expected F1. Nested CV or a dedicated calibration set would be more rigorous.
- **No probability calibration.** Tree-based probabilities are not calibrated, so the 0–1 scores are reliable for *ranking* but not as literal risk probabilities. Platt scaling or isotonic regression would fix this if calibrated probabilities are needed.
- **Correlation, not causation.** Feature importances describe association. Draining a balance does not *cause* stress; both may follow from an underlying income shock.

---

**Outputs produced:**
- `outputs/submission.csv` — `ID`, predicted probability, and binary label
- Figures in `outputs/figures/`

**Random seed:** `42` (set in the setup cell for reproducibility).

---

## 8. Repository contents

| Path | Description |
|---|---|
| `notebooks/liquidity_stress_prediction.ipynb` | Full analysis and modelling, documented end to end |
| `data/data_dictionary.csv` | Column definitions and feature-group mapping |
| `data/README.md` | How to obtain and place the dataset |
| `outputs/submission.csv` | Final test-set predictions |
| `outputs/figures/` | Exported EDA, ROC, and importance charts |
| `requirements.txt` | Python dependencies |
| `docs/approach.md` | One-page written summary of approach and findings |

---

## 9. Tech stack

`Python 3.10+` · `pandas` · `NumPy` · `scikit-learn` · `matplotlib` · `seaborn` · `Jupyter`

---

## 10. Authors

**Victor Ola (ElonMoreh) and Prosper Joshua (saintnoble)**
