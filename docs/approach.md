# Approach & Decision Log

## The problem

Predict which mobile-money customers will experience liquidity stress in the next 30 days, so retention teams can intervene *before* the customer runs short of money rather than after.

The business case rests on asymmetry: a missed at-risk customer typically costs a full customer relationship, whereas a wasted intervention costs a nudge. The model is tuned with that asymmetry in mind.
---

## Why this framing

Two alternative framings were considered and rejected:

- **Predicting churn directly.** Rejected because churn labels are typically noisy (a customer who stops transacting may have moved, died, or switched networks), while liquidity stress is a measurable financial event. Predicting the *precursor* — stress — gives an earlier, cleaner intervention point.
- **Predicting next-month balance.** Rejected because it is a regression problem whose output ("your balance will be £X") is harder to translate into an action than a binary flag ("this customer needs a check-in").

The binary classification framing maps directly onto an operational workflow: score the base monthly, route the top-decile to the retention team.

---

## Modelling decisions

### Why these features

The dataset provides ~180 raw columns covering six months × seven transaction types × four statistics. Feeding all of them to a model is easy but produces three problems: multicollinearity (six monthly balances carry largely redundant information), poor interpretability, and instability under retraining.

Six **aggregated features** were engineered to compress the raw columns into stable, explainable summaries:

| Feature | Represents |
|---|---|
| `avg_balance_6m` | Overall buffer |
| `balance_trend` | Direction — draining vs. building |
| `total_withdraw_6m` | Cash outflow scale |
| `total_deposit_6m` | Cash inflow scale |
| `net_p2p_flow_6m` | Whether the customer is a net fund receiver or sender |
| `avg_withdraw_value_6m` | Typical withdrawal size |

Raw monthly columns were **retained** alongside these. The tree model can still exploit month-level detail where useful; the aggregated features give the model stable anchors and give the analyst a clean story.

### Why these models

Three tiers of increasing complexity, each chosen for a specific purpose:

- **Logistic Regression** (`class_weight="balanced"`) — the interpretable baseline. Coefficients give a per-feature direction and magnitude that a non-technical stakeholder can follow. `class_weight="balanced"` compensates for the imbalanced target.
- **Random Forest** — a robust non-linear baseline; captures interactions the linear model cannot.
- **Gradient Boosting** — the expected best performer on tabular data; included as the accuracy ceiling.

All three were wrapped in an identical `Pipeline` with the same preprocessor, so differences in performance reflect the models, not preprocessing inconsistencies.

### Why this preprocessing

`ColumnTransformer` with:
- **Numeric:** median imputation (robust to outliers) → `StandardScaler` (matters for Logistic Regression, harmless for tree models).
- **Categorical:** most-frequent imputation → `OneHotEncoder(handle_unknown="ignore")`. The `handle_unknown` guard is essential — the test set contains categories that may not appear in train, and a naïve one-hot encoder would crash on them.

The preprocessor was fit **only on the training split** and reused unchanged on validation and test. No target leakage.

### Why both cross-validation and a holdout

Cross-validation (5-fold, stratified) gives a stable estimate of generalisation. The 80/20 holdout acts as a final, independent check. Reporting both means the result is not dependent on a lucky split — the CV and holdout scores tracked closely for all three models, which increases confidence in the ranking.

### Why threshold tuning

On imbalanced data, the default 0.5 threshold is rarely correct. It assumes equal cost of false positives and false negatives, which is false here. Sweeping thresholds on the validation set and selecting by F1 is a defensible, simple compromise; in a real deployment, the threshold should be set by an explicit cost matrix agreed with stakeholders.

The effect was large: Gradient Boosting at 0.5 had F1 = 0.284; at 0.25, F1 = 0.538. The model did not change — only the decision rule did.

---

## What we found

1. **The target is imbalanced** — and this matters. Random Forest's 86% accuracy hides a recall of 6.7%. Accuracy is not a usable metric on this problem; ROC-AUC and recall are.

2. **Balance *trend* beats balance *level*.** `balance_trend` was the single most important tree feature (0.034, 1.7× the next), and a rising balance is associated with lower stress in the Logistic Regression view. A draining balance is an earlier and stronger signal than a low balance.

3. **Inflows matter more than outflows.** Grouped by theme, balance (~0.153) and deposit (~0.080) importances dominate withdrawals (~0.020).

4. **Multicollinearity splits importance.** Each monthly balance scores only 0.014–0.020 individually, yet together they form the largest block. The same redundancy flips coefficient signs across months in the Logistic Regression view — which is exactly why aggregated features exist.

5. **Segment is a useful coarse filter.** HVC is the strongest protective factor in the LR model; LVC/MVC sit on the risk side. Cheap to use as a pre-score filter.

6. **Gradient Boosting won on AUC (0.845), but Logistic Regression won on recall (0.698) and interpretability.** If explanations are required per customer, LR is defensible.

---

## Recommendations

1. **Pilot before deploying.** Score a few thousand customers, route the top-risk decile to retention, measure retention against a control group. The model is validated on historical data, not in a live intervention.
2. **Lead with `balance_trend`.** A trend-triggered nudge is cheap, explainable, and does not require the full model to go live first.
3. **Prioritise segment × risk score.** Focus on high-value customers in high-risk segments — the highest expected-value interventions.
4. **Agree the threshold with stakeholders explicitly.** Convert the precision/recall trade-off into monetary terms: cost of a missed customer vs. cost of a wasted contact.
5. **Monitor and retrain.** Track recall and calibration monthly. Retrain when observed stress rate drifts.

---

## What would I have done with more time

- **Group-aware cross-validation.** Snapshots from the same customer share profile features, so a random split may leak information. `GroupKFold` keyed on the profile would give a stricter estimate and is likely to reduce the reported metrics — which would be the honest number.
- **Temporal split.** Train on older months, validate on the most recent, to mirror the deployment scenario.
- **Probability calibration.** Platt scaling or isotonic regression so scores read as literal risk probabilities.
- **Cost-sensitive threshold selection.** Replace F1-based tuning with an explicit cost matrix.
- **Sparse feature selection.** With ~180 raw columns, a `SelectKBest` or L1-regularised pass might drop noisy features without hurting performance.
- **Fairness check.** Confirm that the model does not systematically over-flag particular regions or segments for reasons unrelated to actual stress.

---

## Limitations to state up front

- **Historical, not causal.** The model describes associations in past data. It has not been tested in deployment.
- **Snapshot non-independence.** Multiple rows per customer mean the random-split metrics are likely optimistic.
- **No live test.** All results are from a historical holdout.
- **Moderate performance.** F1 = 0.538 is meaningful lift over baseline but not a solved problem — this is a *useful* model, not an *accurate oracle*.
