# Telecom Churn Prediction — Who Leaves, and What To Do About It

Churn prediction and a retention business case for an anonymous telecom provider ("Company A"). Built as the final assignment for Omnicamp Course 170 (GCI World 2026).

## The business problem

Company A has 100,000 customers and limited in-house analytics. About half of them leave. The question: who is about to churn, why, and what should the company do about it — with numbers, not hunches.

## Data

- `telecom/Client.csv.gz` — 100,000 customers × 50 columns (demographics, handset, plan)
- `telecom/Record.csv.gz` — 100,000 × 51 columns (usage, revenue, calls)
- Joined 1:1 on `Customer_ID` — zero rows lost. Target: churned 31–60 days after the observation date.
- **Churn rate: 49.56%** (49,562 / 100,000). Almost perfectly balanced.

## What the data says

- **Cheap handset → churns.** 57.5% churn at handset price ≤ $30, vs 36.0% at $200+.
- **The 12-month cliff.** Churn peaks at 61.9% for customers at 11–12 months tenure — a contract-expiry spike.
- **The ~300-day step.** Churn jumps from 37.4% (handset age 189–300 days) to 59.5% (301–395 days).
- **Low and falling usage predicts churn.** Low minutes, low monthly charge, and falling usage all point the same way.
- **The counterintuitive one:** dropped calls and care calls look *inversely* related to churn in raw counts — because they proxy usage volume. Light users have zero dropped calls and are the ones who leave. Rates per call/minute, not raw counts, are the honest signal.

![Churn by tenure](charts/churn_by_tenure.png)
![Churn by handset price](charts/churn_by_handset_price.png)

## Model

Soft-voting ensemble (XGBoost + LightGBM + HistGradientBoosting) on 58 engineered features: usage rates per call/minute, usage trends, tenure × equipment interactions, and missingness indicators. Stratified 80/20 split (seed 42). No leakage, no test-set tuning.

| Model | Test ROC-AUC |
|---|---|
| Logistic regression | 0.669 |
| HistGradientBoosting | 0.699 |
| XGBoost | 0.701 |
| LightGBM | 0.701 |
| **Ensemble (winner)** | **0.704** |

Out-of-fold AUC 0.707. The top-risk decile captures **16.4%** of all churners (lift 1.64×) at **81.5%** precision.

![ROC curves](charts/roc_curves.png)
![Feature importance](charts/feature_importance.png)

**Honest note:** 0.70 is the data's ceiling, not a modelling failure. The strongest single correlation with churn in the whole dataset is 0.11, every model family plateaus at 0.67–0.71, and the published best on this same dataset (the Neslin et al. 2006 churn-modelling tournament data) is ~0.70–0.75.

## The business case

- **Revenue at risk: $2.89M/month (~$34.6M/year)** — the ceiling if every churner left.
- **Proposal:** target the top-risk decile, timed to month 9–10 of tenure and handset age ~250–300 days, with offers matched to the driver (handset upgrade for cheap-phone customers, a retention offer at the contract cliff). Pilot it as an experiment.
- **If the pilot saved 20% of the top-decile churners: ~$1.14M/year** (10% ≈ $0.57M, 30% ≈ $1.71M).

## How to run

```bash
pip install pandas scikit-learn xgboost lightgbm matplotlib jupyter
jupyter notebook telecom-churn-analysis.ipynb
```

The notebook runs end-to-end from `telecom/Client.csv.gz` and `telecom/Record.csv.gz` (relative paths). pandas reads `.gz` files directly, so no unzipping is needed. The data is gzipped (29 MB → 7.7 MB, 18 MB → 5.5 MB) so the repo stays under GitHub's 25 MB web-upload limit.

## Repo

- `telecom-churn-analysis.ipynb` — full analysis: EDA, feature engineering, modelling, business case
- `slides.pdf` — the 14-slide executive deck
- `telecom/` — the data
- `charts/` — key charts
- `references.md` — sources

## References

This dataset is the one used in the Neslin et al. (2006) churn-modelling tournament (Journal of Marketing Research, 43(2), 204–211). Full source list in `references.md`.
