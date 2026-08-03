# Claim Denial Risk Model

Predicts whether a hospital claim will be denied before it's submitted, so a
front-end review team -- which can only manually check the top 25% of daily
volume -- knows which claims to look at first.

## Repository layout

```
data/                          claims_history.csv, current_claims.csv
src/
  data_preprocessing.py        loading, feature engineering, train/val/test split
  train.py                     trains logreg + xgboost, selects best, saves model.pkl
  evaluate.py                  metrics + plots (PR/ROC/capture curves, feature importance)
  score.py                     scores current_claims.csv -> predictions_current_claims.csv
  explain.py                   LLM prompt template + explanation generation for top-10
outputs/
  model.pkl                    trained pipeline (preprocessing + model)
  metrics.json                 validation + test metrics
  predictions_current_claims.csv   final deliverable
  manual_explanations.json     see "LLM explanations" section below
  figures/                     PR curve, ROC curve, capture-rate curve, score
                                distribution, feature importance
requirements.txt
README.md
```

## How to run

```bash
pip install -r requirements.txt

python src/train.py --data_path data/claims_history.csv --model both --seed 42
python src/evaluate.py --model_path outputs/model.pkl --data_path data/claims_history.csv --split test
python src/score.py --model_path outputs/model.pkl --data_path data/current_claims.csv \
    --output_path outputs/predictions_current_claims.csv
python src/explain.py --predictions_path outputs/predictions_current_claims.csv \
    --claims_path data/current_claims.csv --top_n 10
```

`train.py --model both` trains both candidates, evaluates each on validation,
and keeps the one with the better top-25% denial capture rate (see below). It
then refits that model on train+validation and reports final numbers on the
held-out test split.

## Approach

**Problem framing.** The review team has a fixed capacity: they can look at
25% of claims. So the question isn't "is this classifier accurate overall,"
it's "if we rank all claims by risk and review the top quarter, how many of
the claims that would actually be denied did we catch?" That number --
**denial capture rate at top 25%** -- is the primary metric used for model
selection, and PR-AUC (not ROC-AUC) is the secondary metric, since the
positive class (denials, ~20-26% base rate) is the minority and PR-AUC is
more sensitive to how well the model ranks it.

**Features.** All pre-submission fields from the data dictionary, plus five
engineered features that mirror how a reviewer actually thinks about a claim:
`auth_gap` (authorization required but not on file), `referral_gap` (same
idea for referrals), `underdocumented` (missing docs or unverified
eligibility), `late_submission` (>30 days to submit), and `payment_ratio`
(expected payment / total billed). Categoricals (`payer_id`, `payer_type`,
`visit_type`) are one-hot encoded; numeric/binary features are standardized.
Preprocessing is fit once on train and reused everywhere else, avoiding
train/serve skew.

**Models compared.** Logistic Regression (interpretable baseline, class-
balanced) vs. XGBoost (shallow: max_depth=3, 100 trees, regularized -- kept
simple deliberately, since ~2,100 training rows is a small dataset and a
deeper/less-regularized model overfit train and underperformed the baseline
on validation during tuning). XGBoost won on validation capture rate (0.544
vs. 0.485) and was selected as the final model.

**Thresholds.** `predicted_denial=1` uses the 75th-percentile score cutoff
computed on the scored population (`current_claims.csv`) -- i.e., the top
25% by risk, matching the review team's actual capacity. `risk_tier` uses
the same population: **High** = top 25%, **Medium** = next 25% (50th-75th
percentile), **Low** = bottom 50%.

## Results (test set, final XGBoost model)

| Metric | Value |
|---|---|
| ROC-AUC | 0.699 |
| PR-AUC | 0.517 |
| Denial capture rate at top 25% | 45.0% |
| Precision at top 25% | 46.7% |
| Test base rate (actual denial %) | 26.0% |

Reading the headline number: reviewing the top quarter of claims by risk
score catches **45% of all claims that will actually be denied**, at a
precision of 47% (vs. a 26% base rate) -- meaning claims flagged for review
are almost twice as likely to be a real denial as a randomly picked claim.
See `outputs/figures/capture_curve_test.png` for capture rate at every review
capacity from 5% to 100%, and `feature_importance.png` for global drivers
(authorization gaps, documentation/eligibility gaps, and payment ratio
dominate).

## Per-claim risk factors

`score.py` uses SHAP (TreeExplainer) to attribute each claim's score to
individual features, filtering out contributions too small to be a real
"reason" (a common false-signal in one-hot categorical features the model
has seen little of). This feeds the `top_risk_factors` column and grounds
the LLM explanations below.

## LLM explanations

`explain.py` contains the exact prompt template used (see the file) --
it's given only the claim's real field values and the model's SHAP-derived
risk factors, and is explicitly instructed not to invent facts, to write in
plain language, to give exactly one recommended action, to acknowledge this
is a risk estimate rather than a certainty, and to stay to 2-3 sentences.

This environment doesn't have `ANTHROPIC_API_KEY` configured, so `explain.py`
falls back to `outputs/manual_explanations.json`. Those explanations were
written by Claude (an LLM) directly against the same prompt template and
constraints the script would send to the API -- not hand-edited copy, but
the same generation step done inline rather than through an HTTP call. Set
`ANTHROPIC_API_KEY` (or swap `call_llm()` for OpenAI/Gemini) to make
`explain.py` call a live API instead; the prompt and logic don't change.

Example (high risk, CCLM-00013, 78%):
> This inpatient claim requires prior authorization, but none is on file,
> and the patient's eligibility was never confirmed before the visit -- two
> of the most common reasons insurers reject claims. On top of that, the
> expected payment is unusually low compared to what was billed, which often
> signals the payer already sees this claim as a partial or problem case.
> Get the prior authorization on file before submitting; this is a risk
> estimate, not a certainty of denial.

Example (low risk, CCLM-00442, 6%) -- shown to confirm the prompt behaves
sensibly and doesn't manufacture urgency where there isn't any:
> This claim doesn't show the usual red flags: no prior authorization is
> required, the referral is already on file, eligibility was confirmed, and
> it was submitted just two days after the visit. There's no clear reason to
> hold this one for extra review, so it's fine to submit as normal. As with
> any estimate, this reflects a low likelihood of denial, not a guarantee.

## Limitations / what I'd improve with more time

- The dataset is small (2,122 training rows) and synthetic; capture rate
  (45%) leaves more than half of denials outside the reviewable top quarter.
  With more data I'd expect a bigger gain from XGBoost over the linear
  baseline than we see here.
- `denial_reason` was used only for post-hoc error analysis, never as a
  feature (correctly, since it doesn't exist pre-submission) -- but it would
  be worth building a secondary multi-class model to predict *which* reason
  a claim is likely to be denied for, so the recommended action can be more
  specific than "check prior auth" across the board.
- No hyperparameter search beyond a small manual grid; a proper CV-based
  search (with the top-25% capture rate as the scoring function) would
  likely close some of the gap.
- Payer-specific behavior (`payer_id`) is under-explored; with more history
  per payer, per-payer risk calibration could improve precision at the
  claim level.
