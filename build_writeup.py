"""One-off script to generate the PDF write-up. Not part of the modular
pipeline (train/evaluate/score/explain) -- just document assembly."""
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether
)
from reportlab.lib import colors

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="H1c", parent=styles["Heading1"], spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1a202c")))
styles.add(ParagraphStyle(name="H2c", parent=styles["Heading2"], spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#2d3748")))
styles.add(ParagraphStyle(name="Bodyc", parent=styles["Normal"], fontSize=9.5, leading=13, spaceAfter=6, alignment=TA_LEFT))
styles.add(ParagraphStyle(name="Quotec", parent=styles["Normal"], fontSize=9, leading=12.5, leftIndent=14, textColor=colors.HexColor("#2d3748"), spaceAfter=6))
styles.add(ParagraphStyle(name="Small", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor("#718096")))

doc = SimpleDocTemplate("outputs/writeup.pdf", pagesize=letter,
                         topMargin=0.6*inch, bottomMargin=0.6*inch,
                         leftMargin=0.7*inch, rightMargin=0.7*inch)
story = []

def h1(t): story.append(Paragraph(t, styles["H1c"]))
def h2(t): story.append(Paragraph(t, styles["H2c"]))
def p(t): story.append(Paragraph(t, styles["Bodyc"]))
def small(t): story.append(Paragraph(t, styles["Small"]))
def sp(h=6): story.append(Spacer(1, h))
def quote(t): story.append(Paragraph(t, styles["Quotec"]))

# ---------- Title ----------
story.append(Paragraph("Claim Denial Risk Model", styles["Title"]))
small("Ensemble Health Partners &mdash; AI/ML Take-Home Assessment")
sp(10)

# ---------- Problem framing ----------
h1("1. Problem Framing")
p("A hospital's front-end review team can only manually inspect the top 25% of daily "
  "claim volume before submission. That capacity constraint, not raw accuracy, should "
  "drive how this model is built and judged. Two error types matter here, and they are "
  "not symmetric: a <b>false negative</b> (a claim that will be denied but scores low) "
  "costs the hospital the full rework cycle &mdash; investigate, correct, resubmit &mdash; with no "
  "chance to catch it early, since it never reaches a reviewer. A <b>false positive</b> "
  "(a clean claim that scores high) costs a few minutes of a reviewer's time double-checking "
  "a claim that was fine. Given that asymmetry, and the fixed 25% review capacity, the model "
  "is optimized to maximize <b>denial capture rate at the top 25% of risk scores</b> &mdash; the "
  "share of all eventual denials that show up in the slice the team can actually review &mdash; "
  "rather than overall accuracy or ROC-AUC, which would reward correctly scoring the (large) "
  "majority of clean claims that were never going to be reviewed anyway.")

# ---------- Data findings ----------
h1("2. Data Findings")
p("<b>1. Authorization gaps roughly 2.5x the denial rate.</b> Claims where prior authorization "
  "is required but not on file are denied 46.5% of the time, vs. 18.9% for claims without that "
  "gap. This single yes/no check is the strongest lever the front-end team has.")
p("<b>2. Unverified eligibility nearly doubles risk.</b> Claims where eligibility wasn't "
  "confirmed before the visit are denied 36.0% of the time, vs. a 21.6% baseline across all "
  "claims &mdash; a cheap, pre-visit check with an outsized payoff.")
p("<b>3. Inpatient and Medicaid MCO claims carry more risk than average.</b> Inpatient claims "
  "are denied 30.6% of the time (vs. 20.0% Outpatient, 18.3% Emergency), and Medicaid MCO "
  "claims are denied 30.6% of the time vs. 14.9% for Commercial payers &mdash; useful context for "
  "prioritizing staffing on the review team, even though payer/visit type alone are weaker "
  "predictors than the authorization and eligibility gaps above.")

# ---------- What was built ----------
h1("3. What Was Built")
p("<b>Features:</b> all pre-submission fields from the data dictionary, plus five engineered "
  "features that mirror how a reviewer actually thinks about a claim &mdash; an authorization gap "
  "flag, a referral gap flag, an \u201cunderdocumented\u201d flag (missing docs or unverified "
  "eligibility), a late-submission flag (&gt;30 days), and the ratio of expected payment to total "
  "billed. Categorical fields are one-hot encoded and numeric fields are standardized inside a "
  "single scikit-learn pipeline, fit once on the training split and reused unchanged for "
  "validation, test, and current claims.")
p("<b>Baselines compared:</b> Logistic Regression (class-balanced, interpretable) vs. XGBoost "
  "(shallow &mdash; max depth 3, 100 trees, L2-regularized). A deeper/less-regularized XGBoost "
  "configuration was tried first and actually <i>underperformed</i> the logistic regression "
  "baseline on validation capture rate; with only ~2,100 training rows, a less-constrained "
  "tree model overfits. After reducing depth and adding regularization, XGBoost edged out the "
  "baseline (0.544 vs. 0.485 validation capture rate at top 25%) and was selected as the final "
  "model. This flip is itself a useful finding: the extra complexity of gradient boosting was "
  "only worth it once properly constrained for this dataset's size.")
p("<b>Threshold / risk tiers:</b> <tt>predicted_denial=1</tt> uses the 75th-percentile score "
  "cutoff on the scored population, matching the review team's actual 25% capacity. "
  "<tt>risk_tier</tt> follows the same logic: High = top 25%, Medium = next 25% "
  "(50th&ndash;75th percentile), Low = bottom 50%.")

sp(4)
h2("Test Set Metrics (final XGBoost model)")

metrics_table_data = [
    ["Metric", "Value"],
    ["ROC-AUC", "0.699"],
    ["PR-AUC", "0.517"],
    ["Denial capture rate at top 25%", "45.0%"],
    ["Precision at top 25%", "46.7%"],
    ["Test base rate (actual denial %)", "26.0%"],
]
t = Table(metrics_table_data, colWidths=[3.2*inch, 1.8*inch])
t.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#2d3748")),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("FONTSIZE", (0,0), (-1,-1), 9),
    ("BOTTOMPADDING", (0,0), (-1,-1), 5),
    ("TOPPADDING", (0,0), (-1,-1), 5),
    ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e0")),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f7fafc")]),
]))
story.append(t)
sp(8)
p("Reviewing the top quarter of claims by score catches <b>45% of all claims that will "
  "actually be denied</b>, and claims flagged this way are almost twice as likely to be a real "
  "denial as a randomly chosen claim (47% precision vs. a 26% base rate).")

from reportlab.platypus import PageBreak

sp(6)
fig_table = Table(
    [[Image("outputs/figures/capture_curve_test.png", width=3.15*inch, height=2.55*inch),
      Image("outputs/figures/feature_importance.png", width=3.15*inch, height=2.6*inch)]],
    colWidths=[3.25*inch, 3.25*inch],
)
fig_table.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP")]))
story.append(fig_table)
small("Left: denial capture rate vs. review capacity (dashed line = 25% capacity). "
      "Right: global feature importance for the final model.")

story.append(PageBreak())

# ---------- LLM section ----------
h1("4. LLM Explanations")
p("Prompt template (also in <tt>src/explain.py</tt>): the model is given only the claim's "
  "real field values and its SHAP-derived top risk factors, and instructed to (1) ground every "
  "statement only in those facts, (2) use plain language, (3) give exactly one concrete "
  "recommended action, (4) explicitly acknowledge this is a risk estimate and not a certainty, "
  "and (5) stay to 2&ndash;3 sentences.")

h2("Example &mdash; high risk (CCLM-00013, 78%)")
quote("\u201cThis inpatient claim requires prior authorization, but none is on file, and the "
      "patient's eligibility was never confirmed before the visit &mdash; two of the most common "
      "reasons insurers reject claims. On top of that, the expected payment is unusually low "
      "compared to what was billed, which often signals the payer already sees this claim as a "
      "partial or problem case. Get the prior authorization on file before submitting; this is "
      "a risk estimate, not a certainty of denial.\u201d")

h2("Example &mdash; low risk (CCLM-00442, 6%), confirming sensible behavior")
quote("\u201cThis claim doesn't show the usual red flags: no prior authorization is required, "
      "the referral is already on file, eligibility was confirmed, and it was submitted just "
      "two days after the visit. There's no clear reason to hold this one for extra review, so "
      "it's fine to submit as normal. As with any estimate, this reflects a low likelihood of "
      "denial, not a guarantee.\u201d")
p("The low-risk example confirms the prompt doesn't manufacture urgency: with no meaningful "
  "risk factors to point to, it correctly reports that and recommends normal processing rather "
  "than inventing a concern.")

h2("Honest limitation")
p("This environment has no live LLM API key configured, so these explanations were generated "
  "by an LLM (Claude) working directly from the same prompt template <tt>explain.py</tt> would "
  "send to an API &mdash; not hand-edited after the fact, but also not a live HTTP round-trip. "
  "In production this prompt would run through a real API call (the code path already exists "
  "in <tt>explain.py</tt> and just needs <tt>ANTHROPIC_API_KEY</tt> set); the more substantive "
  "risk is that with only field-level SHAP factors as input, the explanations for structurally "
  "similar claims (e.g. multiple \u201cmissing prior auth\u201d claims) read quite similarly to "
  "each other, which could make analysts start pattern-matching and skimming rather than reading "
  "each one carefully.")

# ---------- What I'd improve ----------
h1("5. What I'd Improve With More Time")
p("&bull; Predict <i>which</i> denial reason is likely (multi-class, using historical "
  "<tt>denial_reason</tt> as a label), so recommended actions can be more specific than "
  "\u201ccheck prior auth\u201d across most high-risk claims.")
p("&bull; Run a proper cross-validated hyperparameter search scored directly on top-25% capture "
  "rate rather than the small manual grid used here.")
p("&bull; Build per-payer risk calibration &mdash; payer_id is under-explored relative to its "
  "likely predictive value with more historical volume per payer.")
p("&bull; Vary the LLM prompt's phrasing/action templates per denial-reason cluster so batches "
  "of similar high-risk claims don't read as repetitive to the analyst.")

doc.build(story)
print("Wrote outputs/writeup.pdf")
