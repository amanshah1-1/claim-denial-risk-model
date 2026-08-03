"""
explain.py
----------
Generates short, plain-English, analyst-facing explanations for the top-N
highest-risk claims using an LLM.

Design
------
Each explanation is grounded ONLY in:
  (a) the claim's actual field values (from current_claims.csv), and
  (b) the model's top risk factors for that claim (from score.py / SHAP)

The prompt explicitly forbids inventing facts, requires plain language, one
concrete recommended action, an acknowledgement that this is a risk estimate
(not a certainty), and a 2-3 sentence length cap.

API access
----------
This will call the Anthropic API if ANTHROPIC_API_KEY is set (swap in
OpenAI/Gemini by changing `call_llm`). If no key is present, it falls back to
`outputs/manual_explanations.json` -- explanations written by an LLM (Claude)
directly against the exact prompt template below, following the assessment's
guidance to include manually drafted example outputs when API access isn't
available. See README for details.

Usage:
    python src/explain.py --predictions_path outputs/predictions_current_claims.csv \
        --claims_path data/current_claims.csv --top_n 10
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

PROMPT_TEMPLATE = """You are helping a hospital's claims review analyst decide whether to \
double check a claim before it is submitted to an insurer. You will be given the claim's \
field values and the top statistical risk factors identified by a predicting model. \
Write a short explanation the analyst can read and act on in seconds.

Claim facts:
{claim_facts}

Model output:
- Predicted denial probability: {denial_probability:.0%}
- Top risk factors identified by the model: {top_risk_factors}

Write the explanation with these rules:
- Ground every statement ONLY in the claim facts and risk factors given above. Do not invent \
or assume any fact not listed.
- Plain, everyday language -- no billing/insurance jargon the analyst would have to look up.
- Exactly 2-3 sentences.
- Include exactly ONE specific, concrete recommended action (e.g. "obtain prior authorization \
before submitting" or "confirm the referral is on file").
- Explicitly acknowledge this is a risk estimate, not a certainty of denial.
- Do not use the words "probability" or "model" -- write for a human, not a data scientist.

Explanation:"""


def format_claim_facts(claim_row: pd.Series) -> str:
    """Turn the raw claim record into a short bullet list an LLM (or a human)
    can read directly -- this is the ONLY source of ground truth passed in."""
    lines = [
        f"- Payer: {claim_row['payer_id']} ({claim_row['payer_type']})",
        f"- Visit type: {claim_row['visit_type']}",
        f"- Total billed: ${claim_row['total_billed']:,.2f}, "
        f"expected payment: ${claim_row['expected_payment']:,.2f}",
        f"- Prior authorization required: {'Yes' if claim_row['prior_auth_required'] else 'No'}"
        f", on file: {'Yes' if claim_row['has_prior_auth'] else 'No'}",
        f"- Referral required: {'Yes' if claim_row['referral_required'] else 'No'}"
        f", on file: {'Yes' if claim_row['referral_present'] else 'No'}",
        f"- In network: {'Yes' if claim_row['is_in_network'] else 'No'}",
        f"- Days between service and submission: {int(claim_row['days_to_submit'])}",
        f"- Documentation flagged as missing: {'Yes' if claim_row['missing_documentation_flag'] else 'No'}",
        f"- Eligibility verified beforehand: {'Yes' if claim_row['eligibility_verified'] else 'No'}",
    ]
    return "\n".join(lines)


def build_prompt(claim_row: pd.Series, denial_probability: float, top_risk_factors: str) -> str:
    return PROMPT_TEMPLATE.format(
        claim_facts=format_claim_facts(claim_row),
        denial_probability=denial_probability,
        top_risk_factors=top_risk_factors,
    )


def call_llm(prompt: str) -> str | None:
    """Calls the Anthropic API if a key is configured. Returns None (caller
    should fall back) if no key is present or the call fails."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()
    except Exception as e:  # noqa: BLE001
        print(f"LLM call failed, falling back to manual explanations: {e}")
        return None


def load_manual_fallback() -> dict:
    path = os.path.join(os.path.dirname(__file__), "..", "outputs", "manual_explanations.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Generate LLM explanations for top-risk claims")
    parser.add_argument("--predictions_path", default="outputs/predictions_current_claims.csv")
    parser.add_argument("--claims_path", default="data/current_claims.csv")
    parser.add_argument("--top_n", type=int, default=10)
    args = parser.parse_args()

    preds = pd.read_csv(args.predictions_path)
    claims = pd.read_csv(args.claims_path)
    merged = preds.merge(claims, on="claim_id", how="left")

    manual_fallback = load_manual_fallback()
    using_manual = os.environ.get("ANTHROPIC_API_KEY") is None
    if using_manual:
        print("No ANTHROPIC_API_KEY found -- using manually drafted / pre-generated "
              "explanations from outputs/manual_explanations.json (see README).")

    explanations = {}
    for i, row in merged.head(args.top_n).iterrows():
        prompt = build_prompt(row, row["denial_probability"], row["top_risk_factors"])
        result = call_llm(prompt)
        if result is None:
            result = manual_fallback.get(
                row["claim_id"],
                "[No explanation available -- set ANTHROPIC_API_KEY or add an entry to "
                "outputs/manual_explanations.json]",
            )
        explanations[row["claim_id"]] = result
        print(f"\n{row['claim_id']} (risk={row['denial_probability']:.0%}):\n{result}")

    preds["explanation"] = preds["claim_id"].map(explanations).fillna(preds["explanation"])
    preds.to_csv(args.predictions_path, index=False)
    print(f"\nUpdated {args.predictions_path} with explanations for top {args.top_n} claims.")


if __name__ == "__main__":
    main()
