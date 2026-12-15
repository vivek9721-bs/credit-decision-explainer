"""Stage 3: turn reason codes into a rejection letter a customer can understand.

RBI's Fair Practices Code asks lenders to tell a rejected applicant, in writing, the main
reasons their loan application was rejected. Reasons must be specific and true, and must
never rest on protected attributes.

Flow:
  reason codes (from the scorecard) -> Gemini drafts a letter -> deterministic checks ->
  if any check fails, use a fixed template instead.

Checks (all deterministic code, no AI):
  1. every reason we supplied is mentioned,
  2. no prohibited term appears (gender, religion, caste, marital status, age, ...),
  3. no internal jargon leaks (WoE, LightGBM, SHAP, model, algorithm, points),
  4. the grievance-redressal paragraph is present.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "llm_cache"
CACHE.mkdir(parents=True, exist_ok=True)
load_dotenv(ROOT / ".env")
load_dotenv(ROOT.parent / ".env")

PROHIBITED = ["gender", "male", "female", "religion", "caste", "marital", "married", "single", "pregnan",
              "age ", "aged", "young", "old", "disability", "nationality", "community"]
JARGON = ["woe", "weight of evidence", "lightgbm", "shap", "algorithm", "model", "points", "logistic", "machine learning"]
GRIEVANCE = ("If you are not satisfied with this decision, you may write to our Grievance Redressal Officer at "
             "grievance@example-lender.in. If your complaint is not resolved within 30 days, you may approach the "
             "RBI Ombudsman through https://cms.rbi.org.in.")

# How each reason is explained, and what the applicant can do about it.
ADVICE = {
    "bureau_score": "Your credit bureau score is lower than our requirement. Paying all EMIs and card dues on time improves it over a few months.",
    "emi_to_income": "The monthly instalment for this loan would take up a large share of your monthly income. A smaller loan amount or a longer tenure would reduce this.",
    "credit_to_income": "The loan amount requested is high compared with your annual income.",
    "loan_to_value": "The loan amount is high compared with the price of the goods being financed. A larger down payment would help.",
    "employment_years": "Your time in current employment is shorter than our requirement.",
    "id_years": "Your identity document was updated recently, so we could not establish a long enough identity history.",
    "phone_years": "Your registered mobile number was changed recently, so we could not establish a long enough contact history.",
    "income_type": "Your declared source of income falls in a category with stricter eligibility requirements.",
    "owns_property": "We could not consider owned property as supporting security for this application.",
    "owns_car": "We could not consider an owned vehicle as supporting security for this application.",
    "bureau_loans": "Your repayment history with other lenders is limited.",
    "bureau_active": "You have several loans currently open with other lenders.",
    "bureau_overdue_amt": "The credit bureau reports amounts currently overdue on your loans with other lenders. Clearing these would help a future application.",
    "bureau_max_dpd": "The credit bureau reports delayed payments on a current loan with another lender.",
    "bureau_debt_ratio": "A large part of the credit available to you from other lenders is already in use.",
    "recent_enquiries": "You have applied for credit several times in the last year.",
}


class Letter(BaseModel):
    subject: str
    body: str


PROMPT = """Write a short, polite loan rejection letter from an Indian NBFC to an applicant.

Application reference: {ref}
Main reasons for the decision (use ALL of them, in this order, as a numbered list, and do not add any other reason):
{reasons}

Requirements:
- Plain, respectful English that a first-time borrower understands. 150-220 words.
- Say clearly that the application could not be approved at this time.
- For each reason, keep its meaning and keep the advice on what the applicant can do.
- Do NOT mention scores, points, models, algorithms or any internal process names.
- Do NOT mention gender, age, religion, caste, marital status or any personal characteristic.
- End with this paragraph exactly: "{grievance}"
- Sign off as "Credit Team".
- Format: separate paragraphs with a blank line, and put each numbered reason on its own line.
"""


def reasons_text(reasons: list[dict]) -> list[str]:
    return [ADVICE[r["feature"]] for r in reasons]


def template_letter(ref: str, reasons: list[dict]) -> Letter:
    items = "\n".join(f"{i}. {t}" for i, t in enumerate(reasons_text(reasons), 1))
    body = (f"Dear Applicant,\n\nThank you for your loan application (reference {ref}). After careful review, we are "
            f"unable to approve it at this time. The main reasons for this decision are:\n\n{items}\n\n"
            f"You are welcome to apply again once your circumstances change.\n\n{GRIEVANCE}\n\nRegards,\nCredit Team")
    return Letter(subject=f"Update on your loan application {ref}", body=body)


def check(letter: Letter, reasons: list[dict]) -> list[str]:
    text = f"{letter.subject}\n{letter.body}".lower()
    problems = []
    # 1. every reason appears: look for a distinctive keyword of each advice line
    keywords = {"bureau_score": ("credit score", "bureau score", "credit bureau"),
                "emi_to_income": ("instalment", "installment", "emi"), "credit_to_income": ("income",),
                "loan_to_value": ("price", "down payment", "value"), "employment_years": ("employment", "job"),
                "id_years": ("identity",), "phone_years": ("mobile", "phone"), "income_type": ("income",),
                "owns_property": ("property",), "owns_car": ("vehicle", "car"),
                "bureau_loans": ("repayment history", "credit history"), "bureau_active": ("open", "active"),
                "bureau_overdue_amt": ("overdue",), "bureau_max_dpd": ("delay", "late"),
                "bureau_debt_ratio": ("credit available", "already in use", "utilis", "utiliz"),
                "recent_enquiries": ("applied", "enquir", "applications")}
    for r in reasons:
        if not any(k in text for k in keywords[r["feature"]]):
            problems.append(f"reason missing: {r['label']}")
    for w in PROHIBITED:
        if re.search(rf"\b{re.escape(w.strip())}", text) and w.strip() not in ("old",):
            problems.append(f"prohibited term: {w.strip()}")
    if re.search(r"\b(too )?old\b", text):
        problems.append("prohibited term: old")
    for w in JARGON:
        if re.search(rf"\b{re.escape(w)}", text):
            problems.append(f"internal jargon: {w}")
    if "ombudsman" not in text or "grievance" not in text:
        problems.append("grievance paragraph missing")
    return problems


def generate(ref: str, reasons: list[dict]) -> dict:
    """Returns {"letter": Letter, "source": "gemini" | "template", "problems": [...]}"""
    if not reasons:
        return {"letter": None, "source": None, "problems": []}
    prompt = PROMPT.format(ref=ref, reasons="\n".join(f"{i}. {t}" for i, t in enumerate(reasons_text(reasons), 1)),
                           grievance=GRIEVANCE)
    if not os.getenv("GEMINI_API_KEY"):
        return {"letter": template_letter(ref, reasons), "source": "template", "problems": ["no GEMINI_API_KEY set"]}
    try:
        from llm import ask          # shared helper: cache + model fallback when a daily quota runs out
        letter = ask(prompt, Letter)
    except Exception as e:
        return {"letter": template_letter(ref, reasons), "source": "template", "problems": [f"LLM error: {str(e)[:120]}"]}
    problems = check(letter, reasons)
    if problems:
        return {"letter": template_letter(ref, reasons), "source": "template", "problems": problems}
    return {"letter": letter, "source": "gemini", "problems": []}


if __name__ == "__main__":
    demo = [{"feature": "bureau_score", "label": "Credit bureau score"},
            {"feature": "emi_to_income", "label": "EMI burden"},
            {"feature": "recent_enquiries", "label": "Recent credit enquiries"}]
    out = generate("HC-100001", demo)
    print(out["source"], out["problems"])
    print(out["letter"].body)
    print("\ntemplate passes its own checks:", check(template_letter("X", demo), demo) == [])
