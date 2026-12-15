# Explainable Loan Decisions

**A credit model that can tell a rejected applicant exactly why — and a check on how much accuracy that transparency costs.**

A points-based **scorecard** (the kind of model Indian lenders actually deploy) decides each application. Every rejection gets specific, actionable reasons and a letter written in the spirit of **RBI's Fair Practices Code**, which asks lenders to give rejected applicants the main reasons in writing. A **LightGBM challenger** trained on the same data measures the accuracy given up for that transparency, and a **fairness audit** checks outcomes across gender and age, which the model never sees.

![App screenshot](docs/app.png)

## Results (61,503 held-out applicants the models never saw)

| | Scorecard (champion, fully explainable) | LightGBM (challenger, black box) |
|---|---|---|
| Gini | **0.474** | 0.498 |
| AUC | 0.737 | 0.749 |
| KS | 0.350 | 0.371 |
| AUC on thin-file applicants (no bureau history) | 0.701 | 0.716 |

- **Cost of explainability: 0.024 Gini.** Small enough that the transparent model is the right production choice.
- **Business impact:** the cut-off approves 70% of applicants; the default rate falls from **8.07%** across all applicants to **4.42%** among approved ones (declined applicants default at 16.7%).
- **Letter safety:** on 20 real declined applicants, **17/20** Gemini-written letters passed every automated check first time; the 3 that leaked internal jargon ("points") were caught and replaced with the template, so **20/20** applicants received a compliant letter.

## How it works

```
Home Credit data ─▶ features ─▶ monotonic binning ─▶ Weight of Evidence ─▶ logistic regression ─▶ points
 (307,511 loans)   (16, no protected                      │                                        │
                    attributes)                           ▼                                        ▼
                                                     IV filter                      score ≥ cut-off? approve : decline
                                                                                                   │
                                          reason codes = features where the applicant lost most points
                                                                                                   │
                                     Gemini drafts letter ─▶ deterministic checks ─▶ pass ? send : fixed template
```

1. **Features** (`src/prepare.py`): 16 features a lender can explain and a customer can act on — credit bureau score, EMI-to-income, loan-to-value, employment tenure, bureau utilisation, enquiries, etc. **Gender, age, marital status, children, education and region are not model inputs.** Gender and age are kept aside only for the fairness audit. *Thin-file* = no record at the credit bureau (14.3% of applicants).
2. **Scorecard** (`src/models.py`):
   - Each numeric feature is cut into bands with **monotonic** default rates (e.g. more utilisation never earns more points).
   - Each band becomes its **Weight of Evidence**: `WoE = ln(share of good borrowers / share of bad borrowers)`.
   - Features with **Information Value < 0.02** are dropped (too weak), as are features whose effect has the wrong sign. 7 features survive.
   - Logistic regression on WoE, scaled so **600 points = 50:1 odds** and **every 20 points doubles the odds** (PDO = 20).
3. **Reason codes**: for a declined applicant, the features where they lost the most points versus the best band. Deterministic: the same applicant always gets the same reasons.
4. **Challenger**: LightGBM with early stopping on a validation split. Its explanations come from SHAP; the app shows SHAP next to the scorecard reasons for comparison.
5. **Letter** (`src/letter.py`): Gemini (temperature 0, schema-enforced JSON) writes the letter **only from the supplied reasons**. Code then checks that every reason is mentioned, no prohibited term appears (gender, religion, caste, marital status, age…), no internal jargon leaks (model, points, SHAP…) and the grievance/RBI Ombudsman paragraph is present. Any failure → fixed template.

## Model validation pack (`src/validate.py`)

The checks a bank's model-validation team runs before a scorecard goes live, shown in the app's **Model validation** tab.

| Check | Result |
|---|---|
| Rank ordering | default rate falls in every decile: **24.2%** in the riskiest tenth → **1.5%** in the safest (16× spread) |
| Gains | the riskiest 30% of applicants contain **62%** of all defaults; peak KS 0.345 |
| Calibration | predicted vs actual default rate within **0.57 points** in every decile; overall 8.06% vs 8.07% |
| Multicollinearity | VIF **1.01–1.33** for all 7 features; highest correlation between two features 0.45 |
| Significance | every coefficient p < 0.01; **2,127 defaults per feature** |
| Stability (PSI) | score PSI development vs test **0.0001** (stable). For illustration, applicants under 30 vs development: **0.62**, the kind of shift that would trigger a model review |

### Reject inference experiment

The data only contains loans that were granted, a bias every lender's data has. To measure it, I simulated an older policy that declined 30% of applicants (on a noisy bureau-score rule), hid their outcomes, and compared models on **everyone who applied**:

| Model | Gini (all applicants) | Predicted default, old rejects | Actual |
|---|---|---|---|
| Trained on approved loans only | 0.445 | 10.4% | 15.4% |
| + fuzzy augmentation | 0.445 | 10.5% | 15.4% |
| + fuzzy augmentation with 1.5× uplift | 0.448 | 14.1% | 15.4% |
| Oracle: trained on everyone (impossible in practice) | **0.474** | 14.9% | 15.4% |

- Training only on approved loans costs **0.028 Gini** and **underestimates the risk of declined applicants by a third**.
- Plain fuzzy augmentation changes nothing: it re-uses the biased model's own predictions, so it adds no information.
- An explicit expert uplift (declined applicants assumed 1.5× riskier than approved ones with the same score) fixes most of the **calibration** gap, but **ranking** only recovers with real outcomes for declined applicants, e.g. bureau data on loans they took elsewhere.

## Fairness audit — the interesting finding

| Age band | Approval rate | Actual default rate |
|---|---|---|
| Under 30 | 41% | 11.5% |
| 30–45 | 68% | 9.0% |
| 45–60 | 79% | 6.7% |
| 60+ | 87% | 4.8% |

**Age is not an input, yet approval rates differ sharply by age.** Features such as employment tenure, phone-number tenure and identity-document age correlate with age and act as **proxies**. Part of the gap reflects genuinely different default rates, but it shows that removing a sensitive column does not remove its influence — outcomes must be audited. Women are approved more often than men (73% vs 65%), matching their lower default rate (7.0% vs 10.2%).


> **Working on this repo with an AI assistant?** Point it at [`AGENTS.md`](AGENTS.md) first: layout, run steps and the rules that keep the results honest. Keys go in `.env` (copy `.env.example`).

## Run it

```bash
pip install -r requirements.txt
# Kaggle token: put KAGGLE_API_TOKEN=... in a .env file one folder up, and accept the competition rules at
# https://www.kaggle.com/competitions/home-credit-default-risk/rules
kaggle competitions download -c home-credit-default-risk -f application_train.csv -p data/raw
kaggle competitions download -c home-credit-default-risk -f bureau.csv -p data/raw
cd data/raw && unzip '*.zip' && cd ../..
python src/prepare.py          # builds data/model_table.parquet
python src/models.py           # trains both models -> artifacts/
python src/validate.py         # validation pack -> artifacts/validation.json
python src/eval_letters.py     # optional: letter benchmark (needs GEMINI_API_KEY in .env)
streamlit run app.py
```
The trained models are committed in `artifacts/`, so the app's **"Enter details"** mode works without downloading the data. The Home Credit data itself is not included because the competition rules don't allow redistribution.

## Limitations

- Home Credit is a public international dataset, used here as a stand-in for an Indian lender's book; the RBI framing is about the letter and process, not the data's origin.
- The split is random, not by time, because the data has no application dates. A real deployment would validate on a later period.
- The model is trained on approved applicants only (the dataset's population), so it inherits that selection bias; the reject-inference experiment above measures how much this matters.
- RBI's requirements should be checked against the current Master Direction before any real use; the grievance contact in the letter is a placeholder.
