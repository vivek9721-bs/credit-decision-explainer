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

## Fairness audit — the interesting finding

| Age band | Approval rate | Actual default rate |
|---|---|---|
| Under 30 | 41% | 11.5% |
| 30–45 | 68% | 9.0% |
| 45–60 | 79% | 6.7% |
| 60+ | 87% | 4.8% |

**Age is not an input, yet approval rates differ sharply by age.** Features such as employment tenure, phone-number tenure and identity-document age correlate with age and act as **proxies**. Part of the gap reflects genuinely different default rates, but it shows that removing a sensitive column does not remove its influence — outcomes must be audited. Women are approved more often than men (73% vs 65%), matching their lower default rate (7.0% vs 10.2%).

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
python src/eval_letters.py     # optional: letter benchmark (needs GEMINI_API_KEY in .env)
streamlit run app.py
```
The trained models are committed in `artifacts/`, so the app's **"Enter details"** mode works without downloading the data. The Home Credit data itself is not included because the competition rules don't allow redistribution.

## Limitations

- Home Credit is a public international dataset, used here as a stand-in for an Indian lender's book; the RBI framing is about the letter and process, not the data's origin.
- The split is random, not by time, because the data has no application dates. A real deployment would validate on a later period.
- The model is trained on approved applicants only (the dataset's population), so it inherits that selection bias.
- RBI's requirements should be checked against the current Master Direction before any real use; the grievance contact in the letter is a placeholder.
