# AGENTS.md: context for AI coding assistants (Cursor, Copilot, Codex, Gemini CLI, ChatGPT)

Read this file and `README.md` before changing anything.

## What this project is
Explainable loan decisions on the Home Credit Kaggle data (307,511 applications).
A points scorecard (WoE binning + logistic regression) is the champion model; LightGBM + SHAP is the challenger.
Every rejected applicant gets reason codes and an RBI-style rejection letter written by Gemini and checked by deterministic code.
Owner: Vivekvardhan Panchala (personal project, public portfolio piece). Numbers in the README are real measured results: never change them by hand, only by re-running the scripts.

## Layout
| Path | Role |
|---|---|
| `src/prepare.py` | Stage 1. `data/raw/*.csv` -> `data/model_table.parquet`. Picks 16 explainable features; protected attributes (gender, age, marital status...) are NOT model inputs, only kept for the fairness audit. |
| `src/models.py` | Stage 2. Monotonic binning, WoE, IV filter (>= 0.02), logistic scorecard -> points; LightGBM challenger. Writes `artifacts/models.pkl` and `artifacts/report.json`. |
| `src/letter.py` | Stage 3. Reason codes -> Gemini letter -> deterministic checks (every reason mentioned, no protected terms, no jargon such as "points"/"model"/"SHAP", grievance paragraph present). Any failure -> fixed template. |
| `src/validate.py` | Stage 4. Validation pack: deciles, calibration, VIF, p-values, PSI/CSI, reject-inference experiment -> `artifacts/validation.json`. |
| `src/eval_letters.py` | Letter benchmark on 20 real declined applicants -> `artifacts/letter_eval.json`. |
| `src/llm.py` | Gemini wrapper: Pydantic schema output, temperature 0, model fallback on HTTP 429, disk cache in `data/llm_cache/`. |
| `app.py` | Streamlit app (tabs: decision, letter, fairness, model comparison, model validation). |

## Run
```bash
python -m venv venv && venv\Scripts\activate      # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt                    # Python 3.12, pinned versions: keep them, models.pkl depends on them
streamlit run app.py                               # works without the data: models and LLM cache are committed
```
Full rebuild needs the Kaggle data (see README "Run it"). Keys go in `.env` (copy `.env.example`): `GEMINI_API_KEY`, `KAGGLE_API_TOKEN`.

## Rules
- Never commit `.env`, API keys or `data/raw/` (Kaggle rules forbid redistributing the data; it is in `.gitignore`).
- Never add a protected attribute as a model input. The fairness audit must stay.
- The LLM only writes text; code decides. Keep every deterministic letter check, and keep the template fallback.
- Keep temperature 0 and schema-enforced output in `llm.py`.
- After changing modelling code, re-run `models.py` then `validate.py`, and update README numbers from the new JSON outputs.
- If you upgrade scikit-learn or LightGBM, retrain and re-commit `artifacts/models.pkl`.

## Good next steps (ideas, not done)
- Deploy on Streamlit Community Cloud (share.streamlit.io, main file `app.py`, add `GEMINI_API_KEY` as a secret).
- Add bureau-history features (DPD buckets) and re-check monotonicity and PSI.
