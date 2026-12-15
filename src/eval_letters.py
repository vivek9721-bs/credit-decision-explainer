"""Benchmark the letter pipeline on real declined applicants from the test set.

For N declined applicants: compute reason codes, ask Gemini for a letter, run the deterministic
checks. Reports how many Gemini letters passed on the first try, and which checks failed.
Every applicant still gets a compliant letter (failures fall back to the template).
"""
import json
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import models  # noqa: E402,F401
from letter import generate  # noqa: E402

N = 20
m = pickle.load((ROOT / "artifacts" / "models.pkl").open("rb"))
sc = m["scorecard"]
cutoff = int(-(-m["cutoff"] // 1))
df = pd.read_parquet(ROOT / "data" / "model_table.parquet")
test = df[df.split == "test"].reset_index(drop=True)
scores = sc.score_rows(test)["score"]
declined = test[scores < cutoff]
sample = declined.sample(N, random_state=11)

results, problems = [], Counter()
for _, row in sample.iterrows():
    reasons = sc.explain(row)
    out = generate(f"HC-{int(row['id'])}", reasons)
    results.append({"id": int(row["id"]), "source": out["source"], "problems": out["problems"],
                    "reasons": [r["label"] for r in reasons]})
    problems.update(out["problems"])
    print(row["id"], out["source"], out["problems"])

passed = sum(r["source"] == "gemini" for r in results)
summary = {"n": N, "gemini_passed_all_checks": passed, "fell_back_to_template": N - passed,
           "failure_reasons": dict(problems), "reason_frequency": dict(Counter(x for r in results for x in r["reasons"]))}
(ROOT / "artifacts" / "letter_eval.json").write_text(json.dumps({"summary": summary, "letters": results}, indent=1))
print(json.dumps(summary, indent=1))
