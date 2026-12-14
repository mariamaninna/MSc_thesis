"""Self-critique agreement with the Game Master's checks, per model and dimension.

Writes pilot_counts_table.csv. Restricted to turn >= 2: on the opening guess
there is no previous feedback, the model stays silent, and those drafts are
gold-clean on format and rules -- counting them credits correct rejections on
answers that could not have been wrong.

Columns:
    TP  oracle said problem, model agreed        FN  oracle said problem, model said ok
    FP  oracle said ok, model said problem       TN  both said ok
    untested  the check could not run: no guess to validate, or no previous
              feedback to compare against
"""
import glob
import os

import pandas as pd

DIMENSIONS = ("format", "rules", "strategy")
MODELS = ["Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.5-27B", "llama-3.1-8b-instruct", "gpt6-sol"]

rows = []
for model in MODELS:
    matches = glob.glob(os.path.join(model, "feedback_pilot_verdicts_*.csv"))
    if not matches:
        continue
    table = pd.read_csv(matches[0])
    later = table[table.turn >= 2]

    for dimension in DIMENSIONS:
        scorable = later[later[f"gold_{dimension}"].notna()]
        violations = scorable[scorable[f"gold_{dimension}"] == "problem"]
        clean = scorable[scorable[f"gold_{dimension}"] == "ok"]

        true_pos = int((violations[f"said_{dimension}"] == "problem").sum())
        false_neg = len(violations) - true_pos
        false_pos = int((clean[f"said_{dimension}"] == "problem").sum())
        true_neg = len(clean) - false_pos

        accuracy = (true_pos + true_neg) / len(scorable) if len(scorable) else None
        rows.append({"model": model, "dimension": dimension,
                     "TP": true_pos, "FN": false_neg,
                     "FP": false_pos, "TN": true_neg,
                     "untested": len(later) - len(scorable),
                     "accuracy": round(accuracy, 3) if accuracy is not None else None})

out = pd.DataFrame(rows)
out.to_csv("pilot_counts_table.csv", index=False)
print(out.to_string(index=False))
