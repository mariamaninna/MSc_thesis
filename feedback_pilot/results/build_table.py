"""Balanced accuracy of self-critique, per model and dimension.

Restricted to turn >= 2: on the opening guess there is no previous feedback, so
the model has nothing to react to and stays silent, and those drafts are
gold-clean on format and rules. Counting them credits the model with correct
rejections on answers that could not have been wrong.
"""
import glob
import os

import numpy as np
import pandas as pd

DIMENSIONS = ("format", "rules", "strategy")
ORDER = ["Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.5-27B", "llama-3.1-8b-instruct", "gpt-6-sol"]
BOOTSTRAP = 10000
rng = np.random.default_rng(20261005)


def find_csvs():
    found = {}
    for path in glob.glob(os.path.join("*", "feedback_pilot_verdicts_*.csv")):
        model = os.path.basename(path).replace("feedback_pilot_verdicts_", "")[:-4]
        found[model] = path
    return found


def score(flagged_on_violations, flagged_on_clean):
    """Balanced accuracy with a percentile bootstrap interval."""
    hit = flagged_on_violations.mean()
    false_alarm = flagged_on_clean.mean()
    balanced = (hit + (1 - false_alarm)) / 2
    draws = []
    for _ in range(BOOTSTRAP):
        h = rng.choice(flagged_on_violations, len(flagged_on_violations), replace=True).mean()
        f = rng.choice(flagged_on_clean, len(flagged_on_clean), replace=True).mean()
        draws.append((h + (1 - f)) / 2)
    low, high = np.percentile(draws, [2.5, 97.5])
    return hit, false_alarm, balanced, low, high


def flagged_set(row, prefix):
    names = [d for d in DIMENSIONS if row[f"{prefix}_{d}"] == "problem"]
    return ", ".join(names) or "(nothing)"


rows = []
csvs = find_csvs()
for model in ORDER:
    if model not in csvs:
        continue
    table = pd.read_csv(csvs[model])
    later = table[table.turn >= 2]

    for dimension in DIMENSIONS:
        scorable = later[later[f"gold_{dimension}"].notna()]
        violations = scorable[scorable[f"gold_{dimension}"] == "problem"]
        clean = scorable[scorable[f"gold_{dimension}"] == "ok"]
        row = {"model": model, "dimension": dimension,
               "n_violations": len(violations), "n_clean": len(clean),
               "n_untested": len(later) - len(scorable)}
        if len(violations) == 0 or len(clean) == 0:
            row.update(caught=np.nan, false_alarms=np.nan,
                       balanced_acc=np.nan,
                       note="undefined: one class absent")
        else:
            hit, fa, ba, low, high = score(
                (violations[f"said_{dimension}"] == "problem").values,
                (clean[f"said_{dimension}"] == "problem").values)
            verdict = ("above 0.5" if low > 0.5 else
                       "below 0.5" if high < 0.5 else "includes 0.5")
            row.update(caught=round(hit, 3), false_alarms=round(fa, 3),
                       balanced_acc=round(ba, 3),  note=verdict)
        rows.append(row)

    complete = later[[all(pd.notna(r[f"gold_{d}"]) for d in DIMENSIONS)
                      for _, r in later.iterrows()]]
    if len(complete):
        gold = complete.apply(lambda r: flagged_set(r, "gold"), axis=1)
        said = complete.apply(lambda r: flagged_set(r, "said"), axis=1)
        rows.append({"model": model, "dimension": "exact agreement",
                     "n_violations": np.nan, "n_clean": np.nan,
                     "n_untested": np.nan, "caught": np.nan,
                     "false_alarms": np.nan,
                     "balanced_acc": round((gold == said).mean(), 3),
                     "note": f"over {len(complete)} complete drafts"})

out = pd.DataFrame(rows)
out.to_csv("balanced_accuracy_table.csv", index=False)
print(out.to_string(index=False))
