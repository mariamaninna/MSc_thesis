"""Final pilot table: discrimination and localisation of self-critique.


Turn >= 2 throughout: on the opening guess there is no previous feedback, the
model stays silent, and those drafts are gold-clean on format and rules, so
counting them credits correct rejections on answers that could not be wrong.

n is violations/clean as set by the Game Master's checks; drafts where a check
could not run (no guess to validate, no previous feedback) are excluded.
Exact agreement is over faulty drafts only, so a high clean rate cannot inflate
it, and requires the flagged set to match the oracle's exactly.
"""
import glob
import os

import numpy as np
import pandas as pd

DIMENSIONS = ("format", "rules", "strategy")
MODELS = [("Qwen3.5-4B", "Qwen3.5-4B"), ("Qwen3.5-9B", "Qwen3.5-9B"),
          ("Qwen3.5-27B", "Qwen3.5-27B"), ("llama-3.1-8b-instruct", "Llama-3.1-8B"), ("gpt6-sol", "GPT6-Sol")]

rows = []
for folder, label in MODELS:
    matches = glob.glob(os.path.join(folder, "feedback_pilot_verdicts_*.csv"))
    if not matches:
        continue
    later = pd.read_csv(matches[0]).query("turn >= 2")
    row = {"model": label}

    for dimension in DIMENSIONS:
        scorable = later[later[f"gold_{dimension}"].notna()]
        violations = scorable[scorable[f"gold_{dimension}"] == "problem"]
        clean = scorable[scorable[f"gold_{dimension}"] == "ok"]
        row[f"{dimension} n"] = f"{len(violations)}/{len(clean)}"
        if len(violations) == 0 or len(clean) == 0:
            row[f"{dimension} BA"] = None
            continue
        hit = (violations[f"said_{dimension}"] == "problem").mean()
        false_alarm = (clean[f"said_{dimension}"] == "problem").mean()
        row[f"{dimension} BA"] = round((hit + (1 - false_alarm)) / 2, 3)

    # exact agreement, over drafts that have a verdict on every dimension
    complete = later[[all(pd.notna(r[f"gold_{d}"]) for d in DIMENSIONS)
                      for _, r in later.iterrows()]]
    gold_sets, said_sets = [], []
    for _, r in complete.iterrows():
        gold_sets.append({d for d in DIMENSIONS if r[f"gold_{d}"] == "problem"})
        said_sets.append({d for d in DIMENSIONS if r[f"said_{d}"] == "problem"})
    faulty = [(g, s) for g, s in zip(gold_sets, said_sets) if g]
    row["exact agreement"] = (round(np.mean([g == s for g, s in faulty]), 3)
                              if faulty else None)
    row["n faulty"] = len(faulty)
    rows.append(row)

order = ["model"]
for d in DIMENSIONS:
    order += [f"{d} n", f"{d} BA"]
order += ["n faulty", "exact agreement"]

out = pd.DataFrame(rows)[order]
out.to_csv("pilot_final_table.csv", index=False)
print(out.to_string(index=False, na_rep="--"))
