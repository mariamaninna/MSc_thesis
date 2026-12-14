# Structured Minds: Cognitive Scaffolds and Tools for LLM Agents

This repository contains the code, prompts and results for the MSc thesis *Structured Minds: Cognitive Scaffolds
and Tools for LLM Agents* (University of Potsdam, 2026).

The thesis investigates whether general, training-free add-ons improve the performance of
open-weight language models in multi-turn interactive tasks. Three established methods are
adapted to the Dialogue Games of [clembench](https://github.com/clp-research/clembench) with a
single game-agnostic prompt each (no task-specific prompts or few-shot examples per game):

| Condition | What it does | Model calls per step |
|---|---|---|
| Baseline | one generation per step, submitted directly | 1 |
| ReAct (Yao et al., 2023) | think first, then act | 2 |
| Self-Refine (Madaan et al., 2023) | draft → self-feedback → refinement | 3 |
| Refine-only | ablation of Self-Refine without the feedback call | 2 |
| Reflexion (Shinn et al., 2023) | after a lost or aborted episode, reflect and replay the same instance (up to 4 trials) | 1 (+1 reflection per failed trial) |

**Setup.** 17 clembench Dialogue Games (790 instances per model), run through the
[playpen](https://github.com/lm-playpen/playpen) environment; models Qwen3.5-4B, Qwen3.5-9B,
Qwen3.5-27B and Llama-3.1-8B-Instruct; greedy decoding (temperature 0.0), `max_tokens = 600`.

## Main result

Change in clemscore relative to the baseline (17 Dialogue Games):

| Model | Baseline | ReAct | Self-Refine | Refine-only | Reflexion |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B | 28.71 | +0.54 | −7.69 | +1.61 | +13.59 |
| Qwen3.5-9B | 34.55 | +3.24 | −13.05 | −2.24 | +16.62 |
| Qwen3.5-27B | 55.70 | +5.82 | −3.53 | −0.07 | +15.57 |
| Llama-3.1-8B-Instruct | 28.38 | −5.46 | −10.41 | −8.27 | +6.44 |

Reflexion improves every model on every metric; ReAct gives moderate, game-dependent gains for the
Qwen models; Self-Refine lowers the clemscore of every model, and removing its feedback step
recovers most of the loss. See the thesis for the per-game analysis and error taxonomy.

## Repository structure

- **`baseline_runs/`**: baseline records (plain `clem run`), one folder per model
  - `baseline_analysis/`: abort/loss analysis of the baseline (`parse_clem_logs.py`, `baseline_error_analysis.py`, `aborts.csv`, `outcomes.csv`, figures)
- **`react/`**: ReAct (`run_react.py`, `think_prompt.txt`, `act_prompt.txt`, analysis notebook)
  - `react_full/`: records
- **`self_refine/`**: Self-Refine and Refine-only (`self_refine_agent.py`, `run_self_refine.py`, feedback and refinement prompts, analysis)
  - `selfrefine-records-full/`: Self-Refine records
  - `refine_only/`: Refine-only records
- **`reflexion/`**: Reflexion (`reflexion_agent.py`, `run_reflect.py`, `reflexion_prompt.txt`, `few_shot_examples.txt`, analysis)
  - `playpen-records/`: all trials of every instance
  - `selected_episodes/`: last trial per instance (the one that is scored), produced by `select_last_episodes.py`
  - `plot_solved_envs.py`: proportion of solved instances per trial
- **`feedback_pilot/`**: pilot on wordle, testing whether a model can detect faults in its own drafts (notebook, prompts, `results/` and table scripts)
- `requirements.txt`

Each records folder follows the clemcore layout
`<model>/<game>/<experiment>/<instance or episode>/` with `interactions.json`, `instance.json`,
`scores.json` and transcripts. The add-on agents additionally store their internal steps
(thoughts, drafts, feedback, reflections) in an `agent_trace.json` / `reflexion_trace.json` per
episode. `aborts.csv` and `outcomes.csv` are produced by the analysis
scripts, and `images/` holds the figures used in the thesis.

## Reproducing the runs

The experiments use modified versions of clembench and clemcore. The changes are in the `thesis`
branch of these repositories:

- [clembench-thesis](https://github.com/mariamaninna/clembench-thesis)
- [clemcore-thesis](https://github.com/mariamaninna/clemcore-thesis)

Install them in place of the original packages,
together with [playpen](https://github.com/lm-playpen/playpen) and the packages in `requirements.txt`.

Each add-on is run per model, optionally restricted to a list of games:

```bash
python react/run_react.py Qwen3.5-4B [game ...]
SR_CONDITION=selfrefine python self_refine/run_self_refine.py Qwen3.5-4B [game list]
SR_CONDITION=refineonly python self_refine/run_self_refine.py Qwen3.5-4B [game list]
python reflexion/run_reflect.py Qwen3.5-4B [game list]
```

Adjust `CLEMBENCH_HOME`, the working directory and the GPU at the top of the file before proceeding. `ifeval` overwrites the shared model's `max_tokens`, so it is kept
last in the game list (or run separately). For Reflexion, run `select_last_episodes.py` afterwards
to obtain the scored records in `selected_episodes/`.
