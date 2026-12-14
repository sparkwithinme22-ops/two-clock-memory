# Two-clock memory for conversational AI

I built a SQLite memory store that tracks **when a fact became true** and **when the assistant learned it**. On 24 synthetic residence questions, the same lookup and answer model scored **24/24 with hand-labeled facts** and **18/24 with LLM-extracted facts**. The comparison measures how extraction errors carry through to the final answer.

## What I built

Qwen 2.5 3B converts conversation messages into structured residence updates. SQLite stores each update with an effective date, a recorded timestamp, and a source ID. For a historical question, the lookup selects the location that was effective on the requested date using reports available by the knowledge cutoff. The benchmark scores the selected person, location, and source separately from the final answer.

## Results

The final evaluation used 24 questions across six synthetic residence histories. Both runs used the same two-clock lookup, local answer model, answer prompt, and 1,024-byte evidence cap. Only the source of the structured records differed.

| Records supplied to SQLite | Correct answers | Correct evidence | Historical answers | Stale answers | p95 answer request |
|---|---:|---:|---:|---:|---:|
| Hand-labeled | 24/24 (100%) | 24/24 | 6/6 | 0/12 (0%) | 6.40 s |
| LLM-extracted | 18/24 (75%) | 16/24 | 5/6 | 4/12 (33.3%) | 6.97 s |

The **25-percentage-point accuracy gap** measures the difference between manually supplied facts and extracted facts in this evaluation. Stale-answer rate is scored on the 12 questions with a labeled obsolete answer. The hand-labeled run provides a reference for the current fixtures. It does not measure a deployable improvement in extraction.

The p95 figures are for local **answer requests** in one run, excluding extraction and retrieval. The shared extraction pass took **208.3 seconds** across six histories. The full comparison took **488.1 seconds**, including all answer paths produced by the benchmark command. These timings describe the local run and can vary with hardware, model loading, and machine load.

An earlier retrieval-only experiment on cleaned LongMemEval-S reached 80.8% Recall@5 across 470 non-abstention questions. That measures evidence coverage on a separate dataset. [LongMemEval paper](https://arxiv.org/abs/2410.10813)

## Two examples to walk through

**Neha shows why the two dates matter.** Neha reported on November 9 that she moved from Indore to Bhopal on November 6. Asked on November 10 where she lived on November 4, the lookup could use the November 9 report and still return Indore because the move took effect after the date in the question. See `late_move_2` in `evaluation/residence_held_out.json`.

**Marta shows what goes wrong when extraction gets the date wrong.** On February 13, Marta said she had moved to Gdańsk a week earlier. The effective date was February 6, but Qwen extracted January 27, placing the new move before her February 1 move to Kraków. SQLite returned Kraków for the current-residence question. With the hand-labeled date, the same lookup returned Gdańsk. See `residence_5_current` in `evaluation/residence_frozen.json`.

## Reproduce the comparison

Use Python 3, Ollama, and Qwen 2.5 3B. Run these commands from the project folder with Ollama running.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
.venv/bin/python -u run_residence_pilot.py \
  --dataset evaluation/residence_frozen.json --compare-inputs
```

Read the two **Two clocks** rows for the results above. The benchmark prints extraction mismatches, evidence selections, final answers, and scores by question category. The synthetic fixtures are included. To run the optional retrieval experiment, place `longmemeval_s_cleaned.json` in `data/` and run `.venv/bin/python tfidf_baseline.py`. [Official LongMemEval data](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)

## Relationship to prior work

Zep uses a temporal knowledge graph that tracks when facts were valid and when they were recorded. This project implements the same two-time distinction in a small relational residence store and measures how errors in the input records affect it. [Zep paper](https://arxiv.org/abs/2501.13956)

Supersede studies stale facts in agent memory and trains models to maintain updated facts. This project examines a related failure using a fixed model, explicit date-based queries, and separately scored extraction and lookup stages. [Supersede paper](https://arxiv.org/abs/2606.27472)

## Presenting the project

Walk through Neha first to explain the two dates. Then show Marta's extracted date beside the correct one and trace it through the SQLite lookup. Use the table to explain how much the answer depended on the quality of the records. A stronger extractor might recover some of the gap. The benchmark used one model and provides no estimate of the improvement from switching models.

**Résumé bullet**

> Built and benchmarked a two-clock SQLite memory system for local LLMs, isolating a 25-percentage-point answer accuracy gap between hand-labeled and LLM-extracted facts on 24 synthetic questions.
