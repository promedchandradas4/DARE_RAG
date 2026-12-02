# DARE-RAG v2

A new, separate copy of the DARE-RAG method that tries to be stronger, **without touching the original project**.
The original notebooks, configs and `runs/` are only read. Everything v2 writes goes to `dare_rag_v2/runs/`.

## What is the same (so the comparison stays fair)

- Dataset, splits, source groups, failure scenarios, passages, BGE-M3 embeddings, hybrid rankings: **reused** from the
  original run (`D:\DARE_RAG\runs\research`). No data preparation runs again.
- Baselines (BM25, dense, hybrid, source-diverse, MMR), the FLAN-T5-base generator, EM / F1 / recall / coverage and the
  statistical tests: the **original code**, loaded from the original notebooks with `load_defs()`. With
  `generation.mode = "original"` the original baseline predictions are reused as they are. With the default `"v2"` reader
  (round 2 below) every method is re-generated with the same improved reader.
- SupportModel architecture (SCEE + DSECN), optimiser, epochs, sampling, budget 6, seed set 3, candidate pool 40.

## What changed (in this order)

1. **Graded labels** (`v2_01`). The old target was 1 only if *all* gold documents were present, so after removing a gold
   source it was always 0 (audit 17: gold-mask positive rate 0). v2 scores evidence by the share of gold **facts** it
   still contains (MultiHop-RAG ships one fact sentence per gold document) and gives 0.5 credit to a *silver alternative*:
   a passage of another document that states the same fact. Gold-mask positive rate goes from 0.00 to about 0.29.
2. **Selection** (`v2_03`, `v2_04`). Start from support_greedy and add the worst-case term as a penalty:
   `J(E) = (1-λ)·S(E) + λ·R(E)`. λ (grid 0, 0.1, 0.25, 0.5, 0.75, 1), the seed-set size and the pool size are tuned on the **validation split only**.
3. **Optional stronger generator.** Set `"overrides": {"generator_model": "google/flan-t5-large"}` in `configs/v2.json`.
   Then every method, the baselines included, is re-run with that generator (outputs go to `runs/research__flan-t5-large/`).
   Results always include EM split into yes/no, null (abstain) and other answers (`v2_05`).
4. **Latency.** A batched scorer scores all candidates of a greedy step in one forward pass (same maths, same picks:
   checked in `v2_lib` and `v2_07`), and repeated prompts are answered from a cache. Reported latency is still
   selection time + the *uncached* generation time, so it is honest.

The old full model stays as the ablation row `dare_rag_v1`.

| Row | What it shows |
|---|---|
| `dare_rag_v2` | graded model + λ from validation (the v2 method) |
| `dare_rag_v1` | the original full model and selection |
| `v1_model_lambda` | old model + new selection (effect of change 2 alone) |
| `v2_support_greedy` / `v2_resilience_only` | λ = 0 / λ = 1 with the graded model |
| `v2_no_counterfactual` | graded model trained without the counterfactual and worst-case terms |

## Round 2: stronger answer generation (reader v2) and tuned DARE-RAG selection

Analysis of the first results (hybrid, clean test queries): yes/no questions (about half of the test set) had EM of only
about 0.45, near chance, with many wrong "Insufficient information" answers; null questions were mostly answered instead of
abstained. So a large part of the remaining error is the **reader**, not evidence selection. Reader v2 is applied to
**every method, baselines included** (their answers are re-generated with it, in their own results folder
`runs/research__reader2/`). The original reader stays available with `"generation": {"mode": "original"}` in `configs/v2.json`.

| # | Change | Where | Why | Effect on validation |
|---|---|---|---|---|
| 1 | Question-aware prompt: "answer only Yes or No" / "shortest answer, a name". Style read from the question text only | `v2_lib` (`question_style`, `reader_raw`) | The old prompt offered "Insufficient information" on every question and gave no answer format | `v2_03` table, row 1 |
| 2 | Relevance-based evidence cut (title + sentences sharing most words with the question), same total token limit | `v2_lib` (`_trim`) | A blind equal cut often dropped the sentence that holds the fact | `v2_03`, row 2 |
| 3 | Yes/No as a forced choice: logit(Yes) - logit(No) + bias; bias tuned on validation | `v2_lib` (`reader_post`), `v2_03` | Removes wrong abstentions, fixes the "yes" bias | `v2_03`, row 3 |
| 4 | Abstain only if the best question-passage cosine of the evidence is below tau; tau tuned on validation | `v2_lib`, `v2_03` | On validation this score separates null questions from answerable ones (AUC 0.97 on hybrid top-6); FLAN-T5 itself abstains at the wrong times | `v2_03`, row 4 |
| 5 | Selection settings tuned together on validation: lambda, seed-set size (2 or 3), candidate pool (40 or 80) | `v2_03` | Only the validation score decides; a wider pool made recall worse in a first check, so the default stays 40 unless validation says otherwise | `lambda_val.csv` |
| 6 | Optional bigger generator: `"overrides": {"generator_model": "google/flan-t5-large"}` | `configs/v2.json` | Stronger reader for all methods; needs a GPU to be practical | run it, compare `table1_main.csv` |

`v2_03_lambda_tuning.ipynb` writes `tuning/generation_ablation_val.csv` (EM overall / yes-no / other / null for variants 0 to 4,
same evidence for every variant, validation only) and `tuning/lambda_val.csv`. Fill the "Effect on validation" column from there
after you run it. All tuning uses the validation split; the test split is never used for tuning and the baselines are not weakened.

## Round 3: source-aware (comparison-aware) selection, outlet tags in the reader, EM-checked tuning

Analysis of v1 (`runs/research`, test, clean): DARE-RAG v1 had higher recall than hybrid (0.654 vs 0.592) but no EM gain
(0.487 vs 0.500, p = 0.95). The loss is in comparison questions (EM 0.504 vs 0.566) and yes/no answers (0.426 vs 0.450).
Recall alone did not turn into answers. MultiHop-RAG questions name the outlets they are about ("the article from Sporting
News ... the one from The Roar"); a lexicon built from the corpus `source` field finds them in the question text with
precision 0.98 and recall 0.91 (all 2,556 questions, no gold labels used).

| # | Change | Where | Why | Effect on validation (measured here, real data, real v2 selector) |
|---|---|---|---|---|
| 7 | **Source-aware seed**: the evidence set starts with the best `per_source` passages of every outlet the question names (failed source excluded), then the λ objective fills the budget | `v2_lib` (`named_groups`, `source_seeded_pool`), `v2_selector` | Comparison / multi-source questions need evidence from EACH named outlet; the old seed was just the hybrid top-3 | clean recall 0.708 → 0.752, clean coverage 0.414 → 0.479, failure surviving-gold recall 0.753 → 0.796 (`per_source` 2, λ 0). Hybrid top-6 on the same validation set: 0.605 |
| 8 | **Outlet tags + reading order** in the shared reader: each passage shows its outlet and the outlets come in the order the question names them. Kept only if it raises validation EM | `v2_lib` (`order_evidence`, `passage_source`), `v2_03` row 3 | The question says "the article from X"; without the outlet name the reader cannot tell which passage is X | `v2_03` table, rows 3 and 4 (needs FLAN-T5, run on your PC) |
| 9 | **Two-stage tuning** (`tune_metric: "recall+em"`): seed, λ, seed size and pool tuned by validation recall, then the best 3 settings decided by validation EM with the shared reader | `v2_03` | So a retrieval gain is only kept if it also gives correct answers | `lambda_val.csv` (`em_score` column) |
| 10 | New ablation row `v2_no_source_seed` (same model and λ, old seed) | `v2_04`, `v2_05`, `v2_06` | Shows exactly what the source-aware seed adds | `table2_ablation.csv` |
| 11 | Speed: the seed fills several slots at once, so fewer greedy steps | `fast_select` | DARE-RAG no slower than hybrid | selection about 9 ms per scenario on validation (CPU) vs 12 ms without the seed |

FLAN-T5-large for every method (item 6): set `"overrides": {"generator_model": "google/flan-t5-large"}` in `configs/v2.json`.
All methods are then re-run with it into `runs/research__flan-t5-large__reader2/` (the base results stay). About 3x slower,
needs ~3 GB RAM; worth it on a GPU (or Apple MPS).

Fairness: the seed uses only the question text and corpus metadata (like `source_diverse` uses the source groups); the
baselines and metrics are unchanged; the reader (including outlet tags) is the same for every method; every setting is
chosen on validation only.

## LangChain?

LangChain is an orchestration library (it wires prompts, models and retrievers together). It does not change which
evidence is selected or what FLAN-T5 answers, so it cannot raise EM by itself, and adding it to the reader would only add
another layer to check for "same generator" fairness. v2 therefore does not use it. Your existing `10c_langgraph_workflow`
already shows the graph version of the selection loop.

## How to run (Windows)

1. Start Jupyter from the original project, as before: `cd D:\DARE_RAG` then `uv run --locked jupyter lab`.
2. Open `dare_rag_v2/run_v2_seeds.ipynb`, kernel *Python 3.12.10 (dare_rag)*, and run all cells.
   It runs seeds 42, 43, 44 one after another and then the aggregation (set `SEEDS = [42]` for one seed). Running it again resumes. Everything v2 writes lives under `dare_rag_v2/runs/`, so deleting that folder gives a fully clean start.
3. Results: `dare_rag_v2/runs/research__reader2/aggregate/table1_main.csv`, `table2_ablation.csv`,
   `table4_em_by_answer_kind.csv`. Per seed: `runs/research__reader2/seed_42/experiments/statistics/verdict.txt`.

Run notebooks by hand: close old notebook tabs and restart the kernel, set `$env:DARE_RAG_MODE="research"` and optionally `$env:DARE_RAG_SEED="42"` before starting Jupyter (without a seed, outputs go to `runs/research__reader2/` instead of `.../seed_42/`), then
run `notebooks/v2_00_setup` → `v2_01` → `v2_02` → `v2_03` → `v2_04` → `v2_05` → `v2_07`. After all seeds, unset
`DARE_RAG_SEED` and run `v2_06_seed_aggregation`.

Time on your CPU (rough): training ~2 × 5 epochs of the small support model, a few minutes of λ tuning, then the
generator. With FLAN-T5-base unchanged, seed 42 reuses all baseline and v1 answers, so only the new v2 rows call the
generator (about 2 s per new prompt on CPU). Seeds 43 and 44 also retrain v1 (the original code, written to `dare_rag_v2`).

## Mac (Apple GPU)

Copy the `dare_rag_v2` folder into `dare_rag_mps/` (next to `project/`), start Jupyter as in `README_MAC.md`, use the
kernel *Python 3.12.10 (dare_rag MPS)*. The notebooks pick `cuda`, then `mps`, then `cpu` automatically; force one
with `DARE_RAG_DEVICE=mps`. The Mac needs the prepared `project/runs/research` from a Mac run, or set
`"source_run"` in `configs/v2.json` to a copied `runs/research` folder.

## Files

| File | Job |
|---|---|
| `configs/v2.json` | v2 settings (labels, λ grid, tuning metric, optional generator override) |
| `notebooks/v2_lib.ipynb` | graded labels, graded loss, λ selection with batched scorer, answer cache (+ self-tests) |
| `notebooks/v2_00_setup.ipynb` | device, checks the prepared artifacts, hashes the original project |
| `notebooks/v2_01_graded_labels.ipynb` | builds graded labels, new positivity audit, silver-alternative sheet |
| `notebooks/v2_02_training.ipynb` | trains `v2_graded`, `v2_no_counterfactual` (and v1 when missing) |
| `notebooks/v2_03_lambda_tuning.ipynb` | picks λ on validation |
| `notebooks/v2_04_evaluation.ipynb` | all methods on the test scenarios (original `evaluate_method`) |
| `notebooks/v2_05_analysis.ipynb` | tables, EM by answer type, paired tests vs `dare_rag_v2`, verdict |
| `notebooks/v2_06_seed_aggregation.ipynb` | mean ± SD over seeds |
| `notebooks/v2_07_validation.ipynb` | original unchanged, scorer equivalence, fair predictions |
| `run_v2_seeds.ipynb` | runs everything for seeds 42, 43, 44 with resume |

## Honest limits

- Silver alternatives are automatic (word overlap with the gold fact), not human-reviewed. Call them *silver* in the paper.
  Spot-check `runs/.../labels/silver_alternatives.csv`.
- v2 is only "stronger" where `v2_05`/`v2_06` show it, with Holm-corrected tests across the three seeds.
- The recall gains of round 3 were measured on validation with the real selector; the EM effect of reader v2 and the outlet
  tags was only checked with a tiny stand-in model (no Hugging Face access in the build environment). Real EM comes from your run.
