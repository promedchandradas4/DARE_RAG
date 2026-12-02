# DARE-RAG

## DARE-RAG conference run (ICMI 2027)
DARE-RAG learns support under leave-one-source-out removal and selects evidence that keeps the most support if any one source group fails. The proposed method key is `dare_rag`; project environment variables use the `DARE_RAG_` prefix. Legacy `SFR_*` environment variables are accepted as fallbacks for existing scripts. Label `dare_rag` as DARE-RAG in tables.

1. Research: `$env:DARE_RAG_MODE = "research"`, run `execution_order` in `configs/notebook_order.json` top to bottom. Check `metadata/target_positivity.json` (notebook 17) before trusting training.
2. Smoke (optional): set `$env:DARE_RAG_MODE = "smoke"` before launching Jupyter to use fixtures instead of real data.
3. Seeds: repeat step 1 with `$env:DARE_RAG_SEED = "42"`, then `"43"`, then `"44"`, each in a fresh kernel.
4. Unset `DARE_RAG_SEED` and run `07_experiments/12b_seed_aggregation.ipynb` for Table I, II and III (`runs/<mode>/aggregate/`).

Conference settings in `configs/research.json`: `trained_ablations` = ["no_counterfactual"], `eval_ablations` = ["no_counterfactual", "support_greedy", "no_adaptive"], `mmr_lambda` = 0.7. Restore the full ablation list for the extended study. See `docs/PHASES.md`.

## Architecture background

V4 Research Ready is the scientific base. V5 torch-free contributes selected diagnostics, content-only dependency supervision, robustness statistics, optional graph orchestration and an optional probabilistic comparator. The PyTorch SCEE/DSECN gated architecture, four loss terms, counterfactual training and RGRN marginal-resilience selection remain. This is a smoke-tested prototype, not publication-validated results. See `docs/MERGE_REPORT.md`.

## Windows PowerShell: primary locked environment

```powershell
uv python install 3.12
uv lock --check
uv sync --locked
uv pip check
uv run --locked python -m ipykernel install --user --name dare-rag-py31210 --display-name "Python 3.12.10 (dare_rag)"
$env:DARE_RAG_MODE = "research"
uv run --locked jupyter lab
```

Run the notebooks in `configs/notebook_order.json` → `execution_order`, with the selected kernel, top to bottom. With no `DARE_RAG_MODE` or legacy `SFR_MODE` override, `configs/research.json` selects research mode; it downloads the pinned dataset revision and configured HF models. Full real-data run not tested. To use smoke mode instead, set `$env:DARE_RAG_MODE = "smoke"` before launching Jupyter. Smoke uses fictional data, hashing vectors, fixture rankings and fixed fixture answers, not benchmark performance. All notebooks can be executed with separate namespaces. The default generator is unchanged FLAN-T5-base.

Do not reuse old V4 checkpoints or outputs: extract into a fresh directory. `runs/smoke` and `runs/research` separate. Raw data in `data/raw`. Review annotation CSVs before training and rerun annotation after editing. `dependency_supervision` defaults to `proxy` (same-group labels); set `reviewed` only after independent dependency pairs are approved in `dependency_review.csv`, with 0/1 votes from both reviewers. Unknown dependency pairs are excluded from dependency BCE in reviewed mode. Source-group labels remain operational failure masks, not proven causal dependency. Alternative review remains document-level, not fact-level.

## Optional modules (three notebooks)

- `10c_langgraph_workflow.ipynb`: wraps the existing RGRN policy with StateGraph and tests fixture equivalence. No new stopping rule or LLM agent. `16_orchestration_validation.ipynb` adds regression checks.
- `11d_lightweight_comparison.ipynb`: V5-inspired logistic cosine relevance + MAX/noisy-OR with the common V4 groups, rankings and generator. Not an exact V5 port or an answer-sufficiency probability. Saves separate predictions, does not alter main comparison.
- Run optional notebooks after the main sequence. If adding optional outputs, rerun statistics and pipeline validation to refresh the manifest.

LangGraph (1.2.4) is part of the locked environment, so `10c` and `16` run for real (no skip in research mode). No full LangChain stack is needed by these notebooks.

Optional OpenAI-compatible chat-completions generator (not tested against a live endpoint): set `DARE_RAG_GENERATOR_URL` to your trusted full chat-completions URL and `DARE_RAG_GENERATOR_MODEL` to the deployed model identifier; optionally set `DARE_RAG_GENERATOR_API_KEY` via environment. It sends retrieved evidence and query to that endpoint, so use only an authorized endpoint. Use identical settings for every model. Never change generator mid-run. Default remains local FLAN-T5; no verifier added to avoid confounding. Endpoint mode has different prompt/truncation behavior, so report it separately.

## Training-seed sensitivity

Set `$env:DARE_RAG_SEED = "43"` (and separately 42/44 etc.) before launching a new notebook session and rerun the full main sequence. Each run writes to `runs/<mode>/seed_<seed>/`. The dataset split seed stays at the configured `seed` (42), only training seed is overridden. Review/approved annotation files must be copied consistently to each seed run and regenerated by annotation before training. Results aggregation across seeds is not automated. Single default run remains provisional.

## Scope and documentation

`pyproject.toml` / `uv.lock` are the author's own `dare_rag` project (Python >=3.12, pinned by `.python-version` to 3.12.10) plus the packages V4.1 needs (torch, transformers, sentence-transformers, faiss-cpu, rank-bm25, scikit-learn, scipy, matplotlib, huggingface-hub, sentencepiece, numpy, pandas, nbformat, packaging, jupyterlab, tqdm). All 237 original locked packages keep their versions except click, hf-xet and huggingface-hub (minor bumps required by sentence-transformers/transformers). Verified on Linux, Python 3.12: `uv lock --check`, `uv sync --locked`, `uv pip check`. Windows not tested. `docs/VALIDATION.txt` records actual local checks. `docs/SOURCE_MAPPING.json` and `docs/MERGE_REPORT.md` explain selective integration. Original exact RQ/RO/RC and 20-paper list were not available, so they are not reconstructed. No fabricated results or citations.
