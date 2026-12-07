# DARE-RAG

DARE-RAG is a research notebook project for retrieval-augmented generation under source failure. It compares retrieval baselines with a proposed method that selects evidence to preserve answer support when a source group is removed.

> **Research status:** Smoke mode uses fixtures and is only a workflow check. It is not benchmark evidence. Review the data, annotations, validation gates, and limitations before interpreting research-mode results.

Code and notebooks are in `notebooks/`; settings and run order are in `configs/`; downloaded data is in `data/raw/`; generated artifacts go under `runs/`. Generated data and run outputs are excluded from Git.

## Architecture

```text
Corpus/questions -> Source groups/scenarios -> Chunking + hybrid retrieval
                                                       |
                                                       v
                                              Candidate evidence pool
                                                /             \
                                               v               v
 Baselines: BM25, dense, hybrid,           SCEE -> DSECN -> RGRN
 source-diverse, MMR                           |           |
          |                                     \         /
           +----------------------------> Shared answer reader
                                                       |
                                                       v
                                            Evaluation + validation
```

Counterfactual source-group removal provides training signal to DSECN. SCEE represents source-aware evidence; DSECN scores support `S(E)` and resilience `R(E)`; RGRN selects within a fixed budget. All methods use the same reader.

## Quick start

Requires Python 3.12 and `uv`.

```powershell
uv python install 3.12
uv sync --locked
uv run --locked python -m ipykernel install --user --name dare-rag-py31210 --display-name "Python 3.12.10 (dare_rag)"
$env:DARE_RAG_MODE = "smoke"
uv run --locked jupyter lab
```

Set `$env:DARE_RAG_MODE = "research"` before launching for the configured dataset and models. Smoke mode uses fixtures and is only a workflow check, not benchmark evidence. Select the **Python 3.12.10 (dare_rag)** kernel.

## Workflow

`configs/notebook_order.json` is authoritative. Run `run_all.ipynb` for the full workflow with resume, or follow these manual stages (paths are relative to `notebooks/`):

1. **Once, without `DARE_RAG_SEED`:** setup, data, annotation, retrieval, then `08_tests/17_target_positivity_audit.ipynb` (review this gate before training); shared helpers, reader calibration, and baselines `05a`-`05e`.
2. **For each seed** (for example `42`, `43`, `44`): architecture `06`-`09`, training and tuning `10`/`10a`, inference `10b`, experiments, then tests `13`, `15`, and `14` (pipeline validation last).
3. **After all seeds:** unset `DARE_RAG_SEED` and run `07_experiments/12b_seed_aggregation.ipynb`.

Optional: `10c` LangGraph, `11d` lightweight comparison, `16` orchestration tests, and `18` paper figures. See [research phases](docs/PHASES.md).

## Outputs and docs

Shared artifacts: `runs/<mode>/`; per-seed artifacts: `runs/<mode>/seed_<seed>/`; aggregates: `runs/<mode>/aggregate/`; downloaded data: `data/raw/`.

See the [codebook](docs/CODEBOOK.md) for artifact and metric definitions, the [development guide](docs/DEVELOPMENT_GUIDE.md), [research protocol](docs/RESEARCH_PROTOCOL.md), [project structure](docs/PROJECT_STRUCTURE.md), and the [notebook order](configs/notebook_order.json).
