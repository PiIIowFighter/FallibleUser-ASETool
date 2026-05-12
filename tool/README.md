# FallibleUser local tool (GUI + CLI)

Run everything from the FallibleUser repo root. Flask lives in `tool/app.py` and `tool/cli.py` feeds `prepare_run_commands()` so **task types** share one backend: ReqElicit tasks launch `run_FallibleUser.python`; integrated tasks call `integration_run.py`; rewrite utilities share the same glue.

Bundled helpers: `scripts/sync_external_repos.py` (clone manifests → `external_repos/manifest.json`), `tool/task_types/*`, `tool/integrations/*`. Task-type and integration tables: repository root `README.md`.

Useful REST snippets: `GET /api/task-types`, `GET /api/task-types/<id>/datasets`, `GET/POST /api/gui-config/run/<task_type_id>`, `POST /api/run`, `POST /api/rewrite-example`, `GET /api/rewrite-example-presets` (prefilled CodeClarQA snippets).

The Advanced Run modal persists per task type inside `tool/gui_config/run/<task_type_id>/credentials.json` and `advanced.json` (`credentials.json` is `.gitignore`d—never commit keys). `POST /api/run` optionally sends `credentials: { interviewer?, judge?, user? }`, each with `api_key` / `base_url` / `model`. ReqElicit needs all three roles; ClarifyGPT uses **interviewer + user** (interviewer drives askcq/synthesize, user drives Fallible rewriting). Most other integrations only need `user`. Scripts fall back to `--api-key` whenever a per-role key is omitted.

## Install deps

```bash
pip install -r requirements.txt
```

## Start the web GUI

```bash
python tool/app.py
```

Open <http://127.0.0.1:5000> in a browser.

Linux / macOS shortcut:

```bash
bash tool/run.sh
```

Windows uses the same `python tool/app.py`.

## Code clarification Q&A (CodeClarQA)

- **Data**: `tool/datasets/code_clarification__codeclarqa/final/gen_code_{train,val,test}.json`, matching upstream `gen_dataset.py` (`src` concatenates descriptions + multi-turn Q/A with `</s>`; `tgt` is reference code). Companion `clarQ_*.tsv` files annotate metrics rows with `type` / `keyword` (matched by `text` + `question`).
- **Optional exporter** (expand to list JSON that FallibleUser ingests easily):  
  `python scripts/import_codeclarqa_for_fallible.py --in tool/datasets/code_clarification__codeclarqa/final/gen_code_test.json`
- **GUI**: selecting **Code clarification Q&A** shows the `ui_preset` blurb. Results highlight `code_generation_evaluation`: by default each run LLM-generates code from the sampled Fallible answers and compares `exact_match` / `gen_len` against `reference_code` (no hand-written prediction file). Supply `--codeclarqa-predictions` to merge JSONL predictions (rows with `task_id` skip regeneration). Use `--no-codeclarqa-codegen-eval` or uncheck the advanced flag to save calls. Clarification metrics still include `overall_evaluation`. sacrebleu/CodeBLEU stay `null` unless an upstream harness is wired in.
- **Rewrite Example**: with that task type selected, the three “load example” buttons prefer `gen_code_train.json` (fallback `gen_code_test.json`) via `GET /api/rewrite-example-presets`; generation requests inherit the active task type.

## Code requirement clarification (ClarifyGPT)

- **Data**: prefer `tool/datasets/code_requirement_clarification__clarifygpt/clarifygpt_mbpp_pipeline.jsonl` (one JSON object per line with `prompt`, `candidate_codes`, `askcq_frozen`, `oracle_answercq_raw`, …). Legacy `clarifygpt_prompt_items.json` still normalizes into the pipeline shape.
- **Flow**: `integration_run` with `task_type=code_requirement_clarification__clarifygpt` loads `external_repos/ClarifyGPT/src/prompt/prompt_mbpp.py`, runs askcq → optional Fallible answercq → `parse_clarification_mbpp` / `refine_prompt_clarify` → synthesize. Metrics include `clarifygpt_trace` + `clarifygpt_evaluation`.
- **MBPP pass@k**: if `--mbpp-source-jsonl` is blank, the runner falls back to `tool/datasets/code_requirement_clarification__clarifygpt/mbpp_source_demo.jsonl` (official MBPP assertions for the bundled tasks). Supply a full MBPP jsonl to override. Windows executes tests in a subprocess (no `SIGALRM` dependency).
- **GUI**: advanced options expose ClarifyGPT/MBPP knobs; results render the askcq / answercq / synthesize panels.

## Shared GUI + CLI defaults

When `--mode`, `--exp`, and `--tree-path` are **not** overridden, `python tool/cli.py run` matches the web Run card:

- `--mode`: `sample` (ties to the sample-size control)
- `--exp`: `dfs_init_ctx_gate`
- `--tree-path` omitted (resolved inside `run_FallibleUser.python`)

Explicit CLI flags win. `--unclear-error-level custom` must include `--unclear-weights a,b,c` whose components sum to `1`.

## CLI examples

Minimal run (mirrors GUI defaults + API key/model/data path):

```bash
python tool/cli.py run --data-path data/test.json --api-key sk-...  --model gpt-5.2
```

Forward every flag to the underlying driver:

```bash
python tool/cli.py run --mode test --unclear-error-level high --model gpt-5.2
```

Custom weight triple:

```bash
python tool/cli.py run --unclear-error-level custom --unclear-weights 0.35,0.35,0.3 --data-path data/test.json --api-key sk-... --model gpt-5.2
```

Showcase the three rewrite templates:

```bash
python tool/cli.py showcase --mode top3 --model gpt-5.2
```

Inspect recent artefacts:

```bash
python tool/cli.py list-results
python tool/cli.py inspect-metrics --path tool/output/<task_type>/metrics/your_file.json
python tool/cli.py inspect-conversation --path tool/output/<task_type>/conversation/your_file.json
```

Call integrations directly:

```bash
python -m tool.integration_run --task-type code_requirement_clarification__clarifygpt --mode sample --sample-n 2 --api-key sk-... --user-model gpt-4o-mini
python -m tool.integration_run --task-type code_clarification__codeclarqa --mode test --api-key sk-... --user-model gpt-4o-mini
```

## Environment variables (TrueSim compatible)

Precedence: explicit CLI args > `TRUESIM_*` > defaults embedded in the Python entrypoints (GUI/CLI inject env for child processes).

PowerShell:

```powershell
$env:TRUESIM_API_KEY="sk-..."
$env:TRUESIM_BASE_URL="https://api.chatanywhere.tech/v1"
$env:TRUESIM_MODEL="gpt-5.2"
```

bash / zsh:

```bash
export TRUESIM_API_KEY="sk-..."
export TRUESIM_BASE_URL="https://api.chatanywhere.tech/v1"
export TRUESIM_MODEL="gpt-5.2"
```

`OPENAI_API_KEY` is accepted as a backup API key name.

## Outputs & job metadata

Each task type writes under `tool/output/<task_type>/…`:

- `metrics` — evaluation JSON
- `conversation` — dialogue JSON (ReqElicit + integrations)
- `showcase__unclear_rewrites/cases` — showcase `.jsonl`
- `jobs` — background logs (`*.log`) + metadata (`*.json`)

Static clarification trees (`Typo_Tree`, `LLMTree`, …) still live under `output/save_tree` (TypoAgent defaults) and are **not** copied into `tool/output`.

### Job redaction & optional purge

- Serialized commands mask any `--*-api-key` (and a few token-like flags) as `<redacted>`.
- Set before launching the GUI if you want zero disk retention:
  - `FALLIBLE_TOOL_PURGE_JOB_META=1` deletes per-job `*.json` metadata after completion (in-memory state may still show the last run).
  - `FALLIBLE_TOOL_PURGE_JOB_LOG=1` deletes `*.log` files (browser refresh loses history).

PowerShell: `$env:FALLIBLE_TOOL_PURGE_JOB_META="1"`

## Datasets, drivers, and external repos

- Evaluation drivers **always** ship in-tree: `run_FallibleUser.python` (ReqElicit) and `tool/integration_run.py` (CodeClarQA / ClarifyGPT), orchestrated by `tool/task_runner.prepare_run_commands()`.
- Default dataset coverage + external-repo expectations: see the “Integration status and evaluation flow” section in the repository root `README.md`.
- Canonical clone URLs / paper ordering: [external_repos/manifest.json](../external_repos/manifest.json) (refresh via `python scripts/sync_external_repos.py`).
- Optional: `python scripts/sync_external_repos.py`.

## Notes

- Core Gym / judge behaviour is defined by the existing Python modules; this tool layer only launches and surfaces results.
- `pre_judgement` governs generation/injection heuristics; `qa_judgement` feeds the published strict QA metrics.
