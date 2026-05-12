# FallibleUser ASE Tool

This repository ships the **all-in-one local FallibleUser tool**: configure and launch multiple evaluation `task_type`s from a **Web GUI** (Flask) or **CLI**, rewrite clear user/oracle answers into subtly ambiguous replies, and run strict QA metrics. Coverage includes requirements elicitation (ReqElicitGym), code clarification Q&A (CodeClarQA), and a ClarifyGPT-style multi-stage clarification pipeline.

Gym and algorithm code live under `ReqElicitGym/`, `TypoAgent/`, `run_FallibleUser.python`, and `tool/integration_run.py`. **This repo emphasizes the Tool layer**: `tool/app.py`, REST APIs, the task registry, datasets, and run output layout.

Long-form CLI recipes, REST snippets, per-task GUI notes, and environment variables are in `tool/README.md` (same repository).

## Component map

| Path | Role |
|------|------|
| `tool/app.py` | Web UI and JSON API (task list, runs, results, etc.) |
| `tool/cli.py` | CLI entrypoint (shared run payload builders with the GUI) |
| `tool/jobs.py` | In-memory job manager; subprocess runs; redacts API keys in stored metadata |
| `tool/task_runner.py` | Routes runs to `run_FallibleUser.python` or `tool.integration_run` |
| `tool/task_types/` | Per–`task_type` adapters and bundled data hints |
| `tool/datasets/` | Datasets managed from the GUI |
| `tool/output/<task_type>/` | Per-task metrics, conversations, job logs |
| `tool/gui_config/run/<task_type>/` | Saved advanced options and credentials |
| `tool/static/` | `index.html`, `app.js`, `styles.css`, `i18n.js` |
| `tool/utils.py` | Run command builders, dataset listing, safe paths for outputs |
| `external_repos/` | Vendored upstream trees (e.g. ClarifyGPT); MBPP alignment and `prompt_mbpp` paths depend on this layout |
| `scripts/sync_external_repos.py` | Optional shallow clones/updates and `manifest.json` refresh |
| `prompt/unclear/` | Unclear-injection prompt templates (`unclear_general.txt` and per-error supplements) |
| `showcase/` | Offline unclear-rewrite demo scripts |

Outputs and uploads are constrained by path safety helpers in `tool/utils.py`.

## Quick start

```bash
pip install -r requirements.txt
```

**Start the GUI** (from the repo root):

```bash
python tool/app.py
```

Or `python -m tool.app`, then open the localhost URL printed in the terminal (often `http://127.0.0.1:5000`).

**ReqElicit driver (requirements elicitation)**:

```bash
python run_FallibleUser.python --mode test
```

**Integrated task example**:

```bash
python -m tool.integration_run --task-type code_requirement_clarification__clarifygpt --mode test
```

On Linux/macOS you can use `bash tool/run.sh` when present.

---

## Task types (overview)

| `task_type_id` | Paper | Upstream repo | User interaction unit | Fallible target | Metrics (summary) | Status |
|----------------|-------|---------------|------------------------|-----------------|-------------------|--------|
| `requirements_elicitation__reqelicitgym` | ReqElicitGym / ReqElicitBench | `https://github.com/jdm4pku/ReqElicitBench` | Interview stakeholder answer | Oracle user utterance rewrite | IRE/TKQR/ESR-style tables plus strict QA | Supported (native `run_FallibleUser.python`) |
| `code_clarification__codeclarqa` | ACL 2023 Code clarification | `https://github.com/UKPLab/codeclarqa` | Clarification answer for under-specified codegen | Clarification completeness | Completeness / strict hit rates | Supported; sample under `tool/task_types/code_clarification__codeclarqa/data/`; full upstream data via project README |
| `code_requirement_clarification__clarifygpt` | ClarifyGPT | `https://github.com/ClarifyGPT/ClarifyGPT` | askcq → answercq → refine → synthesize | Fallible user answers to CQs | Strict slots + optional MBPP exec (with source jsonl) | Supported: `clarifygpt_mbpp_pipeline.jsonl` + `tool/integrations/clarifygpt_runner` |

**Clone list and paper metadata** are recorded in `external_repos/manifest.json` (refresh with `python scripts/sync_external_repos.py` when that script is present).

---

## Integration status and evaluation flow

Each **Run Evaluation** job uses **one** task type. Default datasets are exposed in the GUI via `GET /api/datasets?task_type=…`.

**Tool run outputs** (metrics, conversations, job logs from the Web/CLI runners) default to **`tool/output/<task_type>/…`**. Clarification **trees** (`Typo_Tree`, `LLMTree`, …) typically live under **`output/save_tree`** at the repo root (not under `tool/output`).

| Task type id | Default / bundled datasets (repo root) | In-repo evaluation code | External / paper repo |
|--------------|----------------------------------------|-------------------------|------------------------|
| `requirements_elicitation__reqelicitgym` | `tool/datasets/*.json`, `data/test.json`, `ReqElicitGym/data/test.json` | `run_FallibleUser.python` via `tool/task_runner.py` → `tool/utils.build_run_command` | ReqElicitBench optional under `external_repos/`; Gym + data already under `ReqElicitGym/` |
| `code_clarification__codeclarqa` | `tool/datasets/code_clarification__codeclarqa/final/gen_code_test.json` (then val/train); optional `python scripts/import_codeclarqa_for_fallible.py --in …/gen_code_test.json` | `python -m tool.integration_run` via `build_integration_command` | codeclarqa |
| `code_requirement_clarification__clarifygpt` | `tool/datasets/code_requirement_clarification__clarifygpt/clarifygpt_mbpp_pipeline.jsonl` (legacy `clarifygpt_prompt_items.json`) | `tool/integration_run.py` (ClarifyGPT branch) | ClarifyGPT; needs `external_repos/ClarifyGPT/src/prompt/prompt_mbpp.py` |

**Supported task notes (datasets and drivers)**

- **`requirements_elicitation__reqelicitgym`**: Bundled ReqElicitGym data; native path via `run_FallibleUser.python`.
- **`code_clarification__codeclarqa`**: Paper-style JSON under `tool/datasets/code_clarification__codeclarqa/final/` (`gen_code_{train,val,test}.json`, optional `clarQ_*.tsv`). Fallback samples in `tool/task_types/code_clarification__codeclarqa/data/`.
- **`code_requirement_clarification__clarifygpt`**: Pipeline JSONL as above; multi-stage `integration_run` + `tool/integrations/clarifygpt_runner.py`; optional MBPP execution when `--mbpp-source-jsonl` is set.

**If something is missing:** run `python scripts/sync_external_repos.py` (optional) or add files under `tool/datasets` or the task-type `data/` folders. Exact `git clone` lines live in `external_repos/manifest.json`.

**CodeClarQA metrics UI:** For `code_clarification__codeclarqa`, the web Metrics view uses a dedicated layout: clarification aggregates, CodeClarQA-style codegen keys (often **N/A** unless you run upstream `evaluate_module/eval_t5.py` separately), and a clarQ-style detail table (`text`, `type`, `keyword`, `question`, oracle/fallible answers, `strict_hit`, `reference_code`). The API summary sets `results_view: "codeclarqa"`.

**Not enabled as task types (placeholder)**

| Reference | Intended `task_type` id | Reason |
|-----------|-------------------------|--------|
| Talk2Code | `user_stratified_code_dialogue__talk2code` | Awaiting verified official repo + dataset under `external_repos/` after clone. |
| Ambiguity in visualization codegen | `visualization_goal_refinement__ambiguity_vis_codegen` | Awaiting verified artifact; do not substitute unrelated papers. |

The `mint-bench` repo may appear in `scripts/sync_external_repos.py` for local inspection only; it is **not** mapped to a FallibleUser task type.

---

## Error types (Fallible / unclear injection)

These definitions anchor `prompt/unclear/`, strict judging, and related GUI copy.

**slot_omission** — The user omits at least one key slot, constraint, or required detail targeted by the system question. The reply may still sound helpful but cannot fully satisfy what was asked.

**specificity_reduction** — Important slots remain, but concrete verifiable values become vague high-level wording so exact originals cannot be reconstructed.

**referential_ambiguity** — Explicit entities or constraints are swapped for vague pointers (for example charts or APIs reduced to “that panel”). Clarification must resolve referents, not only broad generalities.

---

## Credentials and API access

Typical precedence: **JSON body / GUI fields** → **environment variables** (e.g. `TRUESIM_API_KEY`, `OPENAI_API_KEY`) → **defaults in `run_FallibleUser.python`** (do not keep production secrets there).

The GUI “Advanced run” panel persists per-role settings under `tool/gui_config/run/<task_type_id>/credentials.json` (listed in `.gitignore`; never commit real keys).

The repo includes **`credentials.json.example`** next to each task folder—copy to `credentials.json` and fill in values. **Do not push files with live API keys to a public remote.**

## Pre-publish checklist (GitHub or any public host)

Your working tree may still contain:

- Real `**/credentials.json` files  
- Historic runs under `tool/output/` or root `output/` with absolute local paths in logs/metrics  
- Other machine-specific metadata  

**Before publishing:** remove or replace credential files, scrub sensitive artifacts, and run `python tool/check_push_safety.py` on what you intend to commit (or search the tree for long `sk-` tokens and `Users\`-style paths). Rotate any key that may have leaked.

## External repos and manifest

Clone URLs and paper metadata are recorded in `external_repos/manifest.json` (generated/updated by `scripts/sync_external_repos.py` when used). This distribution vendors ClarifyGPT-style trees required by `tool/integrations/`; re-run the sync script if you need a full upstream refresh.

## Licensing note

Upstream code and datasets under `external_repos/` remain under their original licenses—read each subproject before reuse.
