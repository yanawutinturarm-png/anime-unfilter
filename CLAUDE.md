# anime-unfilter

Restores heavily filtered / edited anime images (fan art and screenshot edits from
Pinterest). Order of attack: **reverse search first, analytic inversion second,
generative reconstruction only where information is truly lost.**

Full plan: `docs/PLAN.md`. Filter reference: `docs/taxonomy.md`.
Prompts per phase: `docs/prompts.md`. Progress log: `docs/progress.md`.

## Owner
- Solo developer, part-time. Explain non-obvious math in short comments.
  Code, comments and docs in English.
- Free and offline by default: nothing leaves the PC unless the owner passes `--online`
  (trace.moe / SauceNAO) or runs `unfilter fetch-model` (one-time model download).
  No other cloud APIs, no paid services.

## Environment
- Python 3.12 via `uv`; run everything with `uv run ...`.
- GPU: NVIDIA RTX 50-series (Blackwell, sm_120). PyTorch must be a CUDA 12.8+ build
  (stable >= 2.7 from https://download.pytorch.org/whl/cu128).
- NEVER install GPU packages yourself (torch, xformers, flash-attn, bitsandbytes).
  Propose the exact commands; the owner runs them.
- NEVER install xformers or let any dependency replace torch. After adding any
  dependency run `uv run python scripts/check_env.py` and confirm `sm_120` is listed.
- torch is the `gpu` extra in pyproject (cu128 index pinned). Owner installs it with
  `uv sync --extra gpu`. Claude adds deps with `uv add --no-sync <pkg>`, then `uv run ...`
  (installs without removing anything); never a plain `uv sync` (it removes torch).
  Any package that needs torch goes in the `gpu` extra.
- ComfyUI runs as a SEPARATE server in its own env at http://127.0.0.1:8188.
  Talk to it only through `src/unfilter/generative/comfy_client.py`.

## Commands
- Tests: `uv run pytest -q` (GPU tests marked `@pytest.mark.gpu`, skipped by default)
- Lint/format: `uv run ruff check . --fix && uv run ruff format .`
- Benchmark: `uv run python scripts/bench.py --n 50`
- Contact sheet: `uv run python scripts/contact_sheet.py <run_dir>`

## Architecture rules
- Images inside the pipeline: float32 RGB in [0, 1], shape (H, W, 3).
- Every stage is pure: `(img, FilterReport) -> (img, FilterReport)`.
- Every inverse module has a matching synthetic filter in `synth/` and a
  round-trip test (`clean -> filter -> inverse ≈ clean`).
- Detectors return `Detection(type, params, confidence, mask)`. Never silently guess:
  low confidence must be visible in the report.
- Pixels that cannot be recovered go into `report.lost_info_mask`. Generative stages
  may only touch pixels inside that mask (plus feathering).
- Invert filters in REVERSE order of application.
- Save intermediate images of every stage to `runs/<timestamp>/NN_<stage>.png`.

## Workflow rules
- Any task touching more than 2 files: propose a plan first and wait for approval.
- TDD: write the failing synthetic round-trip test first, run it, show it fails,
  then implement.
- After any image-processing change: run tests, generate a contact sheet in `runs/`,
  OPEN the PNG yourself and describe visible artifacts before saying "done".
- One task = one module + its tests. Do not start the next module unasked.
- Never commit `data/`, `runs/`, model weights, or any copyrighted image (the one exception,
  chosen by the owner: `docs/images/app.png`).
- At the end of every task append 3–5 lines to `docs/progress.md`
  (date, what was done, numbers, what's next).

## Ethics (hard rules)
- Never implement watermark, signature, or artist-credit removal. Exclude such
  regions from masks and warn the user.
- Always surface artist/source credit found by reverse search.
- Exported images get PNG metadata `unfilter:restored=true` and list which regions
  were AI-generated.
