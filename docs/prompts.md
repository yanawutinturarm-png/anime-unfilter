# Prompts for Claude Code: how to use

- Start every big task in **plan mode** (`Shift+Tab` until "plan mode on" shows). Read the plan before approving it.
- **One prompt at a time.** When one is done, `git commit`, then `/clear`, then send the next.
- Begin every new session with:

```text
Read CLAUDE.md, docs/PLAN.md and docs/progress.md, then continue with: <task name>
```

---

## Phase 0 — Setup

**0.1 Open the project** (the very first prompt)
```text
Read CLAUDE.md and docs/PLAN.md fully. Summarize the project in 5 bullets so I can
check you understood. Then plan Phase 0: repo skeleton from PLAN.md §6, pyproject.toml
for a `uv` project named `unfilter` (Typer CLI entry `unfilter`, ruff, pytest with a
`gpu` marker skipped by default), .gitignore (data/, runs/, *.pt, *.safetensors),
and scripts/check_env.py. Don't install GPU packages; give me the commands instead.
```
> Builds the repo skeleton. The owner installs torch.

**0.2 check_env**
```text
Write scripts/check_env.py: print python, torch version, torch.version.cuda,
cuda available, device name, get_device_capability(), get_arch_list(); exit non-zero
if an RTX 50 / capability (12,0) GPU is present but 'sm_120' is missing. Also warn if
xformers is importable. Add a test that mocks torch so it runs on CPU-only CI.
```
> Checks that a Blackwell card really works. Run it again after every new package.

---

## Phase 1 — Reverse search

```text
Plan mode. Implement src/unfilter/search/:
- tracemoe.py: POST image to https://api.trace.moe/search (multipart), parse anilist id,
  episode, from/to, similarity; exponential backoff on 402/429; cache by SHA256 in
  ~/.cache/unfilter/; a `quota()` helper calling /me.
- saucenao.py: API key from SAUCENAO_API_KEY env var; return source URLs, author,
  similarity.
- links.py: build ascii2d / IQDB / Google Lens URLs for manual search.
- variants.py: generate search variants (full, least-filtered crop, grayscale,
  center face crop) because heavy color filters hurt trace.moe.
CLI: `unfilter search img.png --json out.json` printing a credit table.
Tests use recorded fake responses — no real network in tests.
```
> The source finder. It searches several variants, because trace.moe often misses pictures with heavy colour edits.

---

## Phase 2 — Synthetic filters + evaluation

**2.1 Filters**
```text
Plan mode. Implement src/unfilter/synth/: one module per filter listed in
docs/taxonomy.md. Each exposes `apply(img, rng, **params) -> FilterResult(img, params,
lost_mask)` and `sample_params(rng)`. Images are float32 RGB [0,1]. Write tests first:
seed determinism, output range, shape, and that lost_mask is non-empty only for lossy
filters. Do the first 6 filters only (rgb_split, halftone, scanlines, grain,
blend_overlay, grayscale_region); stop and show me a contact sheet.
```
> A factory of damaged pictures whose answer is known, for testing. The first 6 only.

**2.2 The rest + chain/presets**
```text
Continue synth: remaining filters from docs/taxonomy.md, then chain.py (random_chain
of 1–5 filters, returns ordered params) and presets.py ('eva_blocks', 'cyber_glitch',
'neon_halftone' as described in taxonomy.md). Show a contact sheet of each preset
next to the sample images in data/real/ and tell me how close they look.
```
> Claude compares by eye how close each preset comes to the 3 real pictures.

**2.3 metrics + bench**
```text
Implement src/unfilter/metrics.py (psnr, ssim, deltaE2000 mean/p95, optional lpips,
all with optional region mask), scripts/bench.py (N synthetic samples per preset,
run pipeline, write runs/<ts>/report.md table) and scripts/contact_sheet.py
(grid: clean | filtered | restored | diff). Tests for metrics on known cases.
```

---

## Phase 3 — Classical inverse (one module at a time, never all at once)

**3.1 Channel alignment**
```text
Task: channel alignment. TDD: write tests/test_inverse_align.py applying
synth.rgb_split with random shifts in [-8, 8] px to 20 fixtures; assert recovered
shifts within 0.5 px and PSNR > 35 dB. Run it and show it fails. Then implement
detect/channel_shift.py (skimage phase_cross_correlation, upsample_factor=10,
R vs G and B vs G) and inverse/align.py (scipy.ndimage.shift). Run tests, make a
contact sheet, open it, report numbers.
```

**3.2 FFT descreen**
```text
Task: FFT descreen. Tests with synth.halftone and synth.scanlines.
detect/fft_peaks.py: log-magnitude spectrum, suppress DC, find periodic peaks and
their mirror pairs, classify scanlines vs halftone lattice. inverse/notch.py: smooth
Gaussian notches per channel, radius as parameter, save a debug spectrum PNG with
peaks marked. Target SSIM > 0.93 and no visible ringing on line art. Then try it on
data/real/1000107874.jpg and show me before/after + spectrum.
```

**3.3 Denoise**
```text
Task: denoise stage. inverse/denoise.py with estimate_sigma-driven strength
(OpenCV fastNlMeansDenoisingColored, optional BM3D if installed). Must preserve
line art: test edge-preservation on synthetic line images. Wire as the first stage.
```

**3.4 Glitch bars**
```text
Task: glitch bars. Tests with synth.glitch_bars (bands 4–60 px tall, shift ±80 px,
optional per-channel). detect/glitch_rows.py: per-row horizontal offset vs median of
neighbour rows using 1D cross-correlation on gradients; change-point segmentation
into bands. inverse shifts bands back and marks wrapped/overwritten pixels in
lost_info_mask. Try on data/real/1000107872.jpg and show the detected bands overlay.
```

**3.5 Color blocks (the heart of the MVP)**
```text
Task (MVP core): color-block inversion, tests with preset 'eva_blocks'.
1) detect/regions.py: axis-aligned rectangles via Hough lines + two-sided color test.
2) inverse/blend_invert.py: per region, least-squares fit of multiply / screen /
   overlay / soft_light / normal+opacity / grayscale, assuming adjacent regions share
   content near borders; pick lowest residual; invert, or write lost_info_mask when
   chroma is destroyed.
3) inverse/color_transfer.py: optional --reference → LAB mean/std + histogram match,
   applied only to chroma-lost regions.
Wire into pipeline.py and `unfilter restore`. Bench 100 samples, write report.md with
ΔE00 and PSNR per region type. Then run on data/real/1000107873.jpg and show me.
```

**3.6 Check the MVP criteria**
```text
Check MVP pass criteria from docs/PLAN.md §7 with bench.py. List which pass/fail and
propose the smallest fixes for failures. Don't implement yet.
```

---

## Phase 4 — Generative (ComfyUI)

**4.1 ComfyUI client**
```text
Plan mode. generative/comfy_client.py: upload image+mask, load API-format workflow
JSON, patch inputs by node TITLE, queue, poll /history, download result, clear error
if server is down. I export workflows myself — tell me exactly which node titles to
set. Add a stage that runs only when lost_info_mask covers > 0.5% of pixels: crop to
mask bbox + padding, run, paste back with feathered blend. Options --seed, --prompt.
```

**4.2 Workflows** (one at a time: LaMa → FLUX.2 klein 4B → Qwen-Image-Edit-2511 → MangaNinja → APISR)
```text
Add workflow support for <MODEL>. Write workflows/<name>.md describing the nodes
I should build and the titles to use. Add a gpu-marked integration test that runs
when the server is up. Run on data/real/1000107874.jpg text mask and show results
for 3 seeds.
```

Prompt for the edit model:
```text
Restore the masked area of this anime frame. Keep the exact line art, face shape,
eye shape and pose. Use the character's official colors from the reference images.
Clean cel shading, no text, no glitch, no halftone, no scanlines, natural anime colors.
```

---

## Phase 5 — Gradio UI
```text
Plan mode. Build src/unfilter/ui/app.py (Gradio Blocks): Search tab (thumbnails +
credit links + copy credit), Analyze tab (editable FilterReport table), Masks tab
(gr.ImageEditor + SAM 3 text prompt + click-to-segment), Restore tab (pick references,
gr.ImageSlider before/after, per-stage gallery, green=recovered / orange=regenerated
overlay toggle), Export (PNG with metadata + report.json + credit.txt). Thin UI: call
pipeline functions only. `unfilter ui` launches it on localhost.
```

---

## Phase 6 — Learned model (optional)
```text
Plan mode. Design a residual restorer (NAFNet-lite or UNet, < 10M params) with a
multi-label filter-classification head, trained on on-the-fly synth.random_chain
pairs (256x256 crops of data/clean). train.py with bf16 AMP, checkpoints,
TensorBoard, eval on the fixed benchmark. Compare against the classical pipeline per
filter type and record results in docs/decisions.md.
```

---

## Phase 7 — Release
```text
Prepare v1.0: README in English (Windows/Linux install, GPU notes,
synthetic-only examples), ETHICS.md, demo GIF made from synthetic images, CHANGELOG.
Verify with git that no data/, runs/, weights or copyrighted image is tracked.
```

---

## Prompts used often
- Check a result by eye: `Open runs/<ts>/sheet.png and describe every visible artifact.`
- When a mistake repeats: `Update CLAUDE.md so this mistake doesn't happen again (keep it short).`
- Before finishing: `Run tests and ruff, update docs/progress.md, then suggest a commit message.`
