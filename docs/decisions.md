# Decisions

Short ADRs: context · decision · consequences. Newest at the bottom.

## ADR-001 · 2026-10-21 · torch lives in the `gpu` extra, pinned to the cu128 index
- **Context:** `uv pip install torch` is invisible to the lockfile, so a plain `uv sync`
  (exact by default) deletes it. Worse, any later dependency that needs torch would make uv
  fetch torch from PyPI, which on Windows is the CPU-only wheel, silently replacing the CUDA
  build.
- **Decision:** `torch` / `torchvision` are declared in `[project.optional-dependencies] gpu`
  and sourced from an explicit `pytorch-cu128` index. Resolution is limited to win32 + linux
  (the cu128 index has no macOS wheels). Locked: torch 2.11.0+cu128, torchvision 0.26.0+cu128.
- **Consequences:**
  - Owner installs with `uv sync --extra gpu`. Never run plain `uv sync` once torch is in.
  - Claude only uses `uv run` (inexact sync: never removes packages, never installs extras).
  - Future torch-dependent packages (lpips, ultralytics, ...) go in the `gpu` extra too.
  - `scripts/check_env.py` fails if a CPU-only torch sneaks in while an NVIDIA GPU is present.
  - (Phase 1) `uv add` may sync exactly too, so new deps are added with `uv add --no-sync`.

## ADR-002 · 2026-10-21 · Reverse search: thresholds, variants, empty-crop skip
- **Context:** trace.moe matches an MPEG-7 ColorLayout (8x8 average colors of the whole
  frame). Free tier: 100 searches / rolling 24 h, one at a time. In the live check on the 3
  samples nothing scored >= 90%; a crop that was 80% black matched an unrelated dark frame at
  87.3%.
- **Decision:**
  - FOUND = trace.moe >= 0.90 (the API docs' guidance) or SauceNAO >= 80%. Lower hits are shown,
    labelled "low", never used as credit.
  - All 4 variants go to trace.moe one by one; only the full image goes to SauceNAO (quota).
  - Crop variants that are > 60% near-black/white are not searched (reason shown in the report).
  - Successful responses are cached by sha256 of params + exact bytes, so repeats are free.
- **Consequences:** the whole-image ColorLayout means crops and grayscale rarely beat a
  lightly filtered full frame; for heavily filtered edits expect NOT FOUND and fall through to
  the restore pipeline. Re-run search after `unfilter restore` (PLAN.md section 5, step 5).

## ADR-003 · 2026-10-21 · Offline by default + local frame index, FOUND = similarity AND margin
- **Context:** the owner wants it free and on this PC only (no SauceNAO signup). Reverse search
  over the whole internet cannot be local, but search over anime files the owner has can be.
  Calibrated on the owner's Cyberpunk: Edgerunners files (10 episodes, 261 min).
- **Decision:**
  - `unfilter search` is offline unless `--online`; no HTTP client is created otherwise. The
    only other online step is `unfilter fetch-model` (DINOv2-small, ~90 MB, Apache-2.0, once).
  - Index: 1 frame/s (ffmpeg, NVDEC), drop held frames (mean pixel change < 0.015), DINOv2
    vector of full frame + left/center/right squares, fp16 shards. Edgerunners: 44,056 vectors,
    34 MB, 7.5 min to build (~45 s per episode). No pictures stored.
  - FOUND = similarity >= 0.84 AND a lead of >= 0.08 over the best scene from any other place
    (other file or > 10 s away). PROBABLE = lead >= 0.03, shown with a side-by-side image, never
    used as credit. Similarity alone fails: unrelated anime frames often score 0.80-0.90.
- **Evidence** (`scripts/eval_local_index.py`, 174 frames x 8 edits = 1392 searches; 26 more
  frames left out as repeated shots: credits, OP/ED):
  - recall@1 per edit: none 82%, tint 83%, grayscale 80%, square crop 74%, grain 81%, color
    blocks 83%, crop+tint+grain 64%, **tight crop (30-45% of frame height) 20%**.
  - Similarity alone needs T = 0.96 for 99% precision (finds 14%); margin alone M = 0.08 gives
    98.6% (finds 50%); both together give >= 99% precision and find 42%. Lead >= 0.03 alone is
    93% precise (finds 62%) -> PROBABLE.
  - Real samples: #2 -> Episode 6 at 23:56-24:02, checked by eye: the right shot (the teal
    "blocks" are the cyan seat of the original); similarity 0.776, lead 0.045 -> PROBABLE.
    #1 (fan art) and #3 -> low, correctly not credited.
- **Consequences:** a FOUND is trustworthy; PROBABLE needs the owner's eye. Tight close-ups are
  the weak spot: the index only has full-height views. Fix candidate: add smaller views (e.g. a
  3x3 grid of half-height squares) and re-run the eval. Re-calibrate after changing the model,
  views or merge rules.

## ADR-004 · 2026-10-27 · Learned denoiser: SCUNet via spandrel (gpu extra), with gates
- **Context:** non-local means sees grain only at its finest scale. After JPEG, which every real
  upload has gone through, it finds none: on eval_denoise's grain + JPEG crops it gained +0.0 dB.
  So the eva_blocks ceiling (true block undo) stayed at 30.5 dB with 30% of crops passing the
  MVP. Of three models tried (SCUNet real-PSNR, DRUNet with a noise map, FBCNN), SCUNet won: grain
  +8.8 dB median, grain + JPEG +6.3 dB.
- **Decision:**
  - SCUNet (Apache-2.0 weights from the authors' KAIR release, 72 MB) runs through spandrel (MIT),
    which goes in the `gpu` extra.
  - The weights come from `unfilter fetch-model` into data/models/denoise, with a pinned sha256,
    and are loaded with `torch.load(weights_only=True)`. It runs in fp16, in 1024 px tiles
    cross-faded over 64 px.
  - Only its fine-scale change is taken: the picture keeps its own colours above 4 px. On clean
    neon frames it had pulled flat areas by up to 8/255.
  - No pixel may move more than 3 noise sigmas. Otherwise it redraws neon edges, which on faint
    grain cost 5.5 dB.
  - The result is kept only when the noise detector is confident, or when SCUNet took at least
    2.5/255 out of flat areas (the detector's own CONFIDENT level).
  - It is not used on a picture where detect/fft_peaks finds a confident screen or scanlines:
    those are the notch stage's to undo.
  - Without spandrel, CUDA or the weights, or if it fails, the stage falls back to NLM and the
    note says why. `UNFILTER_LEARNED=off` turns it off; tests outside `@pytest.mark.gpu` run
    with it off.
- **Evidence:**
  - eval_denoise, 60 crops:
    - grain: +8.6 dB median, worst −0.1 (NLM +3.8);
    - grain + JPEG: +6.7 dB median, worst +0.0, 25/30 caught (NLM +0.0);
    - no change to 70 clean crops or frames, nor to 60 clean crops saved as JPEG q60–95;
    - a 720p frame takes 0.72 s.
  - eva_blocks ceiling, true block undo after the stage, 100 crops: 3.40 → 2.11 dE00 and
    30.5 → 35.1 dB; 30% → 73% pass the MVP.
  - bench pipeline, n=100 per preset, same code with SCUNet off → on:
    - eva_blocks kept: 20.75 → 21.04 dB, SSIM 0.747 → 0.843, dE00 9.74 → 9.42;
    - neon_halftone unchanged (skipped: screens); cyber_glitch within 0.03 dB;
    - a 1024 px picture through the whole pipeline: 8.4 s.
- **Consequences:** the owner runs `uv sync --extra gpu` and `uv run unfilter fetch-model` once;
  without a CUDA GPU nothing changes. On a picture with both a screen and JPEG'd grain, SCUNet is
  not used: grain the noise detector can't see stays. The 3-sigma limit and the colours it keeps
  cost about 1 dB on eva against raw SCUNet (36.1 dB), traded for no damage on clean pictures.

## ADR-005 · 2026-11-05 · Lost colour comes from around the hole unless a reference lines up
- **Context:** a gray block. With no reference it stayed gray. With one that does not line up,
  `color_transfer` gave each lost pixel the colour that pixels of its brightness have in the
  reference: a coloured rectangle, speckle on grainy faces, and on average worse than leaving it
  gray. MangaNinja, tried for this case, failed its criteria
  (`generative/workflows/manganinja.md`). Moving that guess to meet the real colour at the rim, with
  a plain Laplace offset, removed the rectangle on clean frames, but colours ran across lines.
- **Decision:**
  - A reference lines up: each pixel takes the colour of its own spot, as before. Meeting the rim
    there made sample 2 worse (17.58 to 26.57 dE), because its neighbours are other colour blocks.
  - Otherwise, with or without a reference: colour spreads from around the hole and stops at lines
    (Levin, Lischinski, Weiss 2004). Each lost pixel is the mean of its 4 neighbours, weighted by
    exp(-jump in L\* ^ 2 / (2 x 1.5 ^ 2)) + 1e-4.
    - Links across the block's edge keep the full weight: a lightened block jumps all along it, and
      that is no line. Without this, colour got in as weakly as across real lines.
    - The 4 px around the hole are not read as its rim: block edges are found to about a pixel and
      JPEG smears colour across them, so those pixels can be the block's own gray. With true
      neighbours, JPEG q75 and a mask 1 px off: 7.21 with no gap, 1.43 with this one.
  - A plain `unfilter restore` now does this, by the owner's choice ("Yes, turn it on"), and the note
    calls it a guess. With `--fill` the block still reaches the workflow gray, unless a reference
    lines up: a colouring graph must see what is gray.
  - `blend_invert` now marks a gray block when it is not told which part is untouched. A block
    fitted as gray used to be dropped with the other suggestions, on 30 crops of 80.
  - No pixel of the picture has colour: the reference's colour of brightness, as before. With no
    reference it stays gray and the note says so.
  - Rejected: a weak pull towards the reference's guess, for regions closed by lines. Bench frames
    gained 1.40 to 1.36; eva_blocks lost 11.54 to 13.23.
- **Evidence:** colour alone, CIEDE2000 inside the block with the truth's L\* put in, because this
  stage never touches lightness (a gray block's lightening left undone would hide the rest). "Before"
  used a reference that does not line up: for the clean frames another moment of the scene, for
  eva_blocks the frame of the same episode nearest in time, which may be another scene.

  | Set | Left gray | Before | Now |
  |---|---|---|---|
  | 3 clean frames, a block cut in (the true rim) | 22.6 | 4.3 | 1.3 |
  | Sample 2, another shot of the same man | 15.5 | 18.1 | 12.2 |
  | 71 eva_blocks crops, not used to choose the settings | 15.7 | 16.2 | 12.2 |

  - On the 71, by more than 0.5: better than gray on 47 and worse on 22, better than before on 49
    and worse on 19. On the clean frames LaMa, with no reference, gives 2.7 and MangaNinja 17.2.
  - Clean pictures, told nothing: colour called gone on 1 crop of 150 (a black in-art panel, 3.2 dE
    inside it, hardly visible) and on 0 frames of 40. Samples 1 and 3: not touched by this stage.
  - True gray pixels marked on 80 eva_blocks crops, told nothing: 55% to 88%.
  - `scripts/bench.py --restorer pipeline`, n=30 per preset, before to after: eva_blocks kept 20.26 to
    20.25 dB and 10.51 to 10.56 dE, lost 12.77 to 13.33 dB and 24.45 to 23.42 dE; cyber_glitch and
    neon_halftone unchanged.
- **Consequences:**
  - Nothing says a neighbour's colour is true: an edited neighbour lends its wrong colour, and the
    block comes out wrong but evenly coloured (eva #78: a tan wall next to a teal block comes out
    teal, 33.2 against 17.8 left gray). Told `--untouched`, the blocks stage undoes more of them
    first: on 41 crops with an untouched part, 10.4 to 8.6.
  - A region that does not reach the rim takes what creeps through its lines: it can come out wrong
    or pale (a small patch on ep 3).
  - A strip of the block that the mask missed stays gray: this stage changes only marked pixels.
  - All of this ran with NLM denoising. Pictures denoised by SCUNet were not measured.
  - `--reference` now only matters when it lines up, or when the whole picture is gray.
