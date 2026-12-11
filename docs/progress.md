# Progress log

Append 3–5 lines per task: date · what was done · key numbers · what's next.

## 2026-10-21
- Project planned in claude.ai chat; docs kit created (CLAUDE.md, PLAN.md, taxonomy.md, prompts.md).
- Sample images placed in data/real/ (private, gitignored).
- Next: Phase 0 — prompt 0.1 in docs/prompts.md.

## 2026-10-21 · Phase 0 (prompts 0.1 + 0.2)
- Skeleton from PLAN.md §6 (31 stub modules), pyproject (uv, Typer `unfilter`, ruff, pytest `gpu` marker), uv.lock.
- torch moved into the `gpu` extra pinned to cu128 (ADR-001): lock = torch 2.11.0+cu128 / torchvision 0.26.0+cu128.
- scripts/check_env.py: fails on missing torch, CPU-only build, CUDA < 12.8, no sm_120, driver < 570, failed test kernel; warns on xformers & co.
- Tests: 47 passed, 1 GPU skipped; ruff clean. check_env exits 1 until torch is installed (expected).
- Next: owner runs `uv sync --extra gpu`, then `uv run python scripts/check_env.py` and `uv run pytest --gpu`; then Phase 1 (reverse search).

## 2026-10-21 · GPU env verified
- `uv sync --extra gpu` (Claude ran it at the owner's request): torch 2.11.0+cu128, CUDA 12.8, numpy 2.5.4, pillow 13.0.
- check_env: RTX 5070, capability (12, 0), `sm_120` in arch list, test kernel OK, no risky extensions → RESULT: OK, exit 0.
- `uv run pytest --gpu`: 48 passed. Phase 0 deliverable "check_env passes" met.
- Next: Phase 1 — reverse search (prompt in docs/prompts.md).

## 2026-10-21 · Phase 1 reverse search (1.1–1.6 + live check)
- search/: _http (backoff + cache), tracemoe, saucenao, links, variants; io.load_image; `unfilter search` / `unfilter quota` (ADR-002).
- Tests: 134 passed, 1 GPU skipped, no network (fake fixtures = real response shape, checked live). Ruff clean.
- Live trace.moe on 3 samples (12 of 100 daily searches, no SauceNAO key yet): all NOT FOUND. Best: #2 Eva 45.7% (center; right franchise, not a match), #1 61.4% (grayscale), #3 76.2% (grayscale); full frame ≤ 29%.
- Live check caught 2 bugs, both fixed + tested: 80%-black crop gave a false 87.3% hit (empty crops now skipped); 'é' in a title crashed piped cp874 output.
- Next: owner adds SAUCENAO_API_KEY to .env and re-runs search on samples 1 & 3 (fan art); optional: studio name in trace.moe credit (AniList `studios`). Then Phase 2 (synthetic filters).
- Correction (later the same day): all 3 samples are Cyberpunk: Edgerunners, not Evangelion (owner); the "Eva 45.7%" trace.moe hit was wrong.

## 2026-10-21 · Phase 1b: offline by default + local frame index (ADR-003)
- Owner wants free + local only: search is offline unless `--online`; `unfilter index` (ffmpeg NVDEC + DINOv2-small) and `unfilter fetch-model` (only online step).
- Edgerunners 10 eps / 261 min -> 44,056 vectors, 34 MB, 7.5 min. Eval 1392 edited real frames: recall@1 ~80% per single edit, 64% combo, 20% tight crop.
- FOUND = sim >= 0.84 AND lead >= 0.08 (>= 99% precise, finds 42%); PROBABLE = lead >= 0.03 (~93%). Sample #2 -> PROBABLE Episode 6 23:56-24:02, verified by eye (right shot); #1, #3 -> low (correct).
- Mistakes fixed on the way: a red GPU test got committed (pipe hid the exit code; commits now gated on pytest's exit code); eval's first truth window (2 s) was too strict for long shots.
- Next: tight close-ups (add half-height views, re-run eval) or Phase 2 synthetic filters. Clean source frame for sample #2's restore work: Episode 6 at 23:56-23:58.

## 2026-10-21 · Phase 2.1: first 6 synthetic filters
- synth/: FilterResult(img, params, lost_mask) + registry; rgb_split, halftone, scanlines, grain, blend_overlay, grayscale_region (one commit each, TDD). Params are JSON and replay the exact output.
- lost_mask: rgb_split = edge strip only; blend_overlay = pixels whose gain (1-opacity + opacity * d blend/d a) < 0.15; grayscale_region = the box. Others empty.
- Tests: 246 passed, 6 GPU skipped; ruff clean. Contact sheets (scripts/synth_sheet.py, viz.contact_sheet) on a synthetic image + 2 clean Edgerunners frames in data/clean/ (ep06 23:56 = sample #2's source): all 6 look as intended; dark normal-blend box looks like sample #2's maroon block.
- Fixed on the way: blend opacity capped at 0.9 never produced realistic opaque blocks -> 0.3-1.0.
- Next: Phase 2.2 — remaining taxonomy filters, chain.py, presets (eva_blocks / cyber_glitch / neon_halftone) next to the real samples.

## 2026-10-21 · Phase 2.2: all 21 filters, chain, presets
- +15 filters (one commit each, TDD): hue_shift, invert, curves, oversaturate, color_blend, gradient_map, posterize, chromatic_aberration, vignette, sharpen, bloom, jpeg, glitch_bars, text_overlay, grunge_texture; synth/color.py (HSV, W3C set_lum). chain.py (random_chain 1-5, apply_chain replay); presets.py.
- Tests: 399 passed, 6 GPU skipped; ruff clean. Contract-test picture now has black lines + white highlight (mid-tones only could never show clipping). jpeg lost rule uses luma error (4:2:0 chroma smear is not "lost"); real frame q50/20/8 -> 5/16/26% lost.
- Presets vs real samples (scripts/preset_sheet.py, on ep06 23:56 = sample #2's source): eva_blocks close (layout + palette right; gray blocks too rare, multiply too dark, no JPEG step); neon_halftone medium (text/dots/scanlines right, periodic peak 486-691 vs 532; far too dark, RGB ghosting too weak); cyber_glitch weakest (palette right, grunge blotches look like camouflage, black share 0.27-0.37 vs 0.55).
- Next: tune presets (eva: more/lighter gray, lighter multiply, final jpeg q60-85; neon: brighten/bloom, bigger split; cyber: cracks not blotches, threshold-like black) and re-run the sheet, then Phase 2.3 (metrics, bench, contact_sheet.py).

## 2026-10-21 · Preset tuning (same 3 seeds, ep06 23:56 square crop)
| preset · measure | real | before | after |
|---|---|---|---|
| eva · saturation | 0.39 | 0.53–0.67 | **0.31–0.45** ✓ |
| eva · dark share | 0.10 | 0.22–0.30 | 0.16–0.28 (source hair is dark) |
| eva · gray share | 0.24 | 0.02–0.16 | 0.34–0.45 (overshoots now) |
| eva · periodic peak (JPEG blocks) | 161 | 50–73 | **105–137** ✓ |
| cyber · dark share | 0.55 | 0.27–0.37 | **0.51–0.60** ✓ |
| cyber · saturation | 0.56 | 0.47–0.55 | 0.26–0.33 (HSV saturation of near-black is unstable; misleading measure) |
| neon · dark share | 0.045 | 0.36–0.43 | **0.02–0.09** ✓ |
| neon · saturation | 0.69 | 0.82–0.84 | **0.68–0.74** ✓ |
| neon · periodic peak | 532 | 486–691 | 749–815 (dots show more once brightened) |
- By eye: eva seeds 0/2 now have the sample's layout (bright gray face block, maroon/red side, teal bottom); cyber is a black-dominant poster with yellow/white, thin cracks, glitch bars; neon is bright with a wide ghosted double image. Stopped after one small extra adjustment (gray weight, halftone strength) to avoid fitting one picture each.
- Next: Phase 2.3 (metrics, bench, contact_sheet.py).

## 2026-10-21 · Phase 2.3: metrics, bench, contact sheet (baseline)
- metrics.py: psnr / ssim / delta_e (CIEDE2000 mean + p95) with region masks, region_report kept vs lost; CIEDE2000 checked against Sharma et al. (2005) pairs; lpips returns None (needs an online weight download). evaluate.py + scripts/bench.py, contact_sheet.py, extract_clean.py. Tests: 422 passed, 6 GPU skipped.
- Clean data: 300 Edgerunners frames in data/clean (720 px, all 10 episodes, 3.5 min); repeats of other episodes (OP/ED/recaps) rejected via the local index; 6 text-only credit cards removed by eye and replaced.
- Baseline bench (identity restorer, n=50 per preset, seed 0, 48 s): eva_blocks kept 68% -> PSNR 20.70 dB, ΔE00 9.60 mean / 24.68 p95; lost 32% -> ΔE00 25.3. cyber_glitch 100% lost (gradient map) -> ΔE00 24.2. neon_halftone 80% lost -> ΔE00 25.6. MVP check: FAIL (ΔE00 9.60 vs < 3, PSNR 20.7 vs > 32), as it must for "do nothing".
- Seen in the sheet: cyber_glitch turns dark source frames almost fully black (ramp black up to 30-45% luma); neon clips bright scenes completely (curves white point 0.6-0.75). Both are preset limits to fix later (adapt to the frame's own luma).
- Fixed on the way: bench crashed printing Δ/· on cp874 (now make_output_safe); extract_clean crash (shadowed variable) whose exit code a pipe hid again — runs now captured without pipes.
- Next: Phase 3.1 channel alignment (first inverse module; bench gets a "pipeline" restorer).

## 2026-10-21 · Phase 3.1: channel alignment (detect/channel_shift + inverse/align)
- report.py (Detection, FilterReport). channel_shift: phase correlation (upsample 10) of R and B vs G on Sobel edge maps, Tukey border taper, confidence from peak-to-sidelobe ratio (PSR 20 -> 0, 60 -> 1). align: quintic ndimage.shift back, out-of-frame strip -> lost_info_mask, low confidence = note only. Tests: 457 passed, 6 GPU skipped.
- Fixtures (20, shifts in [-8, 8] px): shift error <= 0.14 px, PSNR min 36.9 / median 40.9 dB. First run failed PSNR on 11/20: PIL draws without anti-aliasing and stair-step edges lose 5-6 dB on any sub-pixel resample; the fixture is now 4x supersampled like a real frame (real crops round-trip at 43+ dB either way).
- Real frames (scripts/eval_align.py, 100 crops 256-512 px): 100% within 0.5 px (mean 0.11, max 0.32); PSNR 23.0 -> 50.7 dB median, min 38.3; ΔE00 4.24 -> 0.20. False alarms on unsplit crops: 1/100 confident (42.4 dB after, harmless), 1/100 note only. 265 ms per crop, 1.3 s per 720p frame (CPU).
- Found by the real eval: on dark / motion-blurred crops the frame border (fixed in every channel) won the correlation and snapped dx to 0, 6.3 px off at confidence 1.00. Fixed with the border taper + a synthetic motion-blur regression test.
- Next: Phase 3.2 FFT descreen.

## 2026-10-21 · Phase 3.2: FFT descreen (detect/fft_peaks + inverse/notch)
- fft_peaks: per-channel log spectrum (periodic+smooth split, axis-line background), peaks + mirror pairs, lattice from peaks/sums/differences/parents, 1D vs square 2D scored by evidence then lowest multiples (aliasing-safe), least squares to ~1e-4 px, best 3 checked in the picture (coverage); classifies scanlines / halftone / jpeg_grid. notch: "lattice fold" (median of pixel / blur per cell position = the pattern, divide it out; no ringing) with a Gaussian notch (radius in bins) only when most peaks survive. viz.spectrum_image marks the peaks. Tests: 522 passed, 6 GPU skipped.
- Why fold instead of the plain notch: both overlays multiply the picture, so a notch leaves the picture's copies around each peak (fixtures SSIM 0.76 halftone / 0.87 scanlines). Fixtures now: 20 + 20 all SSIM > 0.93.
- Real crops (scripts/eval_descreen.py, 60 per filter): halftone 100% SSIM > 0.93 (median 0.996, min 0.946, period error <= 0.0013 px), scanlines 98.3% (3 very weak ones not found, left as they were); false alarms 0/60; ringing beside line art <= +2 dB; 720p frame with both overlays 0.505 -> 0.994 but 16 s on CPU (target was < 1 s).
- Real sample 1000107874.jpg (scripts/descreen_image.py): scanlines (4.09 px) removed; no global RGB split (it is local glitch blocks); the halftone is NOT touched: it is a colour / AM screen (dot size and colour follow the picture) on an oblique lattice (69 deg, likely a resized image) with broad peaks. A hand-fitted fold barely changes it and a notch only fades + blurs it.
- Next: decide AM-screen descreen (oblique lattices + broad peaks + low-pass inside the screen mask, or a learned descreen later); speed-up; then Phase 3.3 denoise.

## 2026-10-21 · Phase 3.2b: colour / AM halftone descreen (sample 3)
- synth.am_halftone (ink per channel with the Euclidean spot function; stretch -> oblique lattice; local box). fft_peaks: oblique lattices (Lagrange-Gauss reduced; first sharp round + broad pass only), a broad-peak pass (smoothed spectrum vs 4x-reduced median, blobs must beat their own ray through the centre), AM vs multiplied by the log strength-vs-tone slope (< -0.25 = AM). inverse/descreen: Brillouin-zone low-pass inside the screen mask, screen pixels -> lost_info_mask. notch: fold first; if it leaves > 50% of the lattice power (linear) the dots follow the picture -> descreen. Tests: 562 passed, 6 GPU skipped.
- Real crops (eval_descreen, 40 each): AM screens lattice right 39/40, descreened 38/40, PSNR vs best possible (clean low-passed to the zone) median 38.9 dB, 90% > 30 dB; Delta E00 11.0 -> 1.8 (SSIM 0.85: detail finer than a cell is gone). Multiplied screens still 100% SSIM > 0.93, scanlines 97.5%, full frame with both 0.505 -> 0.994.
- Sample 3 (descreen_image.py --am-descreen): scanlines + an oblique 6.18 px colour screen (53% mask); screen peaks down x116 / x85 / x22 / x63 (a, b, a+b, a-b), x2.9 at 2a-b; eyes untouched; 59% of the picture marked lost.
- Not automatic: broad screens. A mesh in the art itself (1 of 50 clean crops/frames, a vending machine) looks the same, so they are only noted unless --am-descreen. Found on the way: log-height fold checks lied (a 0.3% leftover still "stood out"), sums of two overlays form oblique lattices, wide tolerances near DC wiped pictures.
- Next: speed (720p with two overlays 15 s on CPU), then Phase 3.3 denoise.

## 2026-10-22 · Phase 3.3: denoise + first pipeline
- Added opencv-python-headless + PyWavelets (CPU; torch untouched, sm_120 still listed). detect/noise: estimate_sigma on RGB and OpenCV Lab (luma / colour strengths), grain from 1.5/255. inverse/denoise: fastNlMeansDenoisingColored, h = strength x sigma with strength 1.0 -> 1.6 over 3 -> 6 / 255 (BM3D if installed). pipeline.run: denoise -> align -> notch, NN_<step>.png + lost.png + report.json; bench "pipeline" restorer. Tests: 605 passed, 6 GPU skipped.
- Fixtures: lines 1-3 px keep >= 97% depth, width within 0.03 px; grain >= 5/255 gains > 6 dB; faint grain (3-4/255) +4.7 dB to > 41 dB (plan said 6 dB for all; not reachable that faint).
- Real crops (eval_denoise, 60): grain SSIM 0.63 -> 0.90, PSNR +3.8 dB median (worst -0.2), line art kept 98% median / 85% min (faint low-contrast lines soften at strong grain); grain then JPEG mostly not detected (and NLM there is unreliable: -6..+5 dB even with the true level) -> left for a JPEG stage; 0/70 clean crops or frames touched; 720p 0.64 s.
- Bench, pipeline vs identity (kept region): eva_blocks unchanged (20.70 dB, dE 9.60: needs 3.5's colour blocks; its grain is JPEG'd), neon_halftone 13.27 -> 13.97 dB, SSIM 0.22 -> 0.51, dE 21.6 -> 19.0. MVP still FAIL as expected.
- Next: Phase 3.4 glitch bars.

## 2026-10-26 · Phase 3.4: glitch bars
- detect/glitch_rows: each row's x-gradient cross-correlated with the row above (circular FFT, and over the overlap only for filled strips; 1/255 noise floor), edge candidates = big shift beating every small one (drift over neighbouring rows rejected), +s/-s edges paired by joint evidence, weak partners looked for at the known shift, lone strong edges at the border; all-channel bands on the colour gradient, one-channel per channel. A Viterbi path over all row offsets was tried and lost (93% vs 95% rows, more false rows, 3x slower). inverse/glitch: rows rolled back by the summed confident bands; strips flat on >= 90% of rows (smear / black) go to lost_info_mask. pipeline: denoise -> align -> glitch -> notch. Tests: 643 passed, 6 GPU skipped.
- Fixtures: 92.5% of visibly shifted rows back (pooled over 20; the per-picture 90% of the plan failed on 7 where an edge sits in flat colour), 0.6% false rows; given the true bands the inverse is exact (> 50 dB); with detection, median of 20 > 35 dB.
- Real crops (eval_glitch, 80): rows back 95.2% (separate all 100%, one-channel 94%, mixed 97%, overlapping 90% min 22% - heavy overlaps can come out worse), 0.7% false rows, 0/90 clean crops / frames acted on (7 before the noise floor), seed-1 holdout 92% / 0/90; 1280x720 in 0.4 s. In the pipeline the stage ran on 29/30 cyber, 0/30 neon, 0/30 eva.
- Sample 1: no band found - its glitches are fragments over part of a row (and partly overwritten colour). A tile mode was probed instead of shipped: 160 px strips found only the necklace and the cross (false), 96 px hundreds of junk bands. Fragments need their own synth filter (glitch_slices) + LaMa for overwritten parts.
- Next: Phase 3.5 colour blocks (eva) per docs/prompts.md; glitch_slices as a separate task if wanted.

## 2026-10-26 · Phase 3.5: colour blocks (partial: modules built, not yet wired)
- detect/regions (column/row scan: sharp step + one affine colour map per run, lines drawn on until contradicted, stripe/corner/HUD rules), inverse/blend_invert (largest coloured region = untouched; quantile-matched blend fits; MIN_CHANGE / GATE / RELIABLE / SEAM / WEAK_GAIN safety rules), inverse/color_transfer (L*-conditioned a*b* from --reference). 35 new tests pass.
- Real eva crops: edges 75-81% of length (MVP wants 90%); 3-5 / 40 clean frames get confident blocks, after the inverse's gates 2 / 40 changed (worst 24 dB). Kept region, detect + undo: PSNR 20.6 -> 23.2 dB, dE00 9.7 -> 9.3 mean / 8.6 -> 5.9 median; with true lines 23.8 dB / 7.8. Oracle ceiling 30.0 dB / 3.5: grain + JPEG stay (denoise misses JPEG'd grain), so MVP's > 32 dB is out of reach even then.
- Sample 2: only the main split lines found; the grainy gray block passed as "coloured" and became the reference; the bottom-left teal got a wrong screen undo (darker, noisier). Not usable on sample 2 yet.
- Next: wire into pipeline.run + `unfilter restore` (PNG metadata), eval_blocks report (100 samples, per region type), then fix sample 2 (gray test on denoised strips, eye block).

## 2026-10-27 · Phase 3.5: colour blocks (done; MVP numbers not reached)
- pipeline: denoise -> align -> glitch -> notch -> blocks -> color_transfer; `unfilter restore IMG [-o] [--report] [--reference REF] [--untouched X Y]` saves every stage + a PNG with unfilter:restored / ai_generated / stages. regions: implied rectangle sides; blend_invert: no colour undone unless told the untouched part (--untouched) or given a reference (a guess was right 49 / 75 times and made 27 crops better, 25 worse, changed 8 / 110 clean pictures); with a reference that lines up (edge-map match over scale + offset) every region is fitted against it; color_transfer copies a*b* from the lined-up spot. Tests: 686 passed, 6 GPU skipped.
- eval_blocks (100 real crops, kept dE00 / PSNR): input 9.67 / 20.4 (= default), guessing 9.65 / 20.8 (22 better, 20 worse), told 9.13 / 20.8 (24 better, 6 worse, 70 same incl. 25 with nothing to point at; an undo that clips a region is rejected), told + true edges 8.15 / 22.8, oracle 3.40 / 30.5. Edges found 75.6%. Clean pictures changed by default 0 / 110. 1024 px in 0.12 s.
- bench pipeline (n=100): eva kept 21.28 dB / dE 10.24 -> MVP FAIL (needs < 3 / > 32; even the oracle stops at 3.4 / 30.5 because JPEG'd grain stays).
- Sample 2 vs its source frame (ep 6 23:56, found offline by the local index, lined up at 0.75): input 16.3 dE / 14.7 dB; default the same (gray block marked lost); --untouched on the skin 16.6; --reference 10.9 / 16.5 (skin, hair, cyan seat back; eye block missed -> greenish eye, seams visible).
- Next: a JPEG-grain denoiser (GPU model, owner installs) to lift the ceiling; reference-guided block detection (picture / lined-up reference shows the edit alone: eye block); then Phase 3.6 MVP check.

## 2026-10-27 · Source frame first: `find-frame` (sample 2 restored exactly)
- The owner spotted that the sheet's "source" for sample 2 (ep 6 at 23:56, the local index hit) was not the same picture: it was the same shot 7 s earlier. The very frame is ep 6 at 24:03.44: one drawing held from 24:00 to 24:04 under a slow zoom and a flickering light. (A "24:02.87" said in between was 0.57 s off because frames are dropped after `-ss`.)
- match: line-ups are made exact by ECC (`refine` / `align`). A 1% zoom error had left the very drawing at 0.64 tile agreement, so it looked like another picture; it is now 0.86. pipeline: a reference that is the very picture (`same_picture`) is returned as the result (stage found_original), with nothing guessed.
- search/exact_frame, plus `unfilter find-frame IMG --video EP --at T` and `restore --video EP --at T`.
  - Every frame within ±10 s is read at 360 px by its timestamp. Some seeks in the .ts give no frame at all, so reading starts 8 s early.
  - The picture is followed frame to frame by ECC, and the best 12 frames are rechecked at full size.
  - Result: starting from 23:56, 24:02 and 24:04, it found 24:03.44 every time, with pixels identical to the frame found by hand. Its score was 0.840 against 0.837 for the best of the 130 frames of the same drawing. Each run took 9–15 s. Tests: 699 passed.
- Next: when no source is found, JPEG'd grain still caps the result (oracle 30.5 dB). Try a learned denoiser (GPU; the owner installs it).

## 2026-10-27 · Learned denoiser check (nothing in the package yet)
- Tried three models from their authors' releases: SCUNet (real PSNR), DRUNet (with a noise map) and FBCNN (JPEG). Weights are in data/models/denoise (72 / 131 / 288 MB). spandrel 0.4.2 and einops went into a scratch folder only, so the project env and torch were not touched (sm_120 still listed).
- eval_denoise samples, PSNR gain median (20 grain / 20 grain + JPEG): NLM +4.2 / +0.0 dB; SCUNet +8.8 / +6.3 dB (SSIM 0.96 / 0.97, line art kept), 80–90 ms on the GPU. SCUNet also softens clean crops (median 40.6 dB, worst 31.7 dB), so it must only run when grain or JPEG is found.
- eva_blocks ceiling (100 crops, true block undo after denoising): NLM 3.39 dE00 / 30.5 dB, 30% pass the MVP; SCUNet first 1.73 / 36.1 dB, 79% pass. JPEG'd grain no longer caps the result; block detection and undo do.
- Next, needs the owner's OK: a denoise stage that runs SCUNet when grain or JPEG is detected and falls back to NLM without CUDA. Weights come via `unfilter fetch-model`; spandrel goes in the gpu extra, and the owner installs it.

## 2026-10-27 · SCUNet denoise stage (owner's OK: "follow the plan")
- inverse/learned_denoise: SCUNet real-PSNR via spandrel (gpu extra: the lock adds spandrel 0.4.2 + einops 0.8.2 only; torch untouched, sm_120 OK). It runs in fp16 in 1024 px tiles. The weights come from `unfilter fetch-model` (sha256 pinned; already in data/models/denoise).
- The denoise stage keeps SCUNet's result when the noise detector is confident or SCUNet took at least 2.5/255 out of flat areas. Guards: colours above 4 px stay the picture's, and no pixel moves more than 3σ. It is skipped on pictures where fft_peaks finds a screen or scanlines (sample 3). It falls back to NLM, saying why. Restored PNGs list `unfilter:models`. ADR-004. Tests: 714 passed, 7 skipped; with --gpu the learned tests pass too.
- eval_denoise (60):
  - grain +8.6 dB median (NLM +3.8), worst −0.1;
  - grain + JPEG +6.7 dB (NLM +0.0), 25/30 caught;
  - 0/70 clean and 0/60 clean-JPEG pictures touched.
- eva ceiling (true block undo after the stage): 3.40 / 30.5 → 2.11 / 35.1; MVP pass 30% → 73%.
- bench pipeline (n=100, same code, SCUNet off → on): eva kept 20.75 dB / SSIM 0.747 / dE 9.74 → 21.04 dB / SSIM 0.843 / dE 9.42; neon_halftone the same (skipped); MVP still FAIL, because blocks aren't undone without a hint. A 1024 px picture takes 8.4 s through the whole pipeline.
- Real samples: #2's JPEG'd grain is removed (3.0/255; NLM saw none). #1 is untouched. #3 skips SCUNet (halftone + scanlines left to notch).
- Next: the owner runs `uv sync --extra gpu` once. The MVP gap is now block detection / undo: reference-guided block edges, then Phase 3.6.

## 2026-10-27 · Phase 3.6: MVP check (analysis only; nothing changed)
- bench pipeline, n=100 eva_blocks, current code:
  - FAIL: dE00 9.42 (target < 3), PSNR 21.04 dB (target > 32), block edges found 76.3% (target ≥ 90%);
  - PASS: tests (714 passed), 1024 px on the CPU in 3.9 s (8.4 s with SCUNet on the GPU).
- Where the colour gap is, with SCUNet first (told + true edges dE 7.62 vs oracle 2.13):
  - 55%: crops where every cell was edited (25/100), so there is no untouched part to point at. These need a reference.
  - ~37%: regions no blend fit explains (none / clipped / seam / same). Looser gates gain little (7.62 → 7.10) and cost clean pictures (worst 30.2 → 19.8 dB).
  - The rest: wrong or loose fits.
- Fitting on pixel pairs 3 px across each edge (workable now that SCUNet removes grain) beats the strip distributions next to the untouched region: 6.48 → 5.19 dE (oracle 2.70).
- Proposed, not built:
  1. bench also measures the documented use: told (--untouched) and with the source as --reference;
  2. pixel-pair fits in blend_invert;
  3. check which missed edges matter before touching the detector.
  Even then the classical fit stays well above dE 3 without a reference: the source (find-frame) or the learned model of Phase 6 closes that.

## 2026-10-27 · MVP fixes 1 + 2 (owner: "Approved. Build fixes 1 and 2")
- Fix 1 (evaluate / bench): restorers take the Sample. Besides identity and pipeline (told nothing), there are now two modes:
  - `pipeline-told`: a point deep in the part no edit covered, like `--untouched` (25/100 eva crops have none);
  - `pipeline-reference`: the whole source frame, like `--reference` (what find-frame hands over).
  `evaluate.untouched_point` counts the picture border as an edge; eval_blocks uses it too.
- Fix 2 (blend_invert): `_settle` fits each region from pixel pairs mirrored across its edges: soft-L1 least squares, median misfit, PAIR_GATE 0.2, seam check at the 30th percentile.
  - Strips that still step ≥ 3/255 along their edge (grain left: SCUNet off) keep the distribution fit: pairs lost there, 9.29 vs 8.90 dE.
  - Told, 100 eva crops, edges found: denoised 8.30 → 8.22 dE (true edges 7.58 → 7.34), crops made worse 5 → 3; raw 8.90 (unchanged).
  - 100 clean crops told a centre point: changed 7 → 4, worst 21.6 → 26.7 dB. A line drawn along an edge: 0 → 5 of 6 undone.
- MVP check (bench n=100 per preset, SCUNet on):
  - pipeline: eva kept 21.04 dB / dE 9.42, FAIL;
  - pipeline-told: 22.69 dB / dE 8.49, FAIL;
  - pipeline-reference: 47.15 dB / dE 1.52 (SSIM 0.968), PASS.
  Tests: 723 passed, 7 skipped.
- Still failing: dE / PSNR when nothing (or only a point) is given, and edges found 75.6% (< 90%). Without the source, the classical fit stays far above 3 dE; the paths that close it are the source (find-frame / search) or the learned model (Phase 6). Next: the owner decides between Phase 4 (generative fill) and Phase 6.

## 2026-10-30 · Phase 4.1: ComfyUI client + generative fill (owner: keep working until the 5-hour limit)
- generative/comfy_client runs the owner's API-format workflow by node titles: `unfilter image` / `unfilter output` / `unfilter prompt` / `unfilter seed`.
  - It uploads RGBA (transparent = repaint), POSTs /prompt, polls /history and downloads via /view.
  - Every failure is a ComfyError that says what to do: server down, an editor-format file, missing titles, a refused graph, an execution error, a timeout. Tested against tests/fake_comfy.py.
- generative/fill + `restore --fill API.json [--prompt] [--seed]`:
  - runs when the lost area is over 0.5%: the box + 48 px goes to ComfyUI, and the result is pasted back only inside the lost area + a 6 px faded rim;
  - where only colour was lost, it keeps CIELAB L and takes only a/b;
  - signatures / watermarks / credits are never repainted;
  - the report and the PNG (unfilter:ai_generated) list the AI-painted regions.
  - Tests: 739 passed, 7 skipped.
- Real ComfyUI, sample 2's gray block:
  - The Realistic Vision SD1.5 inpaint graph (src/unfilter/generative/workflows/sd15_inpaint_api.json) worked end to end. First it drew a new face; with the colour-only rule the face and lines stay and the colour is rough (a photo model).
  - The owner's Qwen edit FAST graph (converted to API) crashed ComfyUI 0.34.0 inside nunchaku (access violation while loading FP4); without Sage it crawled at 263 s/step. unfilter noted it and kept the picture.
- Next: the owner checks or updates Nunchaku for ComfyUI 0.34 (Qwen edit is the best colouring tool here), then Phase 4.2 one model at a time (LaMa for holes first).

## 2026-11-02 · Phase 4.2: LaMa first (owner: "Approve, you install")
- Installed in the owner's ComfyUI: Acly's comfyui-inpaint-nodes (custom_nodes) and big-lama.pt (205 MB, md5 e3aa4aaa15225a33ec84f9f4bc47e500, in models/inpaint). Workflow `lama_api.json` + `lama.md` (9e7c789): LoadImage → Inpaint (using Model) → SaveImage. LaMa is deterministic (seeds 0/1/2 gave the same pixels) and returns the crop untouched outside the hole.
- generative/fill: one crop per hole, largest first, box + 48 px grown to 256 px (e1c480a). The node shrinks every crop to 256 px, so one box around scattered holes came back blurred. Lost pixels a crop cuts through are hidden from the model but pasted only on their own turn.
- `restore --mask MASK.png` (45c57d5): white (opaque) = repaint; joins the lost area as a "marked" detection and is repainted at any size; needs --fill and the picture's size. README: never mark a signature, watermark or credit.
- Live test `tests/test_lama_live.py` (419db3e, `--gpu`, skips without ComfyUI): it passes in 2.8 s. Tests: 750 passed, 8 skipped.
- Sample 3, the "KEEP RUNNING" letters (colour-key mask, 23.2%, 13 holes → 6 crops; runs/s3_fill/fill_sheet.png):
  - LaMa (22 s run) removed every letter. It continued the skin, the dot texture and parts of the eyebrows, and invented nothing. The forehead is soft, with faint vertical streaks on the left cheek.
  - SD1.5 inpaint (54 s) drew things that are not there: an eye-like shape on the forehead, a small figure by the right eye, a cat-like mask on the nose. It runs at the crop's 256 px, half its training size.
- Next: diffusion workflows need bigger crops than LaMa (a per-workflow crop size), then FLUX.2 klein / Qwen edit for what LaMa smooths over (eyebrows, the nose).

## 2026-11-02 · Per-workflow crop size (owner: "Approve")
- comfy_client (f3964b1): the LoadImage title may end in the model's size: `unfilter image 256` (LaMa), 512 (SD1.5, also the default), about 1024 (SDXL / FLUX / Qwen). load_workflow refuses sizes outside 64–4096. Titles are compared lower case, single spaces.
- generative/fill (fadf3a4): crops grow to that size and are scaled so the longer side is that size, both sides a multiple of 16; the result is scaled back. ComfyUI's diffusion nodes trim inputs to a multiple of 8: on sample 3 a 417×543 crop came back 416×536 and was stretched back. Now 480×512 and 512×512 come back the same size.
- Shipped graphs (ca1a297): lama 256, sd15 512, qwen 768. Tests: 755 passed, 8 skipped; the live LaMa test passes with --gpu.
- Sample 3 again (runs/s3_fill/size_sheet.png, eye_zoom.png):
  - SD1.5 at 512 px: 3 crops, 34 s (54 s at 256). It invented no objects: a nose, eyebrows and a fringe instead of a figure and a cat mask.
  - LaMa: 6 crops, 24 s. The forehead is cleaner (unfilter shrinks by averaging, the node kept every n-th pixel). The rim now fades into LaMa's own pixels (a scaled crop hides 2 px more); no halo at 2×.
- Next: holes wider than the size still shrink (whole subtitle lines): split them into pieces, or a LaMa node that runs at full resolution. Then FLUX.2 klein / Qwen for what has to be drawn (Qwen needs the owner's Nunchaku update).

## 2026-11-04 · Long and thin holes are cut into pieces (owner: "Approve")
- generative/fill (a317d7f, fec2144, 154b815): with `cut` in the image title (`unfilter image 256 cut`, so far only lama_api.json), a hole that fits a crop across is cut until every piece fits at 1:1; a thicker one into pieces about as long as it is thick, so a solid block stays whole. Pieces go in turn, each seeing the ones before it, and the seam fades over 6 px. Tests: 766 passed, 9 skipped; both live LaMa tests pass with --gpu.
- comfy_client (07d13d7): one HTTP client (202 → 4 ms a request) and a 0.2 s poll. A LaMa crop went from 1.5 to 0.5 s, so sample 3 is faster with 17 crops (19 s) than it was with 6 (24 s).
- Clean frames with a known truth (4 frames, scratch script, dB inside the hole, one crop → cut, real ComfyUI): subtitle bar 1100×64 20.4 → 23.1, KEEP RUNNING letters 20.9 → 23.9, band 1500×150 16.1 → 17.7, band 1000×220 17.8 → 18.9, subtitle letters 28.1 → 29.6, solid block 460×340 18.3 (not cut; a grid made a gray smear, -1.4 dB). LaMa called directly at 1024 px lost on all six, so no new node was needed.
- SD1.5 with cutting was worse on all four shapes tried (bar 10.5 → 6.3, band 13.2 → 6.2, block 9.4 → 8.4, letters 15.1 → 14.5): it draws each piece on its own (a caption bar with gibberish, a web page, two halves of a face), so it is not cut. Even in one crop it is far from the truth on every shape; earlier I called it useful for drawing what is missing, on one sample. It stays a test of the plumbing.
- Sample 3 (runs/s3_fill/cut_sheet.png): every letter gone, dots and most of the eyebrows crisp, the cheek smear gone. Left: a slightly patchy, yellower tone, and an orange fringe outside my rough mask carried along. No model drew back what the block hid (eyes): that needs a good generative model.
- Next: FLUX.2 klein / Qwen, judged on these same clean frames (SD1.5 is the bar to beat: 15.1 dB on the letters, LaMa 23.9).

## 2026-11-04 · Phase 4.2: FLUX.2 klein 4B (owner: "Approve, you download")
- Installed in ComfyUI, SHA-256 checked: flux-2-klein-4b-fp8, flux-2-klein-base-4b-fp8 (not used in the end, 4.09 GB the owner can delete), qwen_3_4b, flux2-vae; 16.5 GB, Apache-2.0. ComfyUI 0.34 needed no update.
- `metrics.patch_distance` (c6a699b): DINOv2 patch distance, offline, with the frame index's weights. PSNR prefers a blur; this ranked the old fills as the eye did. `scripts/fill_bench.py` + generative/fill_bench (391e4b9): holes of 6 shapes in 4 clean frames, dB, distance and sheets, for any workflow.
- `klein_api.json` + `klein.md` (e8aca73): a LaMa pre-fill, so no bad pixel reaches the reference, then the distilled model redraws only the hole (SetLatentNoiseMask). Sweep of 7 variants: partial redraw no better than LaMa on the block; base model about 8x slower, generic big eyes.
- fill.PROMPT lost "face shape, eye shape": sent to every picture, it made klein draw an eye on a character's back. Without it the block went 0.355 -> 0.336. My first prompt test used 2 frames, one a face, so it had picked the wrong prompt; the sheets of all 4 showed it. docs/prompts.md still has the old text.
- Verdict, 4 frames, 3 seeds (klein / LaMa, dB and distance): bar 20.9/0.249 vs 23.1/0.208, letters 19.4/0.251 vs 23.9/0.224, subtitle letters 25.7/0.154 vs 29.6/0.163, band 16.3/0.283 vs 17.7/0.290, thick band 16.8/0.274 vs 18.9/0.377, block 17.1/0.336 vs 18.3/0.444. No shape passes on both numbers, so LaMa stays first for text and bars. On thick holes klein is nearer by distance on 3 frames of 4.
- My "no seam" criterion is not fully met: some seeds leave a tone patch with a visible edge; it drew a different character over a faint silhouette (ep5); eyes come back closed without a face prompt (open on all 3 seeds with one). A Poisson paste softened the patches but added a dark smudge, so it was left out.
- Sample 3, seeds 0/1/2 (runs/s3_klein/sheet.png): klein draws an ear, eyelids and a nose where LaMa leaves a blocky patch, but its clean fill shows faint letter shapes against the picture's dots. About 5-6 s a crop. Tests: 777 passed, 11 skipped; the live tests pass with --gpu.
- Next: Qwen-Image-Edit (needs the owner's Nunchaku update), judged with the same script. A real fix for the tone patches, if the owner wants klein as a daily tool.

## 2026-11-05 · Phase 4.2: Qwen-Image-Edit 2511 (owner: "OK, go on")
- Correction: the notes above that Qwen needs the owner's Nunchaku update were wrong. The FAST graph ran 21 times today without a crash on the same Nunchaku 1.2.1, the newest stable release, and there is no 2511 build for it. The cause of the 2026-10-30 crash is still unknown, so it may return. "Qwen edit is the best colouring tool here" was also wrong (see Colour below).
- Installed in ComfyUI, SHA-256 checked: the 2511 Q4_K_M GGUF and the 4-step Lightning LoRA, 13.7 GB, Apache-2.0, no package.
- `qwen_edit_api.json` + `qwen_edit.md`: the graph paints the hole flat yellow itself, so no bad pixel reaches the model (live test: two colours under the hole give the same picture), and its prompt names the yellow. generative/fill (4fbc294): `--prompt`, else the text in the prompt node, else the default; klein's and SD1.5's nodes are now empty, so they keep the default their verdicts were measured with.
- Sweep (block, seed 0, 4 frames, dB / distance): prompt not naming the colour 18.6/0.296, naming it 20.3/0.265; noise mask 18.6/0.379; no image in the text encoder 18.4/0.307; 1024 px 18.0/0.291; 20 steps, cfg 4, no LoRA 13.9/0.461 at 127 s a crop. The template's method node and CFGNorm changed no pixel. Letters needed "the yellow text" in the prompt: 13.3/0.462 to 20.1/0.293. 3 seeds on the block: gray 20.2/0.240, yellow 19.4/0.253, but gray left the outlines of sample 3's letters.
- Verdict, 4 frames, 3 seeds, criteria set first (Qwen, klein, LaMa): block 19.4/0.253, 17.1/0.333, 18.3/0.444; band 1000 × 220 19.2/0.236, 16.8/0.272, 19.0/0.377. Nearer than klein on 4 frames of 4 and no visible seam or mesh on 24 of 24 tiles, so Qwen is first for thick holes. Bar 20.7/0.209, 20.9/0.249, 23.1/0.208; letters 20.9/0.283, 19.4/0.249, 23.9/0.224; subtitle letters 25.0/0.141, 25.7/0.152, 29.6/0.163: it never beats LaMa on both and can leave an outline or a ghost of the letters, so LaMa stays first for text and bars. About 24 s a crop, 37 min for the bench, no pixel changed outside the rims.
- Colour (`fill_bench --shapes gray`, `qwen_colorize_api.json`): failed its criterion. Lower delta E than both on 2 frames of 4, not 3 (Qwen 0.78, 6.04, 18.52, 4.03, mean 7.34; klein 4.46; LaMa 3.93). Seed 0 alone passed, so one seed would have misled. On a flat frame it left a pale rectangle on all 3 seeds. Seed 0, mean delta E: this graph 5.5, the owner's Nunchaku graph 17.6, 20 steps without the LoRA 22.6.
- Samples: sample 3, seeds 0/1/2 (runs/s3_qwen/sheet.png): every letter gone with no outline, eyebrows, a nose and an ear drawn, the dots carried on; one seed left a small yellow patch in the hair. Sample 2's gray block (runs/s2_qwen/sheet.png): seed 1 close to the source frame's skin and hair, seed 0 cream and mint patches, seed 2 almost gray. Tests: 792 passed, 12 skipped; the LaMa, klein and Qwen live tests pass with --gpu.
- Next: MangaNinja, whose bar is now the gray test (LaMa delta E 3.93), then APISR. One picture still gets one workflow, so text and a thick hole on the same picture take two runs.

## 2026-11-05 · Phase 4.2: MangaNinja, tested and not shipped (owner: "approved, go ahead")
- Correction: the bar above was incomplete. With a reference it must also beat `color_transfer` with the same reference (2.86, 7.74, 2.63, 2.83, mean 4.02). My first references for ep 3 and ep 5 were the bench frames themselves, a held drawing, and scored a fake 0.0; I re-picked them before seeing any score.
- Installed, SHA-256 checked: 7 files, 10.88 GB, and smthemex's node at ab10b8a with `workflows/manganinja_node.patch` (17 lines in, 15 out: no xformers, loud on missing weights, CLIP keys and `CLIPFeatureExtractor` for transformers 5, no matplotlib). No package added. The node's own test case colours correctly. About 19 s a crop, 9.9 GB on the card. CC BY-NC 4.0. The node is now switched off (`.disabled`); the files stay until the owner decides.
- Kill switch hit, all three criteria set first failed. Best setting (crop grown to 1080 px, sent without colour, whole reference squeezed), 3 seeds, delta E: 3.12, 23.22, 25.18, 3.82, mean 13.83, under `color_transfer` on 0 frames of 4, no visible rectangle on 1 tile of 12. Where the reference has no match it uses its own colours: the lime jacket came back orange, the cyan fog cream. Settings were tuned on these frames, which favours it.
- Sample 2's gray block, delta E (left gray 25.46): same-shot reference `color_transfer` 17.58, model 19.33 / 18.15 / 18.81; another shot 27.65 (blue speckle), model 23.91 / 28.21 / 26.12, with believable skin on 2 seeds of 3. Sample 3's letters stay readable on all 3 seeds, as expected. Sheets: runs/manganinja/.
- Not built, because of the kill switch: the second upload in `comfy_client`, `FillOptions.reference`, `manganinja_api.json`, its wiring and live tests. No code changed, so no contact sheet of a new stage; tests still pass.
- Found on the way, scratch only: colour anchored to the true rim (a harmonic offset on a and b, Poisson on colour only) takes `color_transfer` on the gray block to 1.18, 4.22, 0.61, 2.53, mean 2.14, with no rectangle, and MangaNinja to 3.37. It needs a true rim: on sample 2, whose neighbours are other colour blocks, the same-shot reference got worse (17.58 to 26.57) and another shot better (27.65 to 23.68, a yellow cheek). So: only when the reference does not line up.
- Next: the owner's call between that anchoring in `inverse/color_transfer` and APISR. Details: `workflows/manganinja.md`.

## 2026-11-05 · color_transfer: colour from around the hole, stopping at lines (owner: "Yes, build it")
- Measured before building, and it changed the plan. The anchoring I proposed was not the best: on eva_blocks crops, where the neighbours are edited too, the brightness guess it kept was worse than leaving the block gray (colour alone 16.9 against 13.9), and the rim alone beat it. Colour that stops at lines (Levin et al. 2004) beat both, so when the reference does not line up it is no longer used. A reference that lines up is unchanged. ADR-005.
- `inverse/color_transfer`: `_spread`, a sparse system solved directly (about 1 s for 156,000 px, 21 s for 1.3 M px). Weights chosen on bench frames, 39 eva crops and sample 2. TDD: 4 new tests failed first; tests 800 passed, 12 skipped.
- Colour alone, left gray / before / now: 3 clean frames 22.6 / 4.3 / 1.3 (LaMa 2.7); sample 2 with another shot 15.5 / 18.1 / 11.8; 53 unseen eva crops 15.0 / 15.5 / 12.9, better than gray on 31, worse on 15.
- Sheets (runs/color_rim/): bench frames show no rectangle and colours held by their lines, a small pale patch where a region does not reach the rim. Sample 2 through `unfilter restore`: a cream face in place of blue speckle, line art intact, a green tint on the dark seat from the teal block below. Failures: eva #31 (a lavender face next to a beige block comes out beige, 29.1), #51 and #66 take a neighbour's wrong colour. Told `--untouched`, those neighbours are often undone first: 28 crops 12.1 to 10.0.
- Not measured: pictures denoised by SCUNet (all of this used NLM). Next: whether to colour blocks with no `--reference` at all, since this path no longer reads it; otherwise APISR.

## 2026-11-05 · A plain restore now colours gray blocks (owner: "Yes, turn it on")
- Risk measured first, because a plain `unfilter restore` used to leave colour alone. Clean pictures, told nothing: colour called gone on 1 crop of 150 (a black in-art panel, 3.2 dE inside it, hardly visible) and 0 frames of 40. Samples 1 and 3 are not touched by this stage; sample 2's block comes out with a cream face, maroon hair and a green tint on the dark seat. Sheets: runs/color_rim/.
- Three faults found on the way, each with a test that failed first. `blend_invert` dropped a block fitted as gray when not told which part is untouched (30 crops of 80; true gray pixels marked 55% to 88%). `_spread` took a lightened block's edge for a line, so colour barely got in. And it read the block's own gray next to a mask 1 px off as the rim, which left a synthetic block half coloured: it now reads past a 4 px gap (true neighbours, JPEG q75, mask 1 px off: 7.21 to 1.43).
- With `--fill` the block still reaches the workflow gray, unless a reference lines up: a colouring graph must see what is gray, and the workflows' verdicts were measured that way. The CLI now prints every note that says "a guess".
- Colour alone, left gray / before / now: 3 clean frames 22.6 / 4.3 / 1.3; sample 2 with another shot 15.5 / 18.1 / 12.2; 71 eva crops not used to choose the settings 15.7 / 16.2 / 12.2, better than gray on 47 and worse on 22. The worse ones take an edited neighbour's colour (eva #78: a tan wall next to a teal block comes out teal, 33.2). Told `--untouched`, 41 crops 10.4 to 8.6. Bench, pipeline, n=30: eva kept 20.26 to 20.25 dB, 10.51 to 10.56 dE; lost 12.77 to 13.33 dB, 24.45 to 23.42 dE; the other presets unchanged. The MVP check still fails, as before.
- Not measured: pictures denoised by SCUNet (all of this used NLM). ADR-005 has the rest. Next: APISR. MangaNinja's 10.9 GB is still on disk, waiting for the owner's call.

## 2026-11-05 · MangaNinja's files to the Recycle Bin (owner: "Yes, move it")
- Checked first: the bin on C: is on (NukeOnDelete 0) and holds 49.7 GB, 14.7 GB of it used, so nothing older was pushed out; no other workflow or node names these files. Moved: `models/MangaNinjia` (5 files, 8.44 GB), `clip-vit-large-patch14.safetensors` (1.71 GB) and `control_v11p_sd15_lineart_fp16.safetensors` (0.72 GB). Confirmed in the bin, gone from their folders. The space comes back when the owner empties the bin.
- The node stays in `custom_nodes/ComfyUI_MangaNinjia.disabled` (16 MB), switched off. `workflows/manganinja.md` says how to bring it all back. Next: APISR.

## 2026-11-12 · Phase 5, first part: the local page, `unfilter ui` (owner: "approved, go ahead")
- Gradio 6.31 (main dependencies, so `uv sync --extra gpu` keeps it). Every gradio release needs Pillow < 13, so Pillow went from 13.0 to 12.3, the version ComfyUI runs; numpy, torch and huggingface-hub unchanged; check_env lists sm_120; tests unchanged (807 passed) before any page code.
- `ui/app.py`, thin: `pipeline.run`, the local index (`search_image`, offline) and `exact_frame.find`. The PNG is written by the new `pipeline.save_result`, shared with `unfilter restore` (one place for the metadata rules). Also `pipeline.worth_a_look` and `ComfyClient.is_running`. TDD: 14 page tests, 3 more for the helpers, and the CLI test of `ui` now checks it opens on this PC only unless `--lan`. Tests: 824 passed, 12 skipped.
- Tried live in the browser pane: sample 2 restored as `restore` does (blocks, then colour from around the gray block); search found ep 6 at 24:02 (probable, 78%), "use this frame" found the very frame at 24:03.44, and the restore became found_original. First search about 1 minute (loading DINOv2). Offline checked: all 126 page requests went to localhost, the server listened on 127.0.0.1 only, no outside connection. Sample 3 with its text mask and LaMa through the real ComfyUI via the page's restore(): letters gone, 17 painted regions in the PNG, 20.8 s.
- Two faults found live and fixed: the "worth a look" column fell off a wide table (moved first), and the best search hit was not picked (a Radio takes its label). Not tried by hand: drawing brush strokes, because the pane was hidden; the strokes-to-mask step is unit-tested.
- Not in this part: online search, the editable report, SAM masks, credit.txt. Next: APISR.
