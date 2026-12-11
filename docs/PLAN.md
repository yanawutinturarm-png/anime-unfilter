# anime-unfilter — Project Plan

## 1. Goal
A local tool that takes a heavily filtered anime image (glitch, RGB split, color
blocks, halftone, scanlines, posterize, text overlay…) and returns the closest
possible version of the original, while clearly separating:
- **recovered** pixels (mathematically inverted) — shown green in the UI
- **regenerated** pixels (AI guessed, information was lost) — shown orange in the UI

## 2. Core principle
A filter is reversible only if it did not destroy information.
- Invertible: curves/levels, hue shift, color inversion, RGB split / chromatic
  aberration, vignette, most blend-mode overlays (multiply/screen/overlay) away from
  0/255, halftone and scanlines (periodic → FFT notch).
- Lossy → regenerate: grayscale, gradient map/duotone, posterize/threshold, clipped
  saturation, text overlays, heavy JPEG, grunge texture.
- Order matters: undo in reverse order (e.g. denoise grain before fitting curves).
- 8-bit JPEG from Pinterest amplifies errors when inverting near 0/255.

## 3. Prior art (summary)
- Instagram filter removal: IFRNet (CVPRW 2021, PSNR 30.46 / SSIM 0.864 on IFFI),
  CIFR (SSIM 0.880), AIM 2022 challenge (winner ~34.7 dB). Global color filters on
  photos only — no glitch, no text, no anime.
- Pieces to assemble: deep descreen / FFT notch, LaMa inpainting, SAM 3 segmentation,
  MangaNinja / ColorFlow reference colorization, APISR anime SR,
  `lineart_anime_denoise` preprocessor.
- Instruction editing (Oct 2026): FLUX.2 [klein] 4B (Apache 2.0, ~8–13 GB),
  Qwen-Image-Edit-2511 (Apache 2.0, 20B; GGUF Q4 ~13 GB), Qwen-Image-2.1 (research
  license, mask + up to 10 refs). Useful only with mask + official reference images;
  alone they change faces and invent colors.
- Reverse search: trace.moe (anime frames → episode + timestamp; heavy color filters
  hurt recall), SauceNAO, ascii2d (color + feature search), IQDB, Google Lens.
- Gap: no tool that (1) detects which filters were applied, (2) inverts analytically
  first, (3) regenerates only lost regions, (4) targets anime edits.

## 4. The three sample images (observed)
Put copies in `data/real/` (gitignored). Personal test use only.

### 4.1 `1000107872.jpg` — Cyberpunk Edgerunners fan art (David Martinez)
- Seen: yellow/black/white palette (posterize + gradient map), horizontal glitch bars
  with RGB-split fringes (red/green/magenta/blue) across face, shoulders and collar,
  grunge/crack texture, halftone dots in the yellow, title lettering, "DAVID MARTINEZ"
  text on the left.
- Recoverable: glitch-bar offsets, RGB fringes, line structure.
- Not recoverable: real colors (skin, hair, jacket), detail inside solid black areas.
- Note: almost certainly designed this way — there is no "unfiltered original".
  Result = re-interpretation in David's official colors. Use SauceNAO/ascii2d to find
  and credit the artist.
- Difficulty: ⭐⭐⭐⭐

### 4.2 `1000107873.jpg` — Cyberpunk: Edgerunners close-up, color blocks (MVP target)
- Source: Cyberpunk: Edgerunners (owner confirmed 2026-10-21; first guessed "Evangelion-style",
  and online trace.moe's 45.7% Evangelion hit was wrong). All 3 samples are Edgerunners.
- Seen: axis-aligned rectangles: top-left grayscale (desaturated), top-right
  dark maroon tint, a red block over the right eye, bottom-left beige, bottom teal
  blocks on the sides, plus film grain and painted dark streaks.
- Recoverable: tinted blocks (multiply/overlay/color) via per-block fit + invert.
- Not recoverable: chroma in the grayscale block → color transfer from neighbouring
  blocks / a trace.moe reference frame.
- Best first try: trace.moe with the grayscale or least-filtered crop — may return
  the exact source frame.
- Difficulty: ⭐⭐ — pure classical pipeline. **This is the MVP.**

### 4.3 `1000107874.jpg` — Cyberpunk: Edgerunners face with "KEEP RUNNING" overlay
- Seen: big yellow halftone text over eyes/nose/mouth, halftone dots, horizontal
  scanlines, strong RGB split / chromatic aberration (cyan/magenta edges), neon
  oversaturation (cyan, green, yellow, red), noise.
- Order to undo: light denoise → RGB realign → FFT notch (halftone + scanlines) →
  text mask (yellow threshold + SAM 3 "text") → desaturate in LCh →
  diffusion inpaint face region with official reference → re-search.
- The text covers the eyes → face area will be regenerated, not recovered.
- Difficulty: ⭐⭐⭐⭐⭐

## 5. Architecture
```
input.png
  → [1] Reverse search (trace.moe / SauceNAO / ascii2d / IQDB) ──► FOUND → done + credit
  → [2] Detect: FFT peaks, channel shift, row glitch, palette, chroma, regions,
        clipping → FilterReport.json   (editable in UI)
  → [3] Analytic inverse (reverse order): denoise → text mask → glitch realign
        → RGB/CA align → FFT notch → per-region blend invert → curves/LUT
        → color transfer   ⇒ restored.png + lost_info_mask.png
  → [4] Generative ONLY where lost_info_mask > 0 (ComfyUI HTTP API):
        LaMa | FLUX.2 klein / Qwen edit + mask + reference | MangaNinja | APISR
  → [5] Re-search loop (back to 1) + before/after + metrics
```

### Tech stack
| Layer | Choice |
|---|---|
| Env | Python 3.12 + uv |
| Classical | NumPy, SciPy, OpenCV, scikit-image, colour-science |
| DL | PyTorch stable >= 2.7, cu128 build |
| Segmentation | SAM 3 via ultralytics |
| Generative | ComfyUI as separate server (API) — alt: diffusers |
| UI / CLI | Gradio (ImageEditor, ImageSlider) / Typer |
| Tests / metrics | pytest; PSNR, SSIM, LPIPS, CIEDE2000 |

### VRAM guide
- 8 GB: FLUX.2 klein 4B (GGUF/FP8), LaMa
- 12 GB: klein 4B FP8, Qwen-Edit-2511 GGUF Q4_0
- 16 GB: klein 4B BF16, Qwen-Edit-2511 Q4_K_M, MangaNinja
- 32 GB: klein 9B, Qwen-Edit-2511 FP8
Check `nvidia-smi` and pick.

## 6. Repo structure
```
anime-unfilter/
├── CLAUDE.md  README.md  pyproject.toml  .gitignore
├── .claude/commands/{bench.md, visual-check.md}
├── docs/{PLAN.md, progress.md, taxonomy.md, prompts.md, decisions.md}
├── src/unfilter/
│   ├── cli.py  io.py  report.py  pipeline.py  metrics.py
│   ├── search/      tracemoe.py saucenao.py links.py variants.py
│   ├── synth/       filters/*.py chain.py presets.py
│   ├── detect/      fft_peaks.py channel_shift.py glitch_rows.py regions.py palette.py
│   ├── inverse/     denoise.py align.py notch.py blend_invert.py curves.py color_transfer.py
│   ├── generative/  comfy_client.py workflows/*.json
│   └── ui/app.py
├── tests/
├── scripts/  check_env.py bench.py contact_sheet.py
├── data/     (gitignored) clean/ real/ refs/
└── runs/     (gitignored)
```

## 7. Roadmap (8–12 h/week)
| Phase | Work | Deliverable | Time |
|---|---|---|---|
| 0 Setup | PyTorch cu128, check_env, skeleton, read IFRNet/LaMa/MangaNinja, try image 2 by hand in GIMP | check_env passes | 1–2 wk |
| 1 Reverse search | trace.moe, SauceNAO, links, cache, variants | `unfilter search` | 1 wk |
| 2 Synthetic + eval | all filters, random_chain, presets, metrics, bench, contact sheet | tests + bench | 2–3 wk |
| 3 Classical inverse | denoise, align, glitch, notch, regions, blend invert, curves, color transfer, lost mask | `unfilter restore` (**MVP**) | 4–6 wk |
| 4 Generative | ComfyUI client, LaMa, klein edit, Qwen edit, MangaNinja, APISR | images 1 & 3 plausible | 4–6 wk |
| 5 Gradio UI | search+credit, report editor, SAM masks, refs, before/after | `unfilter ui` | 2–3 wk |
| 6 Learned model (opt.) | small residual restorer + filter classifier on synthetic data | `.pt` + bench | 4–8 wk |
| 7 Packaging | README TH/EN, ETHICS.md, demo GIF | v1.0 | 1–2 wk |

MVP ≈ 8–11 weeks. Full (no Phase 6) ≈ 5–6 months; with Phase 6 ≈ 7–8 months.

### MVP definition
`unfilter restore input.png -o out.png --report report.json [--reference ref.png]`
on color-block edits (image 2 style): denoise → find blocks → fit blend mode/color/
opacity per block → invert where possible → mark chroma-lost blocks → optional
color transfer from reference.

**Pass criteria** (100 synthetic `eva_blocks` samples): invertible blocks mean
ΔE00 < 3 and PSNR > 32 dB; block edges found ≥ 90%; all tests green; 1024 px image
< 10 s on CPU.

## 8. Evaluation
- Synthetic generator = test oracle + benchmark + training data.
- Metrics: PSNR, SSIM, LPIPS, **CIEDE2000 (main)**, identity similarity (CLIP/DINOv2
  cosine vs official reference). Report separately for "info kept" vs "info lost"
  regions.
- Clean data: frames captured with ffmpeg from anime you legally own/stream, private
  only. 500–2,000 frames, random crops 256–512 px.
- Real test set: 20–30 real edits (private), judged by eye.

## 9. Risks
| Risk | Mitigation |
|---|---|
| Blackwell dependency hell | separate envs; no xformers (use SDPA); check_env after every install |
| Scope creep | MVP locked to image 2; new filter needs a synthetic test first |
| Generative changes the face | mask + reference + identity metric + seed choice |
| Real ≠ synthetic | keep a real test set, inspect by eye |
| Search API limits | cache, backoff, fallback to browser links; check trace.moe `/me` quota |
| Non-commercial licenses | default to Apache 2.0 models |
| Burnout | tasks of 1–2 h that end in a commit |
| Claude context bloat | `/clear` between tasks; restart from CLAUDE.md + PLAN.md + progress.md |

## 10. Blackwell setup notes
- Driver 570+. `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
- Verify: `torch.cuda.get_device_capability() == (12, 0)` and `sm_120` in
  `torch.cuda.get_arch_list()`.
- `no kernel image is available` with sm_120 present → culprit is an extension
  (xformers, flash-attn, bitsandbytes, sageattention, a ComfyUI custom node).
- ComfyUI: recent portable/desktop build, `--disable-xformers`, delete `torch`/
  `xformers` lines from custom-node requirements before installing.
- Windows works (ComfyUI portable easiest); WSL2/Linux has better wheel coverage
  and makes Claude Code's shell commands match.

## 11. Ethics
- Personal / learning use. Recovered images are still the artist's / studio's work;
  never repost as your own. Portfolio demos use synthetic images.
- No watermark/signature removal. "Copy credit" button is a headline feature.
