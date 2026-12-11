# Filter taxonomy

✅ invertible · ⚠️ partly · ❌ regenerate (plausible result, not the original)

Each row = one module in `synth/filters/` + (where possible) one in `inverse/`.

| Filter | Invertible | Inverse method | Libraries / models | Quality | Difficulty |
|---|---|---|---|---|---|
| curves / levels (global) | ✅ if not clipped | per-channel curve fit / histogram match | NumPy, skimage.exposure | very high | ⭐ |
| hue_shift | ✅ | rotate hue back in LCh | OpenCV, colour-science | high | ⭐ |
| blend_overlay (multiply/screen/overlay/soft_light/normal+opacity) | ⚠️ | per-region least-squares fit of color+opacity, invert | NumPy, SciPy optimize | high except near 0/255 | ⭐⭐ |
| grayscale / blend "color" | ❌ chroma lost | keep luminance, colorize from reference | MangaNinja, ColorFlow, FLUX/Qwen edit | medium | ⭐⭐⭐ |
| gradient_map / duotone | ❌ mostly | inverse LUT → luminance, then recolor | NumPy + colorization | medium | ⭐⭐⭐ |
| posterize / threshold | ❌ | dequantize + regenerate | guided filter, ControlNet lineart | low–medium | ⭐⭐⭐⭐ |
| invert | ✅ | 1 − x | NumPy | perfect | ⭐ |
| oversaturate | ⚠️ | reduce chroma in LCh; clipped areas guessed | colour-science | medium–high | ⭐⭐ |
| rgb_split (translation) | ✅ | phase correlation R,B vs G, shift back | skimage.registration, cv2.phaseCorrelate | high | ⭐⭐ |
| chromatic_aberration (radial) | ✅ mostly | per-channel scale estimate | cv2.findTransformECC | high | ⭐⭐⭐ |
| glitch_bars | ⚠️ | per-row offset + band segmentation, shift back; overwritten → inpaint | NumPy, SciPy, LaMa | medium–high | ⭐⭐⭐ |
| halftone | ⚠️ near-full | FFT notch / learned descreen | NumPy FFT, deep-descreen | high on flat areas | ⭐⭐ |
| am_halftone (colour / AM screen, dots follow the tone) | ❌ detail < cell | lattice low-pass (Brillouin zone) inside the screen mask; finer detail → generative | NumPy FFT | medium (soft) | ⭐⭐⭐ |
| scanlines | ✅ near-full | notch on vertical axis of spectrum | NumPy FFT | high | ⭐⭐ |
| grain / noise | ⚠️ | denoise | OpenCV NLMeans, BM3D, SCUNet | high | ⭐ |
| jpeg | ❌ | artifact removal | FBCNN, APISR | medium–high | ⭐⭐ |
| sharpen | ⚠️ | mild deconvolution | scikit-image | medium | ⭐⭐ |
| bloom / glow | ⚠️ | estimate highlight layer, subtract | OpenCV | medium | ⭐⭐⭐ |
| vignette | ✅ | fit radial gain, divide | NumPy, SciPy | high | ⭐ |
| text_overlay | ❌ | text mask → LaMa (background) / diffusion + reference (face) | SAM 3, LaMa, FLUX.2 klein | medium | ⭐⭐⭐⭐ |
| grunge_texture | ⚠️ | frequency separation or regenerate | OpenCV + generative | low–medium | ⭐⭐⭐⭐ |

**Synthetic modules** (`src/unfilter/synth/filters/`, Phase 2.1–2.2): one per row, same name,
except: curves / levels → `curves`; grayscale / blend "color" → `grayscale_region` (box to gray)
and `color_blend` (box takes a colour); posterize / threshold → `posterize`; grain / noise →
`grain`; bloom / glow → `bloom`. Each says `LOSSY` and returns a `lost_mask`.

## Detection signals
| Signal | Method | Decides |
|---|---|---|
| FFT peaks | local maxima in log spectrum away from DC; vertical axis = scanlines, 2D lattice = halftone | notch + params |
| channel misalignment | phase correlation R-G, B-G (global and per tile) | rgb_split / radial CA |
| row discontinuity | cross-correlation row i vs i+1 on gradients | glitch_bars |
| palette size | color count after quantize, spiky histogram | posterize / gradient_map |
| chroma stats | chroma ≈ 0 → grayscale; clustered hue → duotone/overlay | invert vs colorize |
| rectangular edges | Hough lines + two-sided color statistics | color blocks |
| clipping | fraction of pixels at 0 / 1 | → lost_info_mask |
| noise level | skimage.restoration.estimate_sigma | grain |
| learned classifier (Phase 6) | multi-label CNN trained on synthetic chains | multiple filters |

Start rule-based (debuggable); add the classifier later. Every detector returns
`type, params, confidence, mask` as JSON so the UI can edit it.

## Presets (for synth/presets.py)
- `eva_blocks` — 3–6 axis-aligned rectangles, each grayscale / multiply / overlay /
  color tint, then grain, then JPEG (q 60–85). At least one gray block, lightened with a gray
  screen; multiply ≤ 0.7 opacity. (sample image 2)
- `cyber_glitch` — posterize → black/yellow/white gradient map (black up to 30–45% luma) →
  glitch_bars + rgb_split → grunge (mostly thin cracks, few small blotches). (sample image 1)
- `neon_halftone` — brighten (curves) → oversaturate → text_overlay → halftone → scanlines →
  big rgb_split (10–18 px) → noise. (sample image 3)

Tuned 2026-10-21 against the real samples with `scripts/preset_sheet.py` (numbers in
docs/progress.md). Each preset imitates one picture, so they are a starting point, not a
ground truth.
