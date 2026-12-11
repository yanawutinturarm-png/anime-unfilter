# FLUX.2 klein 4B (`klein_api.json`)

klein draws. LaMa only carries on what is around a hole, so under a thick hole it can never bring
back an eye or a jacket; klein draws one. It is not what was there: every seed draws a different
person. Use LaMa for text and bars. For a thick hole [Qwen](qwen_edit.md) is now nearer the truth on
all 4 frames with no visible seam, so klein is for when its 5 s a crop matters more than Qwen's 24 s.
The report and the PNG say it is AI-generated.

## Install (once, in ComfyUI)

Done on the owner's PC on 2026-11-04 (16.5 GB with the base model, which the graph does not use).
All Apache-2.0, none gated. It needs the LaMa node and model too: see [lama.md](lama.md).

| File | Folder in `ComfyUI/models` | From |
|---|---|---|
| `flux-2-klein-4b-fp8.safetensors` (4.07 GB) | `diffusion_models` | [black-forest-labs/FLUX.2-klein-4b-fp8](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8) |
| `qwen_3_4b.safetensors` (8.04 GB) | `text_encoders` | [Comfy-Org/flux2-klein-4B](https://huggingface.co/Comfy-Org/flux2-klein-4B), `split_files/text_encoders` |
| `flux2-vae.safetensors` (0.34 GB) | `vae` | [Comfy-Org/flux2-klein-4B](https://huggingface.co/Comfy-Org/flux2-klein-4B), `split_files/vae` |

## Run

```
uv run unfilter restore IMAGE --fill src/unfilter/generative/workflows/klein_api.json --mask MASK.png --seed 1
```

Try a few seeds and keep the one you like: they differ a lot. If a **face** is hidden, say so, or
the eyes tend to come back closed. This prompt gave open eyes on all 3 seeds:

```
--prompt "Restore the masked area of this anime frame. Keep the exact line art, face shape, eye shape and pose. Clean cel shading, no text, no glitch, no halftone, no scanlines, natural anime colors."
```

Do not use it on a picture without a face: it drew an eye on a character's back.

## The graph

ComfyUI's own klein edit graph has no mask, and its reference would show the bad pixels. This one:

| Node | Title | Why |
|---|---|---|
| LoadImage | `unfilter image 1024` | 1 megapixel is klein's size; no `cut`, because a model that draws draws each piece on its own |
| INPAINT_LoadInpaintModel, INPAINT_InpaintWithModel | | LaMa fills the hole first: no bad pixel reaches klein |
| UNETLoader, CLIPLoader (`flux2`), VAELoader | | the three files above |
| CLIPTextEncode | `unfilter prompt` | gets `--prompt`, or the default prompt |
| ConditioningZeroOut | | the distilled model takes no negative prompt |
| VAEEncode, 2 × ReferenceLatent | | the filled picture, as what klein sees |
| SetLatentNoiseMask | | LoadImage's MASK: only the hole is redrawn |
| GetImageSize, Flux2Scheduler (4 steps), KSamplerSelect (euler), CFGGuider (cfg 1), SamplerCustomAdvanced | | as in ComfyUI's template |
| RandomNoise | `unfilter seed` | gets `--seed` |
| VAEDecode, SaveImage | `unfilter output` | |

## What to expect

Holes with a known truth (`scripts/fill_bench.py`, 4 clean frames, 3 seeds, 2026-11-04). dB inside
the hole, higher is nearer (it prefers a blur). Distance: DINOv2 patches, 0 = the same.

| Hole | klein dB / distance | LaMa dB / distance |
|---|---|---|
| subtitle bar 1100 × 64 | 20.9 / 0.249 | **23.1 / 0.208** |
| KEEP RUNNING letters | 19.4 / 0.251 | **23.9 / 0.224** |
| subtitle letters | 25.7 / **0.154** | **29.6** / 0.163 |
| band 1500 × 150 | 16.3 / **0.283** | **17.7** / 0.290 |
| band 1000 × 220 | 16.8 / **0.274** | **18.9** / 0.377 |
| solid block 460 × 340 | 17.1 / **0.336** | **18.3** / 0.444 |

- LaMa is ahead on dB everywhere, and klein never beats it on both numbers. On the subtitle letters
  and the 1500 px band klein is only slightly nearer by distance, so LaMa stays first for those.
- Thick holes are where klein is clearly nearer by distance, on 3 frames of 4; it loses on the fourth.
- Flaws seen on the sheets, some seeds only: a patch whose tone drifted, with a visible edge; a
  **different character** drawn over a faint silhouette; closed eyes without the face prompt.
- On a picture full of dots (sample 3) the fill is clean, so faint letter shapes still show against
  the dots. It did draw an ear, eyelids and a nose there, which LaMa cannot.
- Speed on the RTX 5070: about 5–6 s a crop at 1024 px, 20 s for the first (the models load).

Tried and left out (`docs/progress.md`): partial redraw (no better than LaMa on the block), the base
model at 20 steps (about 8× slower, generic big eyes, lower dB), and a Poisson paste (softens the
tone patches but adds a dark smudge where drawn dark meets a real light area).
