# Qwen-Image-Edit 2511 (`qwen_edit_api.json`, `qwen_colorize_api.json`)

Qwen draws. For a thick hole over a drawing, such as a sticker or a title band, it is the first
choice: nearer the truth than klein and LaMa, with no visible seam. It is not what was there: every
seed draws another face, and the report and the PNG say it is AI-generated. LaMa stays first for
text and bars.

## Install (once, in ComfyUI)

Done on the owner's PC on 2026-11-05: the first two files, 13.7 GB, both Apache-2.0 and not gated.
The other two and the ComfyUI-GGUF node were already there. No package was added.

| File | Folder in `ComfyUI/models` | From |
|---|---|---|
| `qwen-image-edit-2511-Q4_K_M.gguf` (12.84 GB) | `unet` | [unsloth/Qwen-Image-Edit-2511-GGUF](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF) |
| `Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors` (0.85 GB) | `loras` | [lightx2v/Qwen-Image-Edit-2511-Lightning](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) |
| `qwen_2.5_vl_7b_fp8_scaled.safetensors` (9.38 GB) | `text_encoders` | [Comfy-Org/HunyuanVideo_1.5_repackaged](https://huggingface.co/Comfy-Org/HunyuanVideo_1.5_repackaged), `split_files/text_encoders` |
| `qwen_image_vae.safetensors` (0.25 GB) | `vae` | [Comfy-Org/Qwen-Image_ComfyUI](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI), `split_files/vae` |

SHA-256 of the two new files: GGUF `07951f61941a81e236cbd4a9b6f250d49626b3ba518f260135bf2e01a87cf1c8`,
LoRA `22226e8d05d354bb356627d428809f5afd7819399b077238a2b70a82883a904f`.

## Run

```
uv run unfilter restore IMAGE --fill src/unfilter/generative/workflows/qwen_edit_api.json --mask MASK.png --seed 1
```

Try a few seeds and keep the one you like: they differ a lot. A `--prompt` of your own must say the
hole is yellow, because a yellow patch is all the model sees there: without that it drew a person
in a jacket, flowers or a big frame.

Every number here comes from a server started with `--use-sage-attention`, as `run_comfyui_fast.bat`
does.

## The graph

ComfyUI's own edit graph has no mask, and it would show the model what lies under the hole. This one:

| Node | Title | Why |
|---|---|---|
| LoadImage | `unfilter image 768` | at 1024 px it was further from the truth and slower; no `cut`, because a model that draws draws each piece on its own |
| GetImageSize, EmptyImage, ImageCompositeMasked | | paints the hole one flat yellow. LoadImage's IMAGE keeps the bad pixels under alpha 0, so only these nodes may read it (a live test puts two colours under the hole and gets the same picture) |
| UnetLoaderGGUF, LoraLoaderModelOnly (strength 1), CLIPLoader (`qwen_image`), VAELoader | | the four files above |
| ModelSamplingAuraFlow (shift 3.1) | | as in ComfyUI's template |
| VAEEncode, ReferenceLatent | | the painted picture, as what the model edits |
| TextEncodeQwenImageEditPlus, without `vae` | `unfilter prompt` | its `image1` is the painted picture. With `vae` connected it would force the reference to 1 megapixel. Its text stays unless you give `--prompt`, and it names the yellow |
| ConditioningZeroOut | | at cfg 1 the sampler never reads a negative prompt |
| KSampler (4 steps, cfg 1, euler, simple) | `unfilter seed` | the sampler redraws the whole crop; unfilter pastes back only the hole and its rim |
| VAEDecode, SaveImage | `unfilter output` | |

## What to expect

Holes with a known truth (`scripts/fill_bench.py`, 4 clean frames, 3 seeds, 2026-11-05; LaMa does not
change with the seed). dB inside the hole, higher is nearer (it prefers a blur). Distance: DINOv2
patches, 0 = the same.

| Hole | Qwen dB / distance | klein dB / distance | LaMa dB / distance |
|---|---|---|---|
| subtitle bar 1100 × 64 | 20.7 / 0.209 | 20.9 / 0.249 | **23.1 / 0.208** |
| KEEP RUNNING letters | 20.9 / 0.283 | 19.4 / 0.249 | **23.9 / 0.224** |
| subtitle letters | 25.0 / **0.141** | 25.7 / 0.152 | **29.6** / 0.163 |
| band 1500 × 150 | 16.6 / **0.236** | 16.3 / 0.282 | **17.7** / 0.290 |
| band 1000 × 220 | **19.2 / 0.236** | 16.8 / 0.272 | 19.0 / 0.377 |
| solid block 460 × 340 | **19.4 / 0.253** | 17.1 / 0.333 | 18.3 / 0.444 |

Criteria set before the run:

- **Thick holes, passed.** Distance below klein's on 4 frames of 4 on both the block and the 1000 px
  band, and no visible seam or mesh on any of the 24 tiles. It is also the first workflow here to
  beat LaMa on both numbers there.
- **Text and bars, failed.** It would have to beat LaMa on both numbers and it never does, so LaMa
  stays first. It can leave traces of the mask: the outline of KEEP RUNNING on all 3 seeds of a flat
  cyan frame, a faint ghost of the letters on a flat green back, the word "very" on one seed, and on
  that cyan frame a stray shape on some seeds.

Flaws seen on the thick holes' sheets, some seeds only: an eye left gray, and things that were not
there, such as a different silhouette's head or other bottles.

Sample 3's "KEEP RUNNING" (`--mask`, seeds 0, 1, 2) is where it looks best: every letter is gone with
no outline left, and it drew the eyebrows, a nose and an ear and carried on the picture's dots. LaMa
leaves a blocky nose and klein a clean patch that shows faint letters. One seed left a small yellow
patch in the hair, so look before you keep one.

Speed on the RTX 5070: about 24 s a crop at 768 px, 50 s for the first (klein 5 to 6 s, LaMa 0.5 s).
It fits the 12 GB card: about 9.5 GB of the model on the card, the rest offloaded. The whole bench
took 37 minutes.

## Lost colour: `qwen_colorize_api.json`

The same model, shown the picture as it is, because the drawing under a gray block is still there.
unfilter then keeps the lightness and takes only the colour. Use it only where colour is all that was
lost: it shows the model everything under the mask, so it is not for text or a sticker.

```
uv run unfilter restore IMAGE --fill src/unfilter/generative/workflows/qwen_colorize_api.json --seed 1
```

It **failed** the criterion set before the run, a colour difference below both LaMa's and klein's on
3 frames of 4: it passed 2. CIEDE2000 inside a 460 × 340 gray block, lower is nearer, mean of 3 seeds
(LaMa does not change with the seed):

| Frame | Qwen | klein | LaMa |
|---|---|---|---|
| ep1, a flat green back | **0.78** | 1.84 | 1.28 |
| ep3, a jacket and a coat | 6.04 | 5.56 | **5.36** |
| ep5, a flat cyan glow | 18.52 | 2.54 | **1.41** |
| ep6, a face | **4.03** | 7.90 | 7.65 |
| mean | 7.34 | 4.46 | **3.93** |

Where it works it is the only one that follows the drawing: on the face the skin is right and the
shadow stays dark, where LaMa and klein spread a pink glare across it. But it is uneven. On the flat
cyan frame it left a pale rectangle on all 3 seeds, and some seeds on the jacket and the face did too.
Seed 0 alone passed 3 frames of 4, which is why 3 seeds are measured.

On sample 2's real gray block, seeds differ by eye: seed 1 gave a skin tone and dark red hair close to
the source frame's, seed 0 cream with mint patches, seed 2 stayed almost gray. Try seeds and look.

Compared on seed 0 only, mean CIEDE2000: this graph 5.5, the owner's Nunchaku graph
(`qwen_edit_fast_api.json`: 2509, 30 steps, cfg 7) 17.6, and 2511 at 20 steps, cfg 4 without the LoRA
22.6. Both of those filled the block with one wrong colour (red, green) and a visible rectangle, at
about 2 minutes a crop. With "face, eyes" in the prompt both this graph and the Nunchaku graph drew a
face on a back, so this graph's prompt says nothing of faces. Three other wordings and a noise mask did
not cure the flat frame.

## Tried and left out

On the block, seed 0, unless it says otherwise (`docs/progress.md`):

- **A LaMa pre-fill**, as klein has. On 2509 the eyes closed and a rectangle of drifted tone showed; on
  sample 3 with 2511 the letters' shapes stayed as flat tone.
- **A noise mask.** It left thin lines of the yellow along the block's edge and tinted the hole.
- **20 steps at cfg 4 without the LoRA.** 13.9 dB / 0.461 against 20.3 / 0.265, and 127 s a crop. It
  drew a city over a plain frame and left a visible rectangle.
- **1024 px.** 18.0 / 0.291 against 20.3 / 0.265.
- **No image in the text encoder.** It drew flowers in the corners and a green eye.
- **Painting further than the hole** (16 px), to keep an outline out of what is pasted. Letters went
  from 20.1 / 0.293 to 14.2 / 0.352, with broken black lines.
- **Gray, magenta or bright green instead of yellow.** Gray scored a little better on the block
  (20.2 / 0.240, 3 seeds), but on sample 3 gray and magenta left the letters' outlines on the one seed
  tried and bright green on 1 seed of 3. Yellow left them on none of 3.
- **FluxKontextMultiReferenceLatentMethod and CFGNorm**, from ComfyUI's template. The pixels came out
  the same with or without them, so they are not in the graph.
