# ComfyUI workflows for `unfilter restore --fill`

`--fill WORKFLOW.json` repaints only what no inverse could bring back (`lost_info_mask`), through
your own ComfyUI (http://127.0.0.1:8188, or `UNFILTER_COMFY_URL`). unfilter never builds the
graph: you build it in ComfyUI, give four nodes the titles below, and export it.

## 1. Set the titles

Right-click a node → **Title** → type the title exactly (lower case, one space):

| Title | Node | What unfilter does with it |
|---|---|---|
| `unfilter image` | **LoadImage** | Uploads the crop to repaint as an RGBA PNG. The transparent pixels are the part to repaint, and LoadImage's **MASK** output carries them, the same way ComfyUI's own mask editor does. Connect MASK wherever your graph needs a mask (InpaintModelConditioning, SetLatentNoiseMask, ...). End the title with the size your model works at: `unfilter image 256` for LaMa, `unfilter image 512` for SD1.5 (also the size without a number), `unfilter image 768` for Qwen, `unfilter image 1024` for SDXL / FLUX. Crops are sent at that size. For a model that only fills from the surroundings, such as LaMa, add `cut`: `unfilter image 256 cut`. Do not add it for a model that draws (see below). |
| `unfilter output` | **SaveImage** | Downloads its first image as the result. Any size is fine: it is resized back. |
| `unfilter prompt` | the positive text node (CLIPTextEncode → `text`, TextEncodeQwenImageEditPlus → `prompt`) | Optional. Gets `--prompt`. Without it, what you typed in the node stays; an empty node gets the default restoration prompt. |
| `unfilter seed` | the sampler (KSampler → `seed`, KSamplerAdvanced → `noise_seed`) | Optional. Gets `--seed` (default 0), so a run can be repeated. |

Every other node is left exactly as you set it.

## 2. Export

Menu **Workflow → Export (API)** and save the file next to this README, e.g.
`my_graph_api.json`. A file saved with plain **Save** has `"nodes"` and `"links"` in it; unfilter
refuses it and tells you to re-export.

## 3. Run

```
uv run unfilter restore IMAGE --fill src/unfilter/generative/workflows/my_graph_api.json --seed 1
```

ComfyUI must already be running (`run_comfyui.bat`, or `run_comfyui_fast.bat` for the Nunchaku
Qwen edit). If it isn't, the report says so and the picture is kept.

To repaint something no inverse can see under, such as text or a sticker over the picture, mark
it: `--mask MASK.png`, a picture the same size, white where to repaint and black (or
transparent) elsewhere. What you mark is added to the lost area and repainted at any size.
**Never mark a signature, watermark or artist's credit**: unfilter protects only the ones it
detects.

## What unfilter does around the workflow

- It runs only when the lost area is over 0.5% of the picture. Each hole (connected lost area)
  goes to the workflow in its own crop, largest first: the hole's box plus 48 px of context,
  grown to at least the size in the image title. Holes that fit in one crop share it. Other
  lost pixels in a crop are made transparent too, so the model never sees them, but they are
  pasted only on their own turn.
- **`cut` in the title:** a hole that fits a crop across (up to the size minus 96 px thick) is cut
  until every piece fits at 1:1. A thicker one is cut into pieces about as long as it is thick,
  so a solid block stays whole. The pieces go in turn, each seeing the ones before it. Not for a
  model that draws: SD1.5 drew each piece on its own (a subtitle bar became a caption bar with
  gibberish, a block two mismatched halves of a face).
- The crop is scaled so its longer side is that size, both sides a multiple of 16, and the
  result is scaled back. Diffusion models trim any other size to a multiple of 8, and the
  smaller result came back shifted.
- The result is pasted back only inside the lost area plus a 6 px rim faded by distance. Every
  other pixel is exactly as the inverses left it.
- **Lost colour only** (gray blocks, near-opaque colour layers; a `chroma_lost` detection): the
  line art and brightness are still there, so unfilter keeps the picture's lightness (CIELAB L)
  and takes only the colour (a, b) from your workflow. A plain inpainting graph at denoise 1.0
  drew a new face into sample 2's gray block; with this rule it can only colour it. A graph that
  shows the model the picture as it is can follow the drawing, such as `qwen_colorize_api.json`,
  but it is uneven: see [qwen_edit.md](qwen_edit.md).
- **Without `--fill`**, unfilter colours such a block itself, from the colours around it, stopping
  at lines (`inverse/color_transfer`; a guess, and the report says so). With `--fill` the block
  reaches your workflow gray, unless a `--reference` lines up with the picture.
- **Signatures, watermarks, credits** (any detection of those types) are never repainted, not
  even by the faded rim. The report warns when one lies in the lost area.
- The restored PNG lists every AI-painted region in `unfilter:ai_generated` (box, workflow,
  seed). The report says "AI-generated, not recovered".

## Workflows here

- `lama_api.json`: LaMa, which fills a hole from its surroundings, with no prompt. Install
  and notes: [lama.md](lama.md). The first choice for text and bars. It cannot draw what a thick
  hole hid.

- `qwen_edit_api.json`: Qwen-Image-Edit 2511. The first choice for a thick hole, such as a sticker
  or a title band: it draws what the hole hid, though never what was there. About 24 s a crop.
  Install, the graph and its limits: [qwen_edit.md](qwen_edit.md).

- `qwen_colorize_api.json`: the same model for a gray block, where only colour was lost. It follows
  the drawing but is uneven, so try seeds and look: [qwen_edit.md](qwen_edit.md).

- `klein_api.json`: FLUX.2 klein 4B. It also draws what a thick hole hid, further from the truth
  than Qwen but four to five times faster. Install, the graph and its limits:
  [klein.md](klein.md).

- `sd15_inpaint_api.json`: a plain inpainting graph for the Realistic Vision V6 inpainting
  checkpoint already in `ComfyUI/models/checkpoints`. It is a test of the plumbing: it was run on
  sample 2 on 2026-10-30. It is photo-trained, so on anime its colours are rough. On sample 3's
  letters (2026-11-02) it drew things that are not there (a small figure, a cat-like mask) when
  sent 256 px crops, half its training size. At 512 px, the size its title now names, it drew a
  plausible nose, eyebrows and fringe instead. But on clean frames with a known truth
  (2026-11-04, dB inside the hole, LaMa / SD1.5) it is far off on every shape: letters 23.9 / 15.1,
  subtitle bar 23.1 / 10.5, band 17.7 / 13.2, block 18.3 / 9.4. It draws things that are not there,
  such as a different face. Keep it as a test of the plumbing and use LaMa for holes.

- `qwen_edit_fast_api.json`: the owner's `Qwen_Edit_2509_FAST_Nunchaku.json` converted to API
  format by hand (same nodes and settings) with the four titles set. It shows the model the
  picture as it is and its prompt node asks for colour. On a gray block it was further from the
  truth than `qwen_colorize_api.json` on all 4 frames, one seed (qwen_edit.md), so that graph comes
  first. Use a server started by `run_comfyui_fast.bat`. About 2 minutes a crop, because the models
  swap on every crop. On 2026-10-30 ComfyUI 0.34.0 died once with a Windows access violation inside
  nunchaku while loading the FP4 model. On 2026-11-05 the same graph ran 21 times without a crash on
  the same Nunchaku 1.2.1, the newest stable release, so no update is needed. The cause is unknown
  and it may return: unfilter handled it (the report said ComfyUI was not running and the picture
  was kept).

MangaNinja (colouring line art from a reference) was tested on 2026-11-05 and not shipped: it failed
its criteria on a gray block, and `color_transfer` stays first. Numbers, the patched node and what is
installed: [manganinja.md](manganinja.md).

Planned (Phase 4.2): APISR.

## Judging a workflow

`uv run python scripts/fill_bench.py --fill WORKFLOW.json --seeds 0 1 2` cuts holes of 6 shapes in
clean frames (`data/fill_bench`, not committed) and compares what the workflow paints with what was
there: dB, a DINOv2 patch distance and one sheet per frame and shape. Look at the sheets: neither
number sees a seam, or a person who is not the one that was there. For a colouring workflow, add
`--shapes gray`: the block keeps its lightness and loses only its colour, and the number to read is
delta E.
