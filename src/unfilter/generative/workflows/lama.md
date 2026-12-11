# LaMa (`lama_api.json`)

LaMa ("big-lama", Suvorov et al. 2021, Apache-2.0) fills a hole from what is around it: it
carries on lines, flat colours and textures across the gap. It has no prompt and draws nothing
new, so it is the safe first choice for holes such as text over the picture or a sticker. It
cannot invent a face or an eye that is gone; it smooths over it.

## Install (once, in ComfyUI)

Done on the owner's PC on 2026-11-02:

1. The node pack (GPL-3.0; it runs inside ComfyUI, and unfilter only talks to it over HTTP):

   ```
   cd <your ComfyUI folder>\custom_nodes
   git clone https://github.com/Acly/comfyui-inpaint-nodes.git
   ```

2. The model, 205 MB, into `ComfyUI\models\inpaint\big-lama.pt` (create the folder):
   https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt
   (md5 `e3aa4aaa15225a33ec84f9f4bc47e500`).

3. Restart ComfyUI. `http://127.0.0.1:8188/object_info/INPAINT_LoadInpaintModel` must list
   `big-lama.pt`.

## Run

```
uv run unfilter restore IMAGE --fill src/unfilter/generative/workflows/lama_api.json
```

With text or a sticker over the picture, mark it (white on black, same size) and add
`--mask MASK.png`. Never mark a signature, watermark or credit.

## What to expect

- The graph: LoadImage (`unfilter image 256 cut`) → Inpaint (using Model) (`unfilter seed`) with
  big-lama.pt → SaveImage (`unfilter output`). The mask is LoadImage's MASK output, i.e. the
  pixels unfilter made transparent.
- `--prompt` is ignored (there is no text node) and `--seed` changes nothing: LaMa is
  deterministic (seeds 0 and 1 gave the same pixels).
- The node pads each crop to a square and resizes it to 256 × 256 px for LaMa, then back. A big
  crop loses detail inside the hole, so the title asks for 256 and `cut`, and unfilter cuts each
  hole into pieces that fit such a crop. A hole up to 160 px thick is never shrunk, however long
  it is. A thicker hole's crop is shrunk to 256 by unfilter, averaging the pixels, not by the
  node, which keeps every n-th pixel.
- Outside the hole the node returns the crop untouched (checked: max difference 0).
- Speed on the RTX 5070: about 5 s for the first crop (model load), 0.5 s after that.
- Holes with a known truth (4 clean episode frames, 2026-11-04, dB inside the hole, one crop →
  cut): subtitle bar 1100 × 64 20.4 → 23.1, KEEP RUNNING letters 20.9 → 23.9, band 1500 × 150
  16.1 → 17.7, band 1000 × 220 17.8 → 18.9, subtitle letters 28.1 → 29.6. A solid block 460 × 340
  stays one crop (18.3): LaMa cannot draw back the eyes under it, whatever the crop.
- Sample 3 (2026-11-04), "KEEP RUNNING" over a face, 23.2% of the picture in 17 crops, 19 s in
  all: every letter gone, the dots and most of the eyebrows carried on crisply, no new objects.
  The tone can come back slightly patchy and yellower, and colour fringes left outside the mask
  get carried along, so mask a letter's rim too.
