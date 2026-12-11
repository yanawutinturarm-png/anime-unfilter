# MangaNinja: tested, not shipped

MangaNinja colours line art from a reference picture. It was tested on 2026-11-05 for the case the
others cannot do: a gray block, where only colour is lost, with a reference that does not line up.
It failed all three criteria set before the run, so there is no `manganinja_api.json` and
`unfilter restore` cannot use it. `color_transfer` stays first for lost colour.

## The verdict

A gray block cut in 4 clean frames (`fill_bench`'s `gray` hole), delta E inside it, lower is nearer.
The reference is another moment of the same scene, picked on scan sheets before any score: ep 1 at
842 s, ep 3 at 590 s, ep 5 at 710 s, ep 6 at 1437 s. Only ep 6's lines up with its frame. MangaNinja's
row is its best setting (below), 3 seeds.

| | ep 1 | ep 3 | ep 5 | ep 6 | mean |
|---|---|---|---|---|---|
| LaMa, no reference | 1.28 | 5.36 | 1.41 | 7.65 | 3.93 |
| `color_transfer` | 2.86 | 7.74 | 2.63 | 2.83 | 4.02 |
| MangaNinja | 3.12 | 23.22 | 25.18 | 3.82 | 13.83 |

| Criterion, set first | Result |
|---|---|
| Mean delta E under LaMa's 3.93 | 13.83: failed |
| Under `color_transfer` on 3 frames of 4 | 0 of 4: failed |
| No visible rectangle on 10 tiles of 12 | 1 of 12, by eye: failed |

The model follows the lines closely and its colours can be right. On ep 1 and ep 6 the reference
shows the same subject at about the same size, and the results are close. Where it finds no match it
uses its own idea of colour: the lime jacket came back orange, pale blue or white, and the cyan fog
came back cream. The settings were tuned on these same 4 frames, so they favour the model, and it
still failed.

| Setting | Mean, seed 0 | Mean, 3 seeds |
|---|---|---|
| Crop 512, reference centre square, guidance 9 / 15 | 19.61 | |
| The same, guidance 15 / 9 | 19.13 | |
| The same box of the reference as the crop | 19.77 | |
| Crop without colour (the block's rim is no longer drawn as a line) | 15.89 | |
| Crop grown to 1080 px, the reference's scale, without colour | 11.88 | 14.45 |
| The same, in colour | 15.42 | |
| The same without colour, guidance 15 / 9 | 11.93 | |
| The same without colour, whole reference squeezed to a square | 12.33 | **13.83** |
| The whole frame and the whole reference, both squeezed | 13.09 | |

## Real samples

Sample 2's gray block against its source frame (delta E, left gray: 25.46; sheet:
`runs/manganinja/s2_sheet.png`, not committed):

| Reference | `color_transfer` | MangaNinja, seeds 0 / 1 / 2 |
|---|---|---|
| The same shot, 6 s earlier (lines up at 0.75) | 17.58 | 19.33 / 18.15 / 18.81 |
| Another shot of the same man (ep 6, 664 s) | 27.65, blue speckle on the face | 23.91 / 28.21 / 26.12 |

With another shot, seeds 0 and 2 give the skin a believable tone, far better to look at than
`color_transfer`'s speckle. Seed 1 leaves the face almost gray. So it can be worth a try by hand when
no reference lines up, but it needs several seeds and a look. The very frame was not run: `pipeline`
returns that frame as the answer before any stage.

Sample 3's text mask, seeds 0 / 1 / 2, with LaMa filling the letters first
(`runs/manganinja/s3_sheet.png`): KEEP RUNNING stays readable as gray-brown letters on all three. It
has no line art under the letters to colour, and it recolours the whole crop, so the letters' shapes
show against the picture. This was expected.

## Colour anchored to the rim

Found on the way, and better than the model. The colour around the hole is known, and an answer's
error varies slowly. So keep the answer's colour differences inside the hole and add a smooth offset
that reaches the real colour at its rim: a, b = answer + h, where h is harmonic inside the hole
(Poisson image editing on a and b only). No rectangle can be left, by construction.

| Gray block, as above | ep 1 | ep 3 | ep 5 | ep 6 | mean |
|---|---|---|---|---|---|
| The rim alone, no answer, no reference | 2.50 | 6.97 | 0.67 | 6.76 | 4.22 |
| MangaNinja anchored, 3 seeds | 1.99 | 6.55 | 1.78 | 3.15 | 3.37 |
| `color_transfer` anchored | 1.18 | 4.22 | 0.61 | 2.53 | 2.14 |

It only helps where the rim is true, as it is on these frames. Sample 2's neighbours are other
colour blocks, so it pulls the face towards their colours. With the reference that lines up,
`color_transfer` goes from 17.58 to 26.57. With another shot it goes from 27.65 to 23.68, but leaves
a yellow cheek.

This led to something better, and it is built: since 2026-11-05, unless a reference lines up,
`inverse/color_transfer` spreads the rim's colours and stops them at lines, with no model and without
using the reference, and a plain `unfilter restore` does it too. On ep 1, 3 and 5 it gives 0.53, 2.72 and 0.61, so the bar for any colouring
model is now far lower than the table at the top. Numbers and limits: `docs/decisions.md`, ADR-005.

## What was installed

Downloaded 10.88 GB, SHA-256 checked, no package added. On 2026-11-05, at the owner's word, the seven
files below went to the Recycle Bin: the space comes back when it is emptied, and until then they can
be restored to where they were. The node (16 MB) is still in ComfyUI, switched off: ComfyUI skips a
folder ending in `.disabled`.

| File | Folder in `ComfyUI/models` | From | SHA-256 |
|---|---|---|---|
| `controlnet.pth` (1.445 GB) | `MangaNinjia` | [Johanan0528/MangaNinjia](https://huggingface.co/Johanan0528/MangaNinjia) | `08df173edd02005887dae404fddc5b3f7e64e99b50fac66193597a4870eaaea3` |
| `denoising_unet.pth` (3.438 GB) | `MangaNinjia` | same | `819f21a628c4504aafe0e43aad4fd8db7ee49c20e814b86dda875695ec4c2946` |
| `reference_unet.pth` (3.438 GB) | `MangaNinjia` | same | `d2ba65b59f874c242fafd6abffbc2a29955b44208018967b7924255384e8c367` |
| `point_net.pth` (0.103 GB) | `MangaNinjia` | same | `233ea18732ed9639cbf5e6586ed4095b7bc4e61f5116ca16d6557a7b536b802a` |
| `sk_model.pth` (0.017 GB) | `MangaNinjia` | [lllyasviel/Annotators](https://huggingface.co/lllyasviel/Annotators) | `c686ced2a666b4850b4bb6ccf0748031c3eda9f822de73a34b8979970d90f0c6` |
| `clip-vit-large-patch14.safetensors` (1.711 GB, the repo's `model.safetensors`) | `clip` | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) | `a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb` |
| `control_v11p_sd15_lineart_fp16.safetensors` (0.723 GB) | `controlnet` | [comfyanonymous/ControlNet-v1-1_fp16_safetensors](https://huggingface.co/comfyanonymous/ControlNet-v1-1_fp16_safetensors) | `10559106d1bb8196298b7a81565ede9279295d2b2df15165b9dbe189994def56` |

The last file was there only because the loader wants a name from that folder: `controlnet.pth`
overwrites every weight in it. `Realistic_Vision_V6.0_NV_B1_fp16.safetensors` was already there and
gives the VAE; the two `.pth` UNets overwrite its UNet. The five `.pth` pickles name only tensors and
`OrderedDict` (read with pickletools before the first load).

The node is [smthemex/ComfyUI_MangaNinjia](https://github.com/smthemex/ComfyUI_MangaNinjia) at
`ab10b8a4e4628d3d778edf115a2ae8fbbe5817d4`, in `custom_nodes/ComfyUI_MangaNinjia.disabled`, with
[manganinja_node.patch](manganinja_node.patch) applied. To use it again, put the seven files back
(from the Recycle Bin, or download them and check the SHA-256 above), then rename the folder without
`.disabled`. To install the node from scratch, clone that commit, then run this in its folder:

```
git apply --ignore-whitespace PATH/TO/manganinja_node.patch
```

**Licence:** the code is CC BY-NC 4.0, and the weights' card says Apache-2.0. Treat the stricter one
as binding: personal, non-commercial use only. The [official repo](https://github.com/ali-vilab/MangaNinjia)
pins torch 2.3, which cannot run on this card's sm_120.

## What the patch changes

17 lines in, 15 out, all needed on ComfyUI 0.34's packages (diffusers 0.41, transformers 5.16):

- **xformers:** the node calls it without a guard, and xformers is banned here. The call is gone. The
  default attention is the only one that reads the node's separate value stream, so nothing is lost.
- **`strict=False` hid missing weights:** every load now fails loudly if a weight is not in its file.
  All of them load.
- **CLIP text keys:** transformers 5 has no `text_model.` in them, so the old load filled nothing.
- **`CLIPFeatureExtractor`:** gone from transformers 5. The pipe now loads without it and without the
  safety checker, because only its VAE and UNet are used.
- **`import matplotlib`:** unused and not installed. Removed.

The node's own test case (`test_cases/hz0.png`, `hz1.png`) colours correctly, so the patch did not
break the model. The same seed repeats to the digit. About 56 s for the first crop, which loads the
models, then about 19 s a crop (25 steps), with 9.9 GB on the card in one reading. The server ran with
`HF_HUB_OFFLINE=1` and had no connection outside the PC when checked after the runs.

## The graph that was tested

| Node | Title | Notes |
|---|---|---|
| LoadImage | `unfilter image 512` | the crop |
| LoadImage | `unfilter reference` | `comfy_client` cannot upload this yet: the scratch runs put the file there by hand |
| ImageScale ×2 | | both to 512 × 512, not cropped: the model's point matrices are 512 × 512 |
| MangaNinjiaLoader | | the checkpoint, the full CLIP and the controlnet file above. ComfyUI's `clip_l.safetensors` has no vision tower |
| MangaNinjiaSampler | `unfilter seed` | 25 steps, guidance 9 / 15, `is_lineart` off |
| GetImageSize, ImageScale | | back to the crop's size |
| SaveImage | `unfilter output` | |

To use it through `unfilter`, three things would have to be built: the second upload (`unfilter
reference`, `FillOptions.reference`), crops grown to the reference's scale, and crops sent without
colour. None of them is worth building for this result.

## Sources

[MangaNinja paper (arXiv 2501.08332)](https://arxiv.org/abs/2501.08332),
[official repo](https://github.com/ali-vilab/MangaNinjia),
[ComfyUI node](https://github.com/smthemex/ComfyUI_MangaNinjia),
[weights](https://huggingface.co/Johanan0528/MangaNinjia).
