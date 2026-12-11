# anime-unfilter

Restores heavily edited anime pictures (colour blocks, halftone, scanlines, glitch bars, text).
It works in this order: find the original first, undo the filters with math second, and let AI
paint only where the information is gone.

![The page: the edited picture on the left, before / after on the right](docs/images/app.png)

*Left: the edited picture. Right: the result. Here the source frame was found in the owner's local
index, so the right half is that very frame, not an AI guess. Frame from Cyberpunk: Edgerunners
(Studio TRIGGER / CD PROJEKT RED), shown only to demonstrate the tool. All rights belong to them.*

## What it does
1. **Find the original.** Search your own episodes offline, or trace.moe / SauceNAO with `--online`.
   If the very frame is found, that frame is the result.
2. **Undo the filters.** Noise, shifted colour channels, glitch bars, halftone and scanlines, and
   blended colour blocks are detected and inverted. A gray block is coloured from its surroundings,
   and the report calls that a guess.
3. **Repaint what is lost** (optional), through your own ComfyUI server: LaMa, Qwen-Image-Edit or
   FLUX.2 klein. Only the lost or marked pixels are touched.

Every restored PNG says in its metadata that it was restored and which regions AI painted.

Without the source frame the result is an approximation: the measured numbers and the known limits
are in [docs/progress.md](docs/progress.md) and [docs/decisions.md](docs/decisions.md).

## Install
Made and tested on Windows 11 with an RTX 5070.

1. Install [uv](https://docs.astral.sh/uv/) and [ffmpeg](https://ffmpeg.org/) (ffmpeg is needed
   only to index and read video files).
2. Get the code and its packages, with PyTorch for CUDA 12.8:
   ```
   git clone https://github.com/yanawutinturarm-png/anime-unfilter.git
   cd anime-unfilter
   uv sync --extra gpu
   uv run python scripts/check_env.py
   ```
   On an RTX 50 card `check_env` must list `sm_120` and exit 0. Do not run a plain `uv sync`
   afterwards: it removes torch (see `docs/decisions.md`).

## The app: picture in, restored picture out
```
uv run unfilter ui            # then open http://127.0.0.1:7860 (Ctrl+C stops it)
uv run unfilter ui --lan      # also lets in a phone on the same Wi-Fi (nothing goes online)
```
- Drop or paste a picture and press **Restore**. You get a before / after slider, the PNG, a table
  of what each stage did (⚠ = a guess, or not sure), a map (green = undone by math, orange = guessed
  or painted by AI, red = lost and not done) and the picture after every stage.
- Optional helpers, folded away:
  - **Find the source frame** in the episodes indexed on this PC. The first search takes about a
    minute, while the model loads. Pick a scene and press "Use this frame as the reference": it
    looks for the very frame within ±10 seconds.
  - **Reference picture** of your own, from the same scene.
  - **A point nobody edited:** click it on the picture (the same as `--untouched`). It helps undo
    colour blocks more exactly.
  - **Let AI repaint what you brush over:** brush over text or a sticker and choose a workflow (LaMa
    for text). ComfyUI must be running.
- Every run is saved in `runs/<time>_ui_<picture>/`, as `unfilter restore` does.
- Nothing leaves the PC: Gradio's telemetry is off, the fonts are local, there is no share link.

The same from the command line: `uv run unfilter restore picture.jpg` (`--help` lists the options).

## Finding the original
**Offline is the default and free.** Nothing is uploaded unless you pass `--online`.

Index the episodes you own once:
```
uv run unfilter fetch-model                 # DINOv2, about 90 MB, the only download
uv run unfilter index "D:\Anime\My Show"    # about 45 s an episode; run again for new files only
```
- **FOUND** = sure (right at least 99% of the time in testing), good enough for a credit line.
  **probable** = likely (about 93%): compare with `runs/.../06_local_match_1.png`. **low** = not it.
- Weak spot: very tight crops (a close face, under a third of the frame) are found only about 20% of
  the time.

```
uv run unfilter search picture.jpg                 # offline
uv run unfilter search picture.jpg --online        # also asks trace.moe / SauceNAO (uploads it)
uv run unfilter search picture.jpg --source-url "https://i.pinimg.com/..."   # manual search links
uv run unfilter quota                              # (online) what is left of trace.moe's quota
```
- trace.moe needs no key (100 free searches in 24 hours; one picture takes 2 to 4; repeats are cached).
- SauceNAO, good for fan art, needs a free key from saucenao.com in a `.env` file in this folder:
  `SAUCENAO_API_KEY=your key` (`.env` is in `.gitignore`).

## AI repainting
Build or load the workflows in your own ComfyUI. Which one to use, the model files and the node
titles are in [src/unfilter/generative/workflows/README.md](src/unfilter/generative/workflows/README.md).
No model weights are included here.

## Development
```
uv run pytest -q
uv run ruff check .
```
- `CLAUDE.md`: the rules Claude Code follows in this project
- `docs/PLAN.md`: architecture, roadmap, MVP criteria, risks
- `docs/taxonomy.md`: which filters can be undone, and how
- `docs/prompts.md`: the prompts for each phase
- `docs/progress.md`: the log, with the numbers of every step

Not built yet: online search in the app, an editable report, SAM masks, a credit file.

## Ethics
For personal use and learning. A restored picture still belongs to its artist or studio: credit them
and do not post it as your own. This tool does not remove watermarks, signatures or artist credits.
