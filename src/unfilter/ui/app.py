"""The local page: drop a picture in, get it restored. `unfilter ui` opens it (Phase 5, first part).

Thin: what it does is pipeline.run, search.search_image on the local frame index and
exact_frame.find, as `unfilter restore`, `search` and `find-frame` do, and the PNG is saved by
pipeline.save_result, so it says it was restored and which regions a workflow painted.

Offline, like the rest of unfilter: Gradio's usage numbers are switched off, the page uses this PC's
fonts, there is no share link, and it listens on this PC only unless `--lan` lets in a phone on the
same Wi-Fi. Search here is the local index only; trace.moe and SauceNAO stay in `unfilter search
--online`.

The page:
- the picture (drop it in or paste it) and the button;
- folded away, all optional: find the source frame in the owner's own episodes, or give a
  reference picture; click a point known to be untouched; brush over text or a sticker for a ComfyUI
  workflow to repaint;
- the result: before / after, the PNG to download, what each stage did (the notes worth a look are
  flagged), a map of what was undone (green), guessed or painted (orange) and left lost (red), and
  every stage's picture.
"""

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from unfilter import pipeline
from unfilter.generative import comfy_client
from unfilter.generative.fill import FillOptions
from unfilter.io import load_image, to_uint8
from unfilter.report import FilterReport
from unfilter.search import embed, exact_frame, search_image
from unfilter.search.frames import grab_frame
from unfilter.search.local_index import DEFAULT_INDEX_DIR, LocalHit, LocalIndex
from unfilter.search.tracemoe import format_time

OFFLINE = {"GRADIO_ANALYTICS_ENABLED": "False"}  # read by Gradio when the page is built and run
THEME = gr.themes.Default(
    font=["system-ui", "Segoe UI", "Leelawadee UI", "sans-serif"],  # on this PC: no font server
    font_mono=["ui-monospace", "Consolas", "monospace"],
)
RUNS = Path("runs")
WORKFLOWS = Path(comfy_client.__file__).parent / "workflows"
LABELS = {  # the shipped workflows, in the order to offer them (workflows/README.md)
    "lama_api": "LaMa: text, subtitle bars (fills from around)",
    "qwen_edit_api": "Qwen edit 2511: thick holes, stickers (about 24 s a piece)",
    "klein_api": "FLUX.2 klein: thick holes, faster",
    "qwen_colorize_api": "Qwen colorize: gray blocks",
    "qwen_edit_fast_api": "Qwen edit FAST (Nunchaku): the owner's graph",
    "sd15_inpaint_api": "SD1.5 inpaint: plumbing test only",
}
NO_WORKFLOW = "none"
LOOK = "⚠"  # a note worth a look: a guess, something left undone, a detection unsure of itself
RECOVERED, PAINTED, LEFT = (0.25, 0.8, 0.35), (1.0, 0.55, 0.1), (0.9, 0.15, 0.15)
CHANGED = 2 / 255  # a pixel moved more than this counts as changed
WINDOW = 10.0  # s each side of a search hit in which exact_frame looks for the very frame
MAX_SCENES = 5
TIERS = {"found": "FOUND", "probable": "probable", "low": "low"}
_embedder: embed.Embedder | None = None  # DINOv2 for the local index: loaded once, on first use


@dataclass(frozen=True)
class Result:
    picture: np.ndarray  # as it came in
    output: np.ndarray
    png: Path  # the restored PNG, with its metadata
    run_dir: Path
    rows: list[list[str]]  # (LOOK or "", what, what it said) per note
    overlay: np.ndarray  # the map: green undone, orange guessed or painted, red left lost
    stages: list[tuple[Path, str]]  # every stage's picture and its name
    summary: str  # Markdown


def workflows() -> dict[str, Path]:
    """{label: path} of the shipped workflows, the first choices first."""
    found = {path.stem: path for path in sorted(WORKFLOWS.glob("*_api.json"))}
    ordered = [stem for stem in LABELS if stem in found] + [s for s in found if s not in LABELS]
    return {LABELS.get(stem, stem): found[stem] for stem in ordered}


def marked_mask(editor: dict | None, shape: tuple[int, ...]) -> np.ndarray | None:
    """The brush strokes of a gr.ImageEditor value as a bool (H, W) mask the size of the picture,
    or None if nothing was painted. A canvas of another size is scaled to the picture."""
    if not editor:
        return None
    strokes = None
    for layer in editor.get("layers") or []:
        if layer is None:
            continue
        layer = np.asarray(layer)
        painted = layer[..., 3] > 0 if layer.ndim == 3 and layer.shape[2] == 4 else layer > 0
        painted = painted if painted.ndim == 2 else painted.any(axis=2)
        strokes = painted if strokes is None else strokes | painted
    if strokes is None or not strokes.any():
        return None
    if strokes.shape != tuple(shape[:2]):
        size = (shape[1], shape[0])
        strokes = cv2.resize(strokes.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    return strokes


def with_point(picture: np.ndarray, point: tuple[int, int]) -> np.ndarray:
    """The picture with a dot and a ring where the owner clicked."""
    shown = np.ascontiguousarray(picture, dtype=np.float32).copy()
    radius = max(4, round(max(shown.shape[:2]) / 120))
    cv2.circle(shown, point, radius, (1.0, 0.2, 0.8), -1)
    cv2.circle(shown, point, radius * 3, (1.0, 0.2, 0.8), max(2, radius // 2))
    return shown


def overlay(before: np.ndarray, after: np.ndarray, lost: np.ndarray) -> np.ndarray:
    """after, dimmed, tinted where something happened: RECOVERED where an inverse changed it,
    PAINTED where it was lost and painted anyway (a guess or a workflow), LEFT where it is lost and
    nothing changed it."""
    changed = np.abs(after - before).max(axis=2) > CHANGED
    shown = after * 0.55
    for where, colour in (
        (changed & ~lost, RECOVERED),
        (changed & lost, PAINTED),
        (~changed & lost, LEFT),
    ):
        shown[where] = after[where] * 0.45 + np.array(colour, dtype=np.float32) * 0.55
    return np.clip(shown, 0, 1).astype(np.float32)


def _summary(report: FilterReport, run_dir: Path) -> str:
    stages = " → ".join(report.stages) or "none: no filter found with confidence"
    lines = [f"**Stages run:** {stages}"]
    if report.find("found_original") is not None:
        lines.append(
            "**Source frame found:** the result is that very frame, nothing guessed. "
            "Please credit the source."
        )
    lost = float(report.lost_info_mask.mean())
    if lost:
        lines.append(
            f"**Lost information:** {lost:.1%} of the picture, guessed or left as it was. See the "
            "map (orange: guessed or painted by AI, red: not done)."
        )
    painted = report.find("ai_generated")
    if painted is not None:
        count = len(painted.params["regions"])
        lines.append(
            f"**Painted by AI:** {count} regions ({painted.params['workflow']}, seed "
            f"{painted.params['seed']}). Not the original, and the PNG says so."
        )
    lines.append(f"Every stage is saved in `{run_dir}`")
    return "\n\n".join(lines)


def restore(
    path: str | Path,
    *,
    reference: np.ndarray | None = None,
    untouched: tuple[int, int] | None = None,
    marked: np.ndarray | None = None,
    workflow: str | Path | None = None,
    seed: int = 0,
    prompt: str | None = None,
    runs_dir: Path = RUNS,
    client: comfy_client.ComfyClient | None = None,
) -> Result:
    """`unfilter restore` for the page: the same pipeline, the same PNG, every stage in run_dir."""
    path = Path(path)
    picture = load_image(path)
    if marked is not None and not marked.any():
        marked = None
    if marked is not None and workflow is None:
        raise ValueError("a ComfyUI workflow paints the brush strokes: choose one first")
    fill = None
    if workflow is not None:
        graph = comfy_client.load_workflow(workflow)
        fill = FillOptions(graph, Path(workflow).stem, prompt or None, int(seed))
        if client is not None:
            fill = FillOptions(graph, Path(workflow).stem, prompt or None, int(seed), client)
    run_dir = runs_dir / f"{datetime.now():%Y%m%d-%H%M%S}_ui_{path.stem}"
    out, report = pipeline.run(
        picture,
        save_dir=run_dir,
        reference=reference,
        untouched=untouched,
        fill=fill,
        marked=marked,
    )
    png = run_dir / f"{path.stem}_restored.png"
    pipeline.save_result(out, report, png)
    rows = []
    for note in report.notes:
        what, _, said = note.partition(":")
        rows.append([LOOK if pipeline.worth_a_look(note) else "", what, said.strip() or what])
    stages = [(p, p.stem) for p in sorted(run_dir.glob("[0-9][0-9]_*.png"))]
    return Result(
        picture,
        out,
        png,
        run_dir,
        rows,
        overlay(picture, out, report.lost_info_mask),
        stages,
        _summary(report, run_dir),
    )


def search_scenes(
    path: str | Path, *, index_dir: Path = DEFAULT_INDEX_DIR, runs_dir: Path = RUNS
) -> tuple[list[LocalHit], str]:
    """The best scenes of the local frame index for this picture, and what to say about them.
    Offline: the index and the DINOv2 weights on this PC only."""
    global _embedder
    path = Path(path)
    if LocalIndex(index_dir).exists() and _embedder is None:
        try:
            _embedder = embed.Embedder()
        except embed.ModelMissing as exc:
            return [], str(exc)
    run_dir = runs_dir / f"{datetime.now():%Y%m%d-%H%M%S}_search_{path.stem}"
    report = search_image(
        path,
        use_local=True,
        online=False,
        index_dir=index_dir,
        embedder=_embedder if LocalIndex(index_dir).exists() else None,
        run_dir=run_dir,
    )
    hits = [scene.hit for scene in report.local_scenes][:MAX_SCENES]
    if not hits:
        return [], report.local_note or "This scene is not in the episodes on this PC."
    best = hits[0]
    said = (
        f"Scenes found: {len(hits)}. Best: {TIERS[best.tier]} ({best.similarity:.0%}). "
        "Pick one, then press 'Use this frame' to look for the very frame around it."
    )
    return hits, said


def scene_label(hit: LocalHit) -> str:
    where = f"{Path(hit.video).name} · {format_time(hit.time)}"
    return f"{TIERS[hit.tier]} · {where} · {hit.similarity:.0%}"


def reference_from(hit: LocalHit, picture: np.ndarray) -> tuple[np.ndarray, str]:
    """The frame to use as the reference for a search hit, and the credit to show: the very frame
    if exact_frame finds it within WINDOW s, else the hit's own frame (the same scene)."""
    name = Path(hit.video).name
    credit = "Credit the show's studio and creators whenever you share anything made from it."
    found = exact_frame.find(picture, hit.video, hit.time, WINDOW)
    if found is not None:
        when = exact_frame.clock(found.time)
        kind = "FOUND the very frame" if found.same else "The same scene, not the same picture"
        return found.frame, f"{kind}: {name} at {when}. {credit}"
    frame = grab_frame(hit.video, hit.time)
    said = (
        f"No exact frame within ±{WINDOW:.0f} s, so the search hit's own frame is used: "
        f"{name} at {exact_frame.clock(hit.time)}. {credit}"
    )
    return frame, said


def _picture(path: str | None) -> np.ndarray | None:
    return None if path is None else load_image(path)


def build() -> gr.Blocks:
    """The page, not started."""
    offered = workflows()
    with gr.Blocks(title="unfilter", analytics_enabled=False) as page:
        gr.Markdown(
            "# unfilter\nRestore an edited anime picture: drop it in and press **Restore**. "
            "The helpers below are optional."
        )
        point = gr.State(None)
        scenes = gr.State([])
        with gr.Row():
            with gr.Column():
                picture = gr.Image(
                    label="Picture to restore",
                    type="filepath",
                    sources=["upload", "clipboard"],
                    height=420,
                )
                with gr.Accordion("Find the source frame on this PC (offline)", open=False):
                    search = gr.Button("Search")
                    pick = gr.Radio(label="Scenes found", choices=[], type="index")
                    use = gr.Button("Use this frame as the reference")
                    search_said = gr.Markdown()
                with gr.Accordion("Reference picture (the same scene)", open=False):
                    reference = gr.Image(
                        label="Reference picture", type="numpy", sources=["upload", "clipboard"]
                    )
                with gr.Accordion("A point nobody edited", open=False):
                    point_view = gr.Image(
                        label="Click a point you know is untouched", type="numpy", interactive=False
                    )
                    point_said = gr.Markdown("Nothing picked yet")
                    clear = gr.Button("Clear the point")
                with gr.Accordion("Let AI repaint what you brush over (needs ComfyUI)", open=False):
                    strokes = gr.ImageEditor(
                        label="Brush over the text or the sticker",
                        type="numpy",
                        sources=(),
                        transforms=(),
                        layers=False,
                        brush=gr.Brush(colors=["#ff00ff"], default_size=24, color_mode="fixed"),
                    )
                    workflow = gr.Dropdown(
                        label="workflow", choices=[NO_WORKFLOW, *offered], value=NO_WORKFLOW
                    )
                    seed = gr.Number(label="seed", value=0, precision=0)
                    prompt = gr.Textbox(label="prompt (optional)")
                    comfy_said = gr.Markdown()
                    check = gr.Button("Check ComfyUI")
                run = gr.Button("Restore", variant="primary")
            with gr.Column():
                slider = gr.ImageSlider(label="Before / after", type="numpy")
                download = gr.File(label="Download the PNG")
                said = gr.Markdown()
                table = gr.Dataframe(
                    headers=["Check", "Stage", "Details"],
                    column_widths=["9%", "18%", "73%"],
                    wrap=True,
                    interactive=False,
                )
                mapped = gr.Image(
                    label="Green: undone by math · orange: guessed or AI · red: lost, not done",
                    type="numpy",
                    interactive=False,
                )
                gallery = gr.Gallery(label="Every stage", columns=4, height="auto")

        def on_picture(path):
            img = _picture(path)
            if img is None:
                return None, None, None, "Nothing picked yet", [], gr.update(choices=[], value=None)
            shown = to_uint8(img)
            canvas = {"background": shown, "layers": [], "composite": shown}
            return shown, canvas, None, "Nothing picked yet", [], gr.update(choices=[], value=None)

        picture.change(on_picture, picture, [point_view, strokes, point, point_said, scenes, pick])

        def on_point(path, event: gr.SelectData):
            img = _picture(path)
            if img is None:
                return None, None, "Put a picture in first."
            x, y = (int(v) for v in event.index)
            return to_uint8(with_point(img, (x, y))), (x, y), f"Picked: x {x}, y {y}"

        point_view.select(on_point, picture, [point_view, point, point_said])

        def on_clear(path):
            img = _picture(path)
            return (None if img is None else to_uint8(img)), None, "Nothing picked yet"

        clear.click(on_clear, picture, [point_view, point, point_said])

        def on_search(path):
            if path is None:
                raise gr.Error("Put a picture in first.")
            hits, text = search_scenes(path)
            labels = [scene_label(hit) for hit in hits]
            # a Radio of type "index" still takes its value as the label
            return gr.update(choices=labels, value=labels[0] if labels else None), hits, text

        search.click(on_search, picture, [pick, scenes, search_said])

        def on_use(path, index, hits):
            if path is None or index is None or not hits:
                raise gr.Error("Search and pick a scene first.")
            frame, text = reference_from(hits[index], load_image(path))
            return to_uint8(frame), text

        use.click(on_use, [picture, pick, scenes], [reference, search_said])

        def on_check():
            if comfy_client.ComfyClient().is_running():
                return "ComfyUI is running."
            return "ComfyUI is not running: start it, then check again."

        check.click(on_check, None, comfy_said)

        def on_run(path, ref, clicked, canvas, chosen, number, text):
            if path is None:
                raise gr.Error("Put a picture in first.")
            img = load_image(path)
            graph = None if chosen in (None, NO_WORKFLOW) else offered[chosen]
            try:
                result = restore(
                    path,
                    reference=None if ref is None else np.asarray(ref, dtype=np.float32) / 255,
                    untouched=None if clicked is None else tuple(clicked),
                    marked=marked_mask(canvas, img.shape),
                    workflow=graph,
                    seed=int(number or 0),
                    prompt=text or None,
                )
            except (ValueError, comfy_client.ComfyError) as exc:
                raise gr.Error(str(exc)) from exc
            return (
                (to_uint8(result.picture), to_uint8(result.output)),
                str(result.png),
                result.summary,
                result.rows,
                to_uint8(result.overlay),
                [(str(p), name) for p, name in result.stages],
            )

        run.click(
            on_run,
            [picture, reference, point, strokes, workflow, seed, prompt],
            [slider, download, said, table, mapped, gallery],
        )
    return page


def launch(port: int = 7860, lan: bool = False) -> None:
    """Start the page at http://127.0.0.1:<port> (with lan, on every address of this PC)."""
    os.environ.update(OFFLINE)
    page = build()
    page.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0" if lan else "127.0.0.1",
        server_port=port,
        share=False,
        inbrowser=False,
        show_error=True,
        ssr_mode=False,
        theme=THEME,
        allowed_paths=[str(RUNS.resolve())],
    )
