"""Command-line entry point: `uv run unfilter --help`."""

import contextlib
import os
import sys
from collections.abc import MutableMapping
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from unfilter import __version__

app = typer.Typer(
    help="Restore filtered anime images: reverse search -> analytic inverse -> generative fill.",
    no_args_is_help=True,
    add_completion=False,
)
MAX_TABLE_ROWS = 10  # the JSON report keeps every match


def load_env_file(path: Path, environ: MutableMapping[str, str] = os.environ) -> None:
    """Read KEY=VALUE lines (e.g. SAUCENAO_API_KEY) from a .env file; never override."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("'\"")
        if key and key not in environ:
            environ[key] = value


def make_output_safe() -> None:
    """Print '?' instead of crashing on characters the console encoding lacks.

    Piped output on Thai Windows is cp874, and AniList titles can use any script ('é' crashed).
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            # An exotic stream that cannot be reconfigured is left alone.
            with contextlib.suppress(OSError, ValueError):
                reconfigure(errors="replace")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"unfilter {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_version_callback, is_eager=True, help="Show version and exit."
        ),
    ] = False,
) -> None:
    """anime-unfilter command-line tool."""
    make_output_safe()
    load_env_file(Path.cwd() / ".env")


TIER_LABELS = {"found": "[green]FOUND[/]", "probable": "[yellow]probable[/]", "low": "[dim]low[/]"}


def _print_search_report(report, console: Console) -> None:
    from unfilter.search.local_index import LOCAL_FOUND_MARGIN, LOCAL_FOUND_SIMILARITY
    from unfilter.search.tracemoe import format_time

    scene_of = {id(scene.hit): scene for scene in [*report.scenes, *report.local_scenes]}
    table = Table(title="Source matches (best first)")
    columns = ("#", "Service", "Match", "Similarity", "Lead", "Work", "Artist / scene", "Link")
    for column in (*columns, "Via"):
        table.add_column(column)
    for number, (similarity, service, hit) in enumerate(
        report.ranked_matches()[:MAX_TABLE_ROWS], start=1
    ):
        if service == "trace.moe":
            scene = scene_of[id(hit)]
            work = hit.title
            who = f"episode {hit.episode} at " if hit.episode else "at "
            who += format_time(hit.at)
            link = hit.anilist_url
            via = scene.variant + (f" (+{len(scene.also_found_by)})" if scene.also_found_by else "")
        elif service == "local":
            scene = scene_of[id(hit)]
            work, who = Path(hit.video).name, f"at {format_time(hit.time)}"
            link = str(Path(hit.video).parent)
            via = f"{scene.variant} / {hit.view}"
        else:
            work, who = hit.title or "-", hit.author or "-"
            link = hit.urls[0] if hit.urls else "-"
            via = hit.index
        tier = hit.tier if service == "local" else ("found" if hit.found else "low")
        lead = f"{hit.margin:+.3f}" if service == "local" else "-"
        table.add_row(
            str(number),
            service,
            TIER_LABELS[tier],
            f"{similarity:.1%}",
            lead,
            escape(work),
            escape(who),
            escape(link),
            escape(via),
        )
    if report.ranked_matches():
        console.print(table)
    else:
        console.print("No matches returned.")

    if report.found:
        console.print("[bold green]FOUND[/] - credit:")
        for line in report.credits:
            console.print(f"  {escape(line)}", soft_wrap=True)
        console.print(
            "Credit the artist / studio whenever you share anything made from this image."
        )
    else:
        console.print(
            "[bold yellow]NOT FOUND[/] - nothing passed the FOUND rules (local index: "
            f"similarity >= {LOCAL_FOUND_SIMILARITY:.0%} and a lead of "
            f">= {LOCAL_FOUND_MARGIN:.2f} over any other scene; trace.moe 90%; SauceNAO 80%). "
            "Try the manual links below; restoring comes next (`unfilter restore`, Phase 3)."
        )
    for scene, preview in zip(report.local_scenes, report.local_previews, strict=False):
        if scene.hit.tier == "probable":
            look = f" - compare {preview}" if preview else ""
            console.print(
                f"[yellow]PROBABLE[/] (about 93% right in tests; check by eye): "
                f"{escape(scene.hit.credit())}{escape(look)}",
                soft_wrap=True,
            )

    if report.local_best_by_variant:
        best = " | ".join(f"{n} {s:.1%}" for n, s in report.local_best_by_variant.items())
        console.print(f"Local index best similarity per variant: {best}")
    if report.local_note:
        console.print(f"[yellow]Local index:[/] {escape(report.local_note)}", soft_wrap=True)
    if report.best_by_variant:
        best = " | ".join(f"{name} {sim:.1%}" for name, sim in report.best_by_variant.items())
        console.print(f"trace.moe best similarity per variant: {best}")
    for name, error in report.tracemoe_errors.items():
        color = "yellow" if error.startswith("skipped") else "red"
        console.print(f"[{color}]trace.moe ({name}):[/] {escape(error)}", soft_wrap=True)
    if not report.online:
        console.print(
            "[dim]Offline (default): nothing was sent anywhere. Add --online to also ask "
            "trace.moe / SauceNAO (uploads the image).[/]"
        )
    elif report.sauce_error:
        console.print(f"[red]SauceNAO error:[/] {escape(report.sauce_error)}", soft_wrap=True)
    elif report.sauce is None:
        console.print("[dim]SauceNAO not searched (--no-saucenao).[/]")
    elif report.sauce.skipped:
        console.print(f"[yellow]SauceNAO skipped:[/] {escape(report.sauce.skipped)}")
    elif report.sauce.note:
        console.print(f"[yellow]SauceNAO note:[/] {escape(report.sauce.note)}")

    if report.tracemoe_quota:
        quota, used = report.tracemoe_quota
        console.print(f"trace.moe quota: {quota - used}/{quota} searches left (rolling 24 h)")
    if report.sauce is not None and report.sauce.long_remaining is not None:
        console.print(f"SauceNAO: {report.sauce.long_remaining} searches left today")

    console.print("Manual search:")
    for link in report.links:
        console.print(
            f"  {link.service:<12} {escape(link.url)}  [dim]({escape(link.how)})[/]",
            soft_wrap=True,
        )


@app.command()
def search(
    image: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, help="Image to search (jpg, png, webp, ...)."),
    ],
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Also write the full report to this file.")
    ] = None,
    source_url: Annotated[
        str | None,
        typer.Option(help="Public URL of the image (e.g. Pinterest) for one-click manual links."),
    ] = None,
    use_local: Annotated[
        bool, typer.Option("--local/--no-local", help="Search your local frame index (offline).")
    ] = True,
    index_dir: Annotated[
        Path, typer.Option(help="Local frame index built by `unfilter index`.")
    ] = Path("data/index"),
    online: Annotated[
        bool,
        typer.Option(
            "--online", help="Also upload to trace.moe / SauceNAO. Off by default: fully offline."
        ),
    ] = False,
    use_saucenao: Annotated[
        bool,
        typer.Option("--saucenao/--no-saucenao", help="With --online: also SauceNAO (needs key)."),
    ] = True,
    use_cache: Annotated[
        bool, typer.Option("--cache/--no-cache", help="Reuse answers for identical uploads.")
    ] = True,
    runs_dir: Annotated[
        Path, typer.Option(help="Stage images + search.json go in a new folder here.")
    ] = Path("runs"),
) -> None:
    """Find the source of an image and print its credit (offline unless --online)."""
    import json

    from unfilter.search import search_image
    from unfilter.search.links import manual_links

    try:
        manual_links(source_url)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--source-url") from exc

    console = Console()
    run_dir = runs_dir / f"{datetime.now():%Y%m%d-%H%M%S}_search_{image.stem}"
    report = search_image(
        image,
        source_url=source_url,
        use_local=use_local,
        index_dir=index_dir,
        online=online,
        use_saucenao=use_saucenao,
        use_cache=use_cache,
        run_dir=run_dir,
        on_progress=lambda message: console.print(f"[dim]{escape(message)}[/]"),
    )
    _print_search_report(report, console)
    if json_out is not None:
        json_out.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        console.print(f"Report: {escape(str(json_out))}")
    console.print(f"Stage images + search.json: {escape(str(run_dir))}")
    if report.online and not report.any_service_answered:
        console.print("[red]No online search service answered.[/]")
        raise typer.Exit(code=1)


@app.command()
def quota() -> None:
    """Ask trace.moe (online) how many searches are left today."""
    from unfilter.search import tracemoe
    from unfilter.search._http import SearchError

    console = Console()
    try:
        info = tracemoe.quota()
    except SearchError as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(code=1) from exc
    console.print(
        f"trace.moe: {info.remaining}/{info.quota} searches left "
        f"(rolling 24 h, {info.concurrency} at a time)"
    )


@app.command()
def index(
    folder: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Folder with your anime files."),
    ],
    index_dir: Annotated[
        Path, typer.Option(help="Where the index lives (vectors + times only, no pictures).")
    ] = Path("data/index"),
    fps: Annotated[float, typer.Option(help="Frames sampled per second of video.")] = 1.0,
) -> None:
    """(offline) Build or update the local frame index from your own anime files."""
    import time

    from unfilter.search import embed
    from unfilter.search.frames import FrameError, find_videos
    from unfilter.search.local_index import LocalIndex

    console = Console()
    videos = find_videos(folder)
    if not videos:
        console.print(f"[red]no video files (mkv, mp4, ...) under {escape(str(folder))}[/]")
        raise typer.Exit(code=1)
    local = LocalIndex(index_dir)
    todo = [video for video in videos if not local.is_current(video)]
    done = len(videos) - len(todo)
    console.print(f"{len(videos)} videos: {done} already indexed, {len(todo)} to do")
    if not todo:
        return
    try:
        embedder = embed.Embedder()
    except embed.ModelMissing as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(code=1) from exc

    started = time.perf_counter()
    for number, video in enumerate(todo, start=1):
        name = escape(video.name)
        try:
            stats = local.add_video(video, embedder, fps=fps)
        except FrameError as exc:
            console.print(f"[yellow]skipped {name}:[/] {escape(str(exc))}", soft_wrap=True)
            continue
        console.print(
            f"({number}/{len(todo)}) {name}: {stats.frames} frames -> {stats.kept} kept -> "
            f"{stats.vectors} vectors ({stats.seconds:.0f} s)",
            soft_wrap=True,
        )
    size_mb = sum(p.stat().st_size for p in Path(index_dir).rglob("*") if p.is_file()) / 1e6
    console.print(
        f"Index: {local.vector_count()} vectors from {len(local.videos)} videos, "
        f"{size_mb:.1f} MB in {escape(str(index_dir))} ({time.perf_counter() - started:.0f} s)"
    )


@app.command("fetch-model")
def fetch_model() -> None:
    """(online, once) Download the model weights: DINOv2-small (~90 MB, the local index) and
    SCUNet (~72 MB, denoising)."""
    from unfilter.inverse import learned_denoise
    from unfilter.search import embed

    console = Console()
    failed = False
    try:
        path = embed.local_weights()
        console.print(f"DINOv2-small already on this PC: {escape(str(path))}")
    except embed.ModelMissing:
        console.print(
            "Downloading DINOv2-small (~90 MB, Apache-2.0) from Hugging Face, one time..."
        )
        try:
            console.print(f"Saved: {escape(str(embed.fetch_model()))}")
        except Exception as exc:  # network / disk problems: show them, don't crash
            console.print(f"[red]Download failed:[/] {escape(str(exc))}")
            failed = True
    weights = learned_denoise.WEIGHTS
    if weights.exists():
        console.print(f"SCUNet already on this PC: {escape(str(weights))}")
    else:
        console.print(
            "Downloading SCUNet (~72 MB, Apache-2.0) from its authors' GitHub release, one time..."
        )
        try:
            learned_denoise.fetch(weights)
            console.print(f"Saved: {escape(str(weights))} (sha256 checked)")
        except Exception as exc:
            console.print(f"[red]Download failed:[/] {escape(str(exc))}")
            failed = True
    if failed:
        raise typer.Exit(code=1)
    console.print("Everything else now runs offline.")


def _load_mask(path: Path, shape: tuple[int, ...]):
    """--mask as bool (H, W): white = repaint. A transparent pixel counts as unmarked, so a
    mask painted on an empty layer works too."""
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        rgba = np.asarray(ImageOps.exif_transpose(im).convert("RGBA"))
    marked = (rgba[..., :3].mean(axis=2) > 127) & (rgba[..., 3] > 127)
    if marked.shape != shape[:2]:
        (height, width), (want_h, want_w) = marked.shape, shape[:2]
        raise typer.BadParameter(
            f"the mask is {width}x{height} px but the picture is {want_w}x{want_h}: draw it on "
            "a copy of the same picture",
            param_hint="--mask",
        )
    return marked


def _find_frame(img, video: Path, at: str, window: float, console: Console):
    """exact_frame.find with what it is doing and what it found printed; None if not found."""
    from unfilter.search import exact_frame
    from unfilter.search.frames import FrameError

    try:
        around = exact_frame.seconds_of(at)
    except ValueError as exc:
        message = f"not a time: {at!r} (try 23:56 or 1436.5)"
        raise typer.BadParameter(message, param_hint="--at") from exc
    span = f"{exact_frame.clock(around - window)} to {exact_frame.clock(around + window)}"
    console.print(f"[dim]Looking at every frame of {escape(video.name)} from {span}...[/]")
    try:
        found = exact_frame.find(img, video, around, window)
    except FrameError as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(code=1) from exc
    if found is None:
        console.print(
            f"[yellow]Not found:[/] the picture is in no frame from {span}. "
            "Try another --at or a wider --window."
        )
        return None
    when, agree = exact_frame.clock(found.time), f"its parts agree {found.agreement:.2f}"
    if found.same:
        console.print(
            f"[bold green]FOUND[/] the very frame: {escape(video.name)} at {when} ({agree})"
        )
    else:
        console.print(
            f"[yellow]Closest frame:[/] {escape(video.name)} at {when}, but NOT the very picture "
            f"({agree}): the same scene with something moved."
        )
    console.print(
        f"Source: {escape(video.name)} at {when}. Credit the show's studio / creators whenever "
        "you share anything made from it.",
        soft_wrap=True,
    )
    return found


@app.command("find-frame")
def find_frame(
    image: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, help="Edited picture (a screenshot edit)."),
    ],
    video: Annotated[
        Path,
        typer.Option(exists=True, dir_okay=False, help="The episode it came from, on this PC."),
    ],
    at: Annotated[str, typer.Option(help="About when, e.g. a search hit's 23:56 or 1436.5.")],
    window: Annotated[float, typer.Option(help="Seconds looked at on each side of --at.")] = 10.0,
    runs_dir: Annotated[
        Path, typer.Option(help="frame.png, original.png and frame.json go in a new folder here.")
    ] = Path("runs"),
) -> None:
    """(offline) Find the very frame of a video an edited picture was made from."""
    import json

    from unfilter.io import load_image, save_png

    console = Console()
    found = _find_frame(load_image(image), video, at, window, console)
    if found is None:
        raise typer.Exit(code=1)
    run_dir = runs_dir / f"{datetime.now():%Y%m%d-%H%M%S}_frame_{image.stem}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_png(found.frame, run_dir / "frame.png")
    save_png(found.original, run_dir / "original.png")
    facts = {"video": str(video), "time": round(found.time, 3), "same_picture": found.same}
    facts |= {"correlation": round(found.correlation, 4), "agreement": round(found.agreement, 3)}
    (run_dir / "frame.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    console.print(f"Whole frame: {escape(str(run_dir / 'frame.png'))}")
    console.print(f"Lined up with your picture: {escape(str(run_dir / 'original.png'))}")
    console.print(
        f"Next: unfilter restore {escape(str(image))} --reference "
        f"{escape(str(run_dir / 'frame.png'))}",
        soft_wrap=True,
    )


@app.command()
def restore(
    image: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, help="Filtered image (jpg, png, webp, ...)."),
    ],
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Restored PNG (default: <name>_restored.png)."),
    ] = None,
    report_path: Annotated[
        Path | None, typer.Option("--report", help="Also write the report JSON here.")
    ] = None,
    reference: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="A picture of the same scene (another frame, the official art). Blocks whose "
            "colour is gone take it from the same spots if it lines up with the picture; without "
            "that, from the colours around them, a guess. The very frame the picture was made "
            "from is the answer itself.",
        ),
    ] = None,
    video: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="The episode the picture came from (on this PC): its frame near --at is found "
            "and used as --reference.",
        ),
    ] = None,
    at: Annotated[
        str | None, typer.Option(help="With --video: about when, e.g. a search hit's 23:56.")
    ] = None,
    window: Annotated[
        float, typer.Option(help="With --video: seconds looked at on each side of --at.")
    ] = 10.0,
    untouched: Annotated[
        tuple[int, int] | None,
        typer.Option(
            help="X Y of a point in a part you know is untouched: colour blocks are undone "
            "relative to it (without it, or --reference, block colours are left as they are)."
        ),
    ] = None,
    am_descreen: Annotated[
        bool,
        typer.Option(
            "--am-descreen", help="Also descreen broad colour / AM screens (may be texture)."
        ),
    ] = False,
    fill_workflow: Annotated[
        Path | None,
        typer.Option(
            "--fill",
            exists=True,
            dir_okay=False,
            help="A ComfyUI workflow saved with Export (API), with nodes titled 'unfilter image' "
            "and 'unfilter output': repaints what no inverse could bring back (AI-generated; "
            "ComfyUI must be running).",
        ),
    ] = None,
    prompt: Annotated[
        str | None,
        typer.Option(
            help="With --fill: text for the node titled 'unfilter prompt'. Without it, the text "
            "typed in that node stays; an empty node gets the default restoration prompt."
        ),
    ] = None,
    seed: Annotated[
        int, typer.Option(help="With --fill: seed for the node titled 'unfilter seed'.")
    ] = 0,
    mask: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="With --fill: a picture the same size as IMAGE, white where --fill must repaint "
            "(text or a sticker over the picture), black or transparent elsewhere. Never mark a "
            "signature, watermark or artist's credit.",
        ),
    ] = None,
    runs_dir: Annotated[
        Path, typer.Option(help="Every stage's picture + report.json go in a new folder here.")
    ] = Path("runs"),
) -> None:
    """Detect and undo the filters (offline); the lost regions are marked, not repainted yet."""
    import json

    from unfilter import pipeline
    from unfilter.io import load_image

    if (video is None) != (at is None):
        raise typer.BadParameter("give --video and --at together", param_hint="--video / --at")
    if video is not None and reference is not None:
        raise typer.BadParameter("give --reference or --video, not both", param_hint="--video")
    if mask is not None and fill_workflow is None:
        raise typer.BadParameter("give --fill too: it repaints what you mark", param_hint="--mask")
    console = Console()
    img = load_image(image)
    marked = None if mask is None else _load_mask(mask, img.shape)
    ref = None if reference is None else load_image(reference)
    if video is not None:
        found = _find_frame(img, video, at, window, console)
        ref = None if found is None else found.frame
    repaint = None
    if fill_workflow is not None:
        from unfilter.generative import comfy_client
        from unfilter.generative.fill import FillOptions

        try:
            workflow = comfy_client.load_workflow(fill_workflow)
        except comfy_client.ComfyError as exc:
            raise typer.BadParameter(str(exc), param_hint="--fill") from exc
        repaint = FillOptions(workflow, fill_workflow.stem, prompt, seed)
    run_dir = runs_dir / f"{datetime.now():%Y%m%d-%H%M%S}_restore_{image.stem}"
    out, report = pipeline.run(
        img,
        save_dir=run_dir,
        broad_screens=am_descreen,
        reference=ref,
        untouched=untouched,
        fill=repaint,
        marked=marked,
    )
    target = output or image.with_name(f"{image.stem}_restored.png")
    pipeline.save_result(out, report, target)
    summary = pipeline.summary(report)
    if report_path is not None:
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    table = Table(title=f"unfilter restore: {escape(image.name)}")
    table.add_column("stage")
    table.add_column("what it did")
    topics = {"denoise": ("grain",), "align": ("rgb_split",), "glitch": ("glitch",)}
    topics |= {"notch": ("halftone", "scanlines", "screen", "notch"), "blocks": ("blocks",)}
    topics |= {"descreen": ("halftone", "screen", "descreen"), "color_transfer": ("color",)}
    topics |= {"fill": ("fill",)}
    for stage in report.stages:
        said = [n for n in report.notes if n.split(":")[0].startswith(topics.get(stage, (stage,)))]
        table.add_row(stage, escape("; ".join(said[:4]) or "done"))
    if not report.stages:
        table.add_row("-", "no filter found with enough confidence: picture left as it is")
    console.print(table)
    for note in report.notes:
        if pipeline.worth_a_look(note):
            console.print(f"[yellow]note:[/] {escape(note)}")
    console.print(
        f"Lost (can't be recovered, marked for later repainting): "
        f"{report.lost_info_mask.mean():.1%} of the picture"
    )
    console.print(f"Restored: {escape(str(target))}  (PNG says unfilter:restored=true)")
    console.print(f"Every stage + report.json: {escape(str(run_dir))}")
    console.print("[dim]Credit the artist: `unfilter search` finds the source.[/]")


@app.command()
def ui(
    port: Annotated[int, typer.Option(help="Port of the page.")] = 7860,
    lan: Annotated[
        bool,
        typer.Option(
            "--lan",
            help="Also open the page to phones and PCs on the same Wi-Fi or LAN (never the "
            "internet). Without it only this PC can open it.",
        ),
    ] = False,
) -> None:
    """(offline) Open the local page: drop a picture in, get it restored."""
    import socket

    from unfilter.ui import app as page

    console = Console()
    console.print(f"Open http://127.0.0.1:{port} in your browser. Ctrl+C stops it.")
    if lan:
        here = sorted(
            {a for a in socket.gethostbyname_ex(socket.gethostname())[2] if "." in a}
            - {"127.0.0.1"}
        )
        addresses = ", ".join(f"http://{a}:{port}" for a in here) or "this PC's address"
        console.print(
            f"From a phone on the same Wi-Fi: {addresses}. Windows may ask to let Python "
            "through the firewall; allow private networks only.",
            soft_wrap=True,
        )
    page.launch(port=port, lan=lan)
