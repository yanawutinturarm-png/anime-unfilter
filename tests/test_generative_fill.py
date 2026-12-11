"""generative/fill: repaint only the lost area (plus a feathered rim) through ComfyUI, never an
artist's credit, and say that it is AI-generated."""

import socket
from io import BytesIO

import numpy as np
from fake_comfy import FakeComfy, inpaint_workflow
from PIL import Image
from scipy import ndimage

from unfilter.generative import comfy_client, fill
from unfilter.report import Detection, FilterReport
from unfilter.synth.samples import anime_test_image

FILL = (0.2, 0.4, 0.6)


def lost_report(img, rows=slice(40, 90), cols=slice(60, 140)):
    lost = np.zeros(img.shape[:2], dtype=bool)
    lost[rows, cols] = True
    return FilterReport.empty(img.shape).with_lost(lost), lost


def options(server, size=None, cut=False, **kwargs):
    """FillOptions for the fake server; size and cut: what the image title asks for (none = 512,
    holes not cut)."""
    workflow = inpaint_workflow()
    number = "" if size is None else f" {size}"
    workflow["2"]["_meta"]["title"] = f"unfilter image{number}{' cut' if cut else ''}"
    client = comfy_client.ComfyClient(server.url, poll=0.01)
    return fill.FillOptions(workflow, name="test inpaint", client=client, **kwargs)


def sent(server):
    """The crops the workflow got, in order, as RGBA arrays (alpha 0 = to repaint)."""
    return [np.asarray(Image.open(BytesIO(upload))) for upload in server.uploads.values()]


def test_only_the_lost_area_and_its_feathered_rim_change():
    img = anime_test_image(160, 200, 2)
    report, lost = lost_report(img)
    with FakeComfy(fill=FILL) as server:
        out, report = fill.apply(img, report, options(server, seed=5))
        (sent,) = server.prompts
    rim = ndimage.distance_transform_edt(~lost) < fill.FEATHER + 1
    assert np.array_equal(out[~rim], img[~rim])  # every other pixel exactly as it was
    assert np.abs(out[lost] - FILL).max() < 1 / 255
    assert report.stages == ("fill",)
    found = report.find("ai_generated")
    assert found.params["regions"] == [[60, 40, 140, 90]]
    assert found.params["workflow"] == "test inpaint" and found.params["seed"] == 5
    seed_node = next(n for n in sent.values() if n["_meta"]["title"] == "unfilter seed")
    assert seed_node["inputs"]["seed"] == 5
    assert any("AI-generated" in note for note in report.notes)


def test_the_workflow_sees_the_hole_with_context_around_it_at_its_size():
    """PAD px on each side, grown to the workflow's size and slid back inside the picture, then
    scaled so the longer side is that size, both sides a multiple of 16 (a latent model crops
    anything else, and its result came back smaller: 417 x 543 -> 416 x 536 on sample 3)."""
    img = anime_test_image(400, 600, 2)
    report, _ = lost_report(img, rows=slice(40, 90), cols=slice(60, 140))
    with FakeComfy(fill=FILL) as server:
        fill.apply(img, report, options(server, size=256))
        (crop,) = sent(server)
    assert crop.shape[:2] == (256, 256)  # 50 x 80 + PAD, grown to 256: sent as it is
    report, _ = lost_report(img, rows=slice(10, 300), cols=slice(100, 420))  # bigger than 256
    with FakeComfy(fill=FILL) as server:
        fill.apply(img, report, options(server, size=256))
        (crop,) = sent(server)
    assert crop.shape[:2] == (240, 256)  # 386 x 416 (box + PAD), shrunk to 256 wide
    small = anime_test_image(160, 200, 2)  # smaller than 512: all of it, enlarged
    report, _ = lost_report(small)
    with FakeComfy(fill=FILL) as server:
        fill.apply(small, report, options(server))
        (crop,) = sent(server)
    assert crop.shape[:2] == (416, 512)


def test_a_crop_scaled_for_the_model_is_pasted_back_where_it_was():
    img = anime_test_image(300, 400, 6)
    report, lost = lost_report(img, rows=slice(100, 180), cols=slice(150, 260))
    rim = ndimage.distance_transform_edt(~lost) < fill.FEATHER + 1
    for size, shape in ((128, (112, 128)), (1024, (768, 1024))):  # shrunk, enlarged
        with FakeComfy(fill=FILL) as server:
            out, after = fill.apply(img, report, options(server, size=size))
            (crop,) = sent(server)
        assert crop.shape[:2] == shape
        assert np.abs(out[lost] - FILL).max() < 1 / 255
        assert np.array_equal(out[~rim], img[~rim])
        assert after.find("ai_generated").params["size"] == size


def test_holes_far_apart_are_repainted_one_by_one():
    img = anime_test_image(400, 900, 3)
    lost = np.zeros(img.shape[:2], dtype=bool)
    lost[300:330, 780:820] = True
    lost[40:80, 50:110] = True  # the bigger one goes first
    report = FilterReport.empty(img.shape).with_lost(lost)
    with FakeComfy(fill=FILL) as server:
        out, report = fill.apply(img, report, options(server, size=256))
        crops = sent(server)
    assert [crop.shape[:2] for crop in crops] == [(256, 256)] * 2
    assert np.abs(out[lost] - FILL).max() < 1 / 255
    rim = ndimage.distance_transform_edt(~lost) < fill.FEATHER + 1
    assert np.array_equal(out[~rim], img[~rim])
    regions = report.find("ai_generated").params["regions"]
    assert regions == [[50, 40, 110, 80], [780, 300, 820, 330]]


def test_holes_close_together_share_a_crop():
    img = anime_test_image(400, 900, 4)
    lost = np.zeros(img.shape[:2], dtype=bool)
    lost[100:140, 100:130] = True
    lost[100:140, 160:190] = True  # 30 px away: inside the first one's crop
    report = FilterReport.empty(img.shape).with_lost(lost)
    with FakeComfy(fill=FILL) as server:
        out, report = fill.apply(img, report, options(server, size=256))
        assert len(server.prompts) == 1
    assert np.abs(out[lost] - FILL).max() < 1 / 255
    assert report.find("ai_generated").params["regions"] == [[100, 100, 190, 140]]


def test_a_hole_cut_by_a_crop_is_hidden_there_and_repainted_on_its_own_turn():
    """The model never sees bad pixels, but only a hole that lies wholly in a crop is pasted
    from it: a hole cut by the crop's edge would be filled from half its surroundings."""
    img = anime_test_image(400, 900, 5)
    lost = np.zeros(img.shape[:2], dtype=bool)
    lost[100:200, 100:200] = True  # crop: 100..200 + PAD = 52..248, grown to 22..278
    lost[150:160, 240:400] = True  # a strip from inside that crop to well outside it
    report = FilterReport.empty(img.shape).with_lost(lost)
    with FakeComfy(fill=FILL) as server:
        out, report = fill.apply(img, report, options(server, size=256))
        first, second = sent(server)
    assert (first[..., 3] == 0).sum() == 100 * 100 + 10 * (278 - 240)  # the strip's part too
    assert (second[..., 3] == 0).sum() == 10 * 160  # all of the strip: none of it was pasted
    assert np.abs(out[lost] - FILL).max() < 1 / 255
    regions = report.find("ai_generated").params["regions"]
    assert regions == [[100, 100, 200, 200], [240, 150, 400, 160]]


def spoilt(img, lost):
    """The picture with magenta over the hole: no model may be shown a pixel of it."""
    return np.where(lost[..., None], np.array((1.0, 0.0, 1.0), dtype=np.float32), img)


def test_a_long_thin_hole_is_cut_so_no_crop_is_shrunk():
    """A subtitle bar in one crop is shrunk 4.7x to LaMa's 256 px and comes back a smear (20.1 dB
    on clean frames). Cut along its length, every piece goes at 1:1 with real pixels above and
    below it (23.2 dB), the pieces before it as context."""
    img = anime_test_image(400, 1400, 3)
    report, lost = lost_report(img, rows=slice(300, 364), cols=slice(150, 1250))
    bad = spoilt(img, lost)
    with FakeComfy(fill=FILL) as server:
        out, report = fill.apply(bad, report, options(server, size=256, cut=True))
        crops = sent(server)
    assert [crop.shape[:2] for crop in crops] == [(256, 256)] * 7  # 1100 / 160 px, rounded up
    assert np.abs(out[lost] - FILL).max() < 1 / 255
    rim = ndimage.distance_transform_edt(~lost) < fill.FEATHER + 1
    assert np.array_equal(out[~rim], bad[~rim])
    for crop in crops:  # what is not painted yet stays hidden, even outside the piece
        assert not (crop[crop[..., 3] == 255, :3] == (255, 0, 255)).all(axis=1).any()
    regions = report.find("ai_generated").params["regions"]
    assert len(regions) == 7 and regions[0][:2] == [150, 300] and regions[-1][2:] == [1250, 364]


def test_the_seam_between_two_pieces_fades():
    """A model like LaMa returns what it is shown untouched, so a piece's rim over the piece before
    it would fade into identical pixels and leave a hard line (seen on sample 3). That rim is
    hidden too, and painted anew. It is AI-painted anyway; real pixels stay out of it."""
    img = anime_test_image(400, 1400, 3)
    report, lost = lost_report(img, rows=slice(300, 364), cols=slice(150, 1250))
    bad = spoilt(img, lost)
    black, white = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    with FakeComfy(fill=[black, white]) as server:
        out, report = fill.apply(bad, report, options(server, size=256, cut=True))
    first_to = report.find("ai_generated").params["regions"][0][2]
    row = out[330, first_to - 12 : first_to + 12, 0]
    assert row[0] == 0 and row[-1] == 1  # the two pieces, away from the seam
    assert np.abs(np.diff(row)).max() < 0.2  # a ramp over 6 px, not a step
    rim = ndimage.distance_transform_edt(~lost) < fill.FEATHER + 1
    assert np.array_equal(out[~rim], bad[~rim])  # and nothing real is touched beyond the rim


def test_holes_are_cut_only_when_the_workflow_asks():
    """LaMa fills from the surroundings, so its pieces join up. A model that draws draws each piece
    on its own: SD1.5 made a caption bar with gibberish of a subtitle bar (6.3 dB; 10.5 dB in one
    crop) and two mismatched halves of a face."""
    img = anime_test_image(400, 1400, 3)
    report, lost = lost_report(img, rows=slice(300, 364), cols=slice(150, 1250))
    with FakeComfy(fill=FILL) as server:
        out, _ = fill.apply(spoilt(img, lost), report, options(server, size=256))
        (crop,) = sent(server)
    assert crop.shape[:2] == (48, 256)  # 256 x 1196, shrunk
    assert np.abs(out[lost] - FILL).max() < 1 / 255


def test_a_solid_block_is_not_cut():
    """A piece inside a cut block has nothing real around it: a grid made a gray smear (-1.4 dB
    on clean frames). Whole, the block stays one shrunk crop."""
    img = anime_test_image(800, 1000, 4)
    report, lost = lost_report(img, rows=slice(200, 540), cols=slice(300, 760))  # 340 x 460
    with FakeComfy(fill=FILL) as server:
        out, _ = fill.apply(spoilt(img, lost), report, options(server, size=256, cut=True))
        (crop,) = sent(server)
    assert crop.shape[:2] == (208, 256)  # 436 x 556, shrunk
    assert np.abs(out[lost] - FILL).max() < 1 / 255


def test_a_long_thick_hole_is_cut_into_pieces_about_as_long_as_it_is_thick():
    img = anime_test_image(700, 1400, 5)
    report, lost = lost_report(img, rows=slice(240, 460), cols=slice(200, 1200))  # 220 x 1000
    with FakeComfy(fill=FILL) as server:
        out, _ = fill.apply(spoilt(img, lost), report, options(server, size=256, cut=True))
        crops = sent(server)
    assert [crop.shape[:2] for crop in crops] == [(256, 240)] * 5  # 316 x 296: shrunk 0.81x
    assert np.abs(out[lost] - FILL).max() < 1 / 255


def test_a_thin_winding_hole_is_cut_into_a_grid():
    """Letters joined into one hole: real pixels lie close to every part of it, so it can be cut
    in both directions."""
    img = anime_test_image(800, 800, 6)
    report, lost = lost_report(img, rows=slice(150, 650), cols=slice(150, 650))
    ring = lost.copy()
    ring[170:630, 170:630] = False  # 20 px thick
    report = FilterReport.empty(img.shape).with_lost(ring)
    with FakeComfy(fill=FILL) as server:
        out, _ = fill.apply(spoilt(img, ring), report, options(server, size=256, cut=True))
        crops = sent(server)
    assert len(crops) > 4 and {crop.shape[:2] for crop in crops} == {(256, 256)}
    assert np.abs(out[ring] - FILL).max() < 1 / 255


def test_comfyui_stopping_midway_keeps_what_is_painted_and_says_so():
    img = anime_test_image(400, 1400, 3)
    report, lost = lost_report(img, rows=slice(300, 364), cols=slice(150, 1250))
    bad = spoilt(img, lost)
    with FakeComfy(fill=FILL, fail="CUDA out of memory", fail_from=2) as server:
        out, report = fill.apply(bad, report, options(server, size=256, cut=True))
    regions = report.find("ai_generated").params["regions"]
    assert len(regions) == 2 and report.stages == ("fill",)
    painted_to = regions[-1][2]
    assert np.abs(out[300:364, 150:painted_to] - FILL).max() < 1 / 255
    rest = (slice(300, 364), slice(painted_to + fill.FEATHER + 1, 1250))
    assert np.array_equal(out[rest], bad[rest])
    assert any("stopped after 2 crops" in note and "CUDA" in note for note in report.notes)


def test_a_cut_hole_that_lost_only_colour_keeps_its_brightness():
    from skimage.color import rgb2lab

    img = anime_test_image(400, 1400, 7)
    report, lost = lost_report(img, rows=slice(150, 214), cols=slice(150, 1250))
    gray = np.repeat(img.mean(axis=2, keepdims=True), 3, axis=2)
    edited = np.where(lost[..., None], gray, img).astype(np.float32)
    report = report.with_detection(Detection("chroma_lost", {}, 1.0, mask=lost))
    with FakeComfy(fill=(0.55, 0.45, 0.4)) as server:
        out, report = fill.apply(edited, report, options(server, size=256, cut=True))
        assert len(server.prompts) == 7
    before, after = rgb2lab(edited)[..., 0], rgb2lab(out)[..., 0]
    shaded = lost & (before > 5)
    assert np.abs(after[shaded] - before[shaded]).max() < 1.0


def test_the_default_prompt_does_not_ask_for_a_face():
    """It goes to every picture. Asked for a "face shape, eye shape", klein drew an eye on a
    character's back; without those words it left the back alone and scored better on all 4 frames
    but the one with a face (block: 0.355 -> 0.336). If a face is hidden, say so with --prompt."""
    assert "face" not in fill.PROMPT and "eye" not in fill.PROMPT


def test_the_prompt_is_yours_then_the_workflows_own_then_the_default():
    """A colouring graph asks for something else than a restoration, so the text typed in its prompt
    node stays. --prompt replaces it, and an empty node gets the default."""
    img = anime_test_image(160, 200, 3)
    report, _ = lost_report(img)

    def used(text, **kwargs):
        with FakeComfy(fill=FILL) as server:
            chosen = options(server, **kwargs)
            chosen.workflow["3"]["inputs"]["text"] = text
            _, after = fill.apply(img, report, chosen)
            (graph,) = server.prompts
        assert after.find("ai_generated").params["prompt"] == graph["3"]["inputs"]["text"]
        return graph["3"]["inputs"]["text"]

    assert used("") == fill.PROMPT
    assert used("Colorize the gray area") == "Colorize the gray area"
    assert used("Colorize the gray area", prompt="mine") == "mine"
    assert used("", prompt="mine") == "mine"


def test_a_small_lost_area_is_left_alone():
    img = anime_test_image(160, 200, 3)
    report, _ = lost_report(img, rows=slice(10, 14), cols=slice(10, 30))  # 0.25%
    with FakeComfy(fill=FILL) as server:
        out, report = fill.apply(img, report, options(server))
        assert not server.prompts
    assert np.array_equal(out, img) and report.stages == ()
    assert any("0.5%" in note for note in report.notes)


def test_a_small_area_you_marked_is_still_repainted():
    img = anime_test_image(160, 200, 3)
    report, lost = lost_report(img, rows=slice(10, 14), cols=slice(10, 30))  # 0.25%
    report = report.with_detection(Detection("marked", {}, 1.0, mask=lost))
    with FakeComfy(fill=FILL) as server:
        out, report = fill.apply(img, report, options(server))
    assert np.abs(out[lost] - FILL).max() < 1 / 255 and report.stages == ("fill",)


def test_a_mask_with_nothing_on_it_paints_nothing():
    img = anime_test_image(160, 200, 3)
    nothing = np.zeros(img.shape[:2], dtype=bool)
    report = FilterReport.empty(img.shape).with_detection(Detection("marked", {}, 1.0, nothing))
    with FakeComfy(fill=FILL) as server:
        out, report = fill.apply(img, report, options(server))
        assert not server.prompts
    assert np.array_equal(out, img) and report.stages == () and report.find("ai_generated") is None
    assert any("nothing repainted" in note for note in report.notes)


def test_an_artists_credit_is_never_repainted():
    img = anime_test_image(160, 200, 4)
    report, lost = lost_report(img)
    signature = np.zeros_like(lost)
    signature[70:90, 120:160] = True  # overlaps the lost area's corner
    report = report.with_detection(Detection("signature", {}, 0.9, mask=signature))
    with FakeComfy(fill=FILL) as server:
        out, report = fill.apply(img, report, options(server))
    assert np.array_equal(out[signature], img[signature])
    assert any("signature" in note and "not repainted" in note for note in report.notes)


def test_without_comfyui_the_picture_stays_and_the_report_says_why():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    img = anime_test_image(160, 200, 5)
    report, _ = lost_report(img)
    client = comfy_client.ComfyClient(f"http://127.0.0.1:{port}", poll=0.01)
    out, report = fill.apply(img, report, fill.FillOptions(inpaint_workflow(), client=client))
    assert np.array_equal(out, img) and "fill" not in report.stages
    assert any("not running" in note for note in report.notes)


def test_no_workflow_no_fill():
    img = anime_test_image(160, 200, 6)
    report, _ = lost_report(img)
    out, after = fill.apply(img, report, None)
    assert out is img and after is report


def test_where_only_colour_was_lost_the_drawing_and_brightness_stay():
    """A gray block keeps its line art and brightness; only its colour is gone, so only colour
    is taken from the workflow (a plain inpainting model drew a new face over sample 2's)."""
    from skimage.color import rgb2lab

    img = anime_test_image(160, 200, 7)
    report, lost = lost_report(img)
    gray = np.repeat(img.mean(axis=2, keepdims=True), 3, axis=2)
    edited = np.where(lost[..., None], gray, img).astype(np.float32)
    report = report.with_detection(Detection("chroma_lost", {}, 1.0, mask=lost))
    tint = (0.55, 0.45, 0.4)  # a mild colour: no lightness leaves the sRGB gamut with it
    with FakeComfy(fill=tint) as server:
        out, report = fill.apply(edited, report, options(server))
    lightness = rgb2lab(out)[..., 0], rgb2lab(edited)[..., 0]
    inked = lost & (lightness[1] < 5)  # pure black line art: any colour on it leaves the gamut
    shaded = lost & ~inked
    assert np.abs(lightness[0][shaded] - lightness[1][shaded]).max() < 1.0  # the drawing stays
    assert lightness[0][inked].max() < 6.0  # and black lines stay black (L 6 = 0.06 gray)
    hue = rgb2lab(np.array([[tint]], dtype=np.float32))[0, 0, 1:]
    middle = lost & (lightness[1] > 25) & (lightness[1] < 75)
    assert np.abs(rgb2lab(out)[middle][:, 1:] - hue).mean() < 3  # the colour is the workflow's
    assert any("only colour" in note for note in report.notes)
