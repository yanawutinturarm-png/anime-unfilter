"""One module per filter in docs/taxonomy.md: `apply(img, rng, **params)`, `sample_params(rng)`.

Every module also says whether it is LOSSY (destroys information inside the picture, not just
at the edge). FILTERS maps the taxonomy name to its module.
"""

from unfilter.synth.filters import (
    am_halftone,
    blend_overlay,
    bloom,
    chromatic_aberration,
    color_blend,
    curves,
    glitch_bars,
    gradient_map,
    grain,
    grayscale_region,
    grunge_texture,
    halftone,
    hue_shift,
    invert,
    jpeg,
    oversaturate,
    posterize,
    rgb_split,
    scanlines,
    sharpen,
    text_overlay,
    vignette,
)

FILTERS = {
    "rgb_split": rgb_split,
    "halftone": halftone,
    "am_halftone": am_halftone,
    "scanlines": scanlines,
    "grain": grain,
    "blend_overlay": blend_overlay,
    "grayscale_region": grayscale_region,
    "hue_shift": hue_shift,
    "invert": invert,
    "curves": curves,
    "oversaturate": oversaturate,
    "color_blend": color_blend,
    "gradient_map": gradient_map,
    "posterize": posterize,
    "chromatic_aberration": chromatic_aberration,
    "vignette": vignette,
    "sharpen": sharpen,
    "bloom": bloom,
    "jpeg": jpeg,
    "glitch_bars": glitch_bars,
    "text_overlay": text_overlay,
    "grunge_texture": grunge_texture,
}
