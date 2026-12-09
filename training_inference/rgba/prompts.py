"""Default RGBA generation prompt."""

DEFAULT_PROMPT = (
    "Input reference image 1 is a 2 by 2 material guide containing black-background premultiplied RGB, "
    "green-background premultiplied RGB, straight RGB, and alpha opacity. "
    "Input reference image 2 is the glyph mask that defines the readable core stroke skeleton of the Chinese character; "
    "it is a structural guide, not a hard clipping matte. "
    "The detailed texture, color, and opacity should come from reference image 1. "
    "Output a 2048 by 1024 side-by-side two panel transparent Chinese typography image: "
    "the left 1024 by 1024 panel is the RGB glyph on black background, "
    "using the visual material appearance from reference image 1 and the readable core shape from reference image 2; "
    "the right 1024 by 1024 panel is the matching grayscale alpha opacity map of the same glyph structure. "
    "Both output panels must stay spatially aligned, preserve a readable glyph structure, "
    "and allow soft material falloff, feathering, and natural wisps to extend slightly beyond the core mask when implied by the material reference."
)


