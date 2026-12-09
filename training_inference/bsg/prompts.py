"""Default prompts for the Flame BSG checkpoint."""

FLAME_NOEDIT_PROMPT = (
    "Output a clean black-and-white glyph core mask. Preserve the exact clean core shape "
    "from reference image 2. Do not add flame tongues, glow, holes, wisps, deformation, or stylization."
)

FLAME_EDIT_PROMPT = (
    "Output a flame-stylized black-and-white glyph mask. Preserve readability while adding "
    "irregular flame tongues, torn edges, holes, and upward deformation."
)
