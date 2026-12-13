"""Text conditions for the released BSG adapters."""

FLAME_NOEDIT_PROMPT = (
    "Output a clean black-and-white glyph core mask. Preserve the exact clean core shape "
    "from reference image 2. Do not add flame tongues, glow, holes, wisps, deformation, or stylization."
)

FLAME_EDIT_PROMPT = (
    "Output a flame-stylized black-and-white glyph mask. Preserve readability while adding "
    "irregular flame tongues, torn edges, holes, and upward deformation."
)

# Each pair contains the preservation instruction and the edit instruction.
BSG_PROMPTS = {
    "flame": (FLAME_NOEDIT_PROMPT, FLAME_EDIT_PROMPT),
    "water": (
        "Output a clean black-and-white glyph core mask. Preserve the exact clean core shape "
        "from reference image 2. Do not add water splashes, droplets, or deformation.",
        "Output a detailed water-splash black-and-white mask. Start from the clean core mask "
        "in reference image 2 and expand it into the water material silhouette with small "
        "droplets, spray, holes, torn edges, and fine alpha details.",
    ),
    "smoke": (
        "Output a clean black-and-white glyph core mask. Preserve the exact clean core shape "
        "from reference image 2. Do not add smoke, wisps, holes, or deformation.",
        "Output a detailed smoke-silhouette black-and-white mask. Start from the clean core mask "
        "in reference image 2 and expand it into the smoke material silhouette with soft wisps, "
        "feathered torn edges, holes, translucent gaps, and fine alpha details.",
    ),
}
