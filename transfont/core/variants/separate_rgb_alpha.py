"""Generate appearance and alpha with the existing two denoising branches."""

COMMON = {"joint_rgb_alpha_canvas": False}
TRAIN = {"train_alpha_branch": True}
INFER = {"return_alpha": True}
OUTPUT_PROMPT = (
    "Generate the material glyph appearance and its matching grayscale opacity with separate output branches. "
    "Follow the input glyph shape and keep appearance and opacity spatially aligned."
)
