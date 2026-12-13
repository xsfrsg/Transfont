"""Train the BSG LoRA from grouped noedit/edit data.

Run: python -m transfont.bsg.train --help
For multiple GPUs: accelerate launch --module transfont.bsg.train [options]
"""

from ..shared.training_defaults import train_lora
from .prompts import FLAME_EDIT_PROMPT


def main(argv=None):
    train_lora(argv, description="Train the BSG glyph mask editing LoRA.", defaults={
        "joint_rgb_alpha_canvas": False,
        "ref_quad_view": False,
        "rgb_gaussian_padding": False,
        "alpha_edge_blur": False,
        "condition_mask_close": 1,
        "condition_mask_dilate": 1,
        "condition_mask_feather": 0,
        "compose_within_sample_group": True,
        "use_sample_captions": True,
        "empty_noedit_sample_prompt": True,
        "train_batch_size": 4,
        "gradient_accumulation_steps": 1,
        "max_train_steps": 1000,
        "validation_epochs": 200,
        "instance_prompt": FLAME_EDIT_PROMPT,
        "output_dir": "outputs/bsg_train",
    })


if __name__ == "__main__":
    main()
