"""Train the joint RGB–Alpha canvas LoRA.

Run: python -m training_inference.rgba.train --help
For multiple GPUs: accelerate launch --module training_inference.rgba.train [options]
"""

from ..shared.training_args import parse_args
from ..shared.training_defaults import LORA_DEFAULTS
from .prompts import DEFAULT_PROMPT


def main(argv=None):
    args = parse_args(argv, description="Train the joint RGB–Alpha canvas LoRA.", defaults={
        **LORA_DEFAULTS,
        "joint_rgb_alpha_canvas": True,
        "ref_quad_view": True,
        "rgb_gaussian_padding": True,
        "alpha_edge_blur": True,
        "rgb_edge_blur": False,
        "condition_mask_close": 11,
        "condition_mask_dilate": 17,
        "condition_mask_feather": 1.2,
        "train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_train_steps": 4000,
        "validation_epochs": 100,
        "instance_prompt": DEFAULT_PROMPT,
        "output_dir": "outputs/rgba_train",
    })
    from ..shared.trainer import main as train_lora

    train_lora(args)


if __name__ == "__main__":
    main()
