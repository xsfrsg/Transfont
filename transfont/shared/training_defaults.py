"""Common defaults for the two Python training entry points."""

LORA_DEFAULTS = {
    "resolution": 1024,
    "learning_rate": 1e-4,
    "rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "mixed_precision": "bf16",
    "gradient_checkpointing": True,
    "allow_tf32": True,
    "lr_scheduler": "constant",
    "lr_warmup_steps": 0,
    "seed": 42,
    "checkpointing_steps": 200,
    "checkpoints_total_limit": 3,
}


def train_lora(argv, *, description, defaults):
    """Parse task defaults before importing the GPU training stack."""
    from .training_args import parse_args

    args = parse_args(argv, description=description, defaults={**LORA_DEFAULTS, **defaults})
    from .trainer import main

    main(args)
