"""Options for the shared TransFont LoRA trainer."""

import argparse
from pathlib import Path

from ..config import advanced_options, model_path
from ..prompts import DEFAULT_PROMPT, FLAME_EDIT_PROMPT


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


RGBA_DEFAULTS = {
    "joint_rgb_alpha_canvas": True,
    "ref_quad_view": True,
    "rgb_gaussian_padding": True,
    "alpha_edge_blur": True,
    "condition_mask_close": 11,
    "condition_mask_dilate": 17,
    "condition_mask_feather": 1.2,
    "train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "max_train_steps": 4000,
    "validation_epochs": 100,
    "instance_prompt": DEFAULT_PROMPT,
    "output_dir": "outputs/rgba_train",
}


BSG_DEFAULTS = {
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
}


def parse_args(input_args=None, *, description=None, defaults=None):
    parser = argparse.ArgumentParser(description=description)
    advanced = advanced_options(parser, input_args)

    # Training
    parser.add_argument('--config', type=Path, help='Weight settings INI file. Defaults to weights.ini.')
    parser.add_argument(
        '--pretrained_model_name_or_path',
        type=str,
        help='Diffusers model directory or Hugging Face ID.',
    )
    parser.add_argument('--instance_data_dir', type=str, help='Directory of prepared training samples.')
    parser.add_argument('--rank', type=int, default=4, help='The dimension of the LoRA update matrices.')
    parser.add_argument(
        '--lora_alpha',
        type=int,
        default=4,
        help='LoRA alpha to be used for additional scaling.',
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs/transfont',
        help='Directory for checkpoints and LoRA weights.',
    )
    parser.add_argument('--seed', type=int, help='A seed for reproducible training.')
    parser.add_argument('--resolution', type=int, default=512, help='Training image size in pixels.')
    parser.add_argument(
        '--train_batch_size',
        type=int,
        default=4,
        help='Batch size (per device) for the training dataloader.',
    )
    parser.add_argument('--max_train_steps', type=int, help='Total optimizer steps.')
    parser.add_argument(
        '--checkpointing_steps',
        type=int,
        default=500,
        help='Save a checkpoint every N steps.',
    )
    parser.add_argument('--resume_from_checkpoint', type=str, help='Checkpoint folder or latest.')
    parser.add_argument(
        '--gradient_accumulation_steps',
        type=int,
        default=1,
        help='Accumulate gradients across N batches.',
    )
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='Initial learning rate.')
    parser.add_argument(
        '--mixed_precision',
        type=str,
        choices=['no', 'fp16', 'bf16'],
        help='Training precision.',
    )

    # Inputs and prompts
    advanced(
        '--revision',
        type=str,
        help='Revision of pretrained model identifier from huggingface.co/models.',
    )
    advanced(
        '--bnb_quantization_config_path',
        type=str,
        help='Quantization config in a JSON file that will be used to define the bitsandbytes quant config of the DiT.',
    )
    advanced('--do_fp8_training', action='store_true', help='if we are doing FP8 training.')
    advanced(
        '--variant',
        type=str,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    advanced(
        '--instance_prompt',
        type=str,
        help="Training prompt for this material.",
    )
    advanced(
        '--max_sequence_length',
        type=int,
        default=512,
        help='Maximum text sequence length.',
    )
    advanced(
        '--text_encoder_out_layers',
        type=int,
        nargs='+',
        default=[10, 20, 30],
        help='Text encoder hidden layers to compute the final text embeddings.',
    )
    advanced(
        '--caption_prefix',
        type=str,
        default='',
        help="Optional prefix to prepend to each caption prompt (e.g. '<yarnstyle>, ')",
    )
    advanced(
        '--caption_suffix',
        type=str,
        default='',
        help="Optional suffix to append to each caption prompt (e.g. ', high quality')",
    )
    advanced(
        '--use_sample_captions',
        action='store_true',
        help='Use per-sample captions returned by SemiTransFontDataset instead of the fixed instance prompt.',
    )
    advanced(
        '--empty_noedit_sample_prompt',
        action='store_true',
        help='When using grouped noedit/edit samples, force noedit samples to use an empty prompt.',
    )

    # Validation
    advanced(
        '--validation_prompt',
        type=str,
        help='Style prompt for validation. Defaults to the training prompt.',
    )
    advanced(
        '--validation_ref_name',
        type=str,
        default='bubble_rgba.png',
        help='Fallback reference filename under VAL_ROOT/generalization/ref. Systematic validation first uses instance_data_dir/ref/global_ref_rgba.png or global_ref.png when available.',
    )
    advanced(
        '--validation_max_cases',
        type=int,
        default=0,
        help='Limit systematic validation to the first N cases. 0 keeps the full validation suite.',
    )
    advanced(
        '--skip_final_inference',
        default=False,
        action='store_true',
        help='Whether to skip the final inference step with loaded lora weights upon training completion. This will run intermediate validation inference if `validation_prompt` is provided. Specify to reduce memory.',
    )
    advanced(
        '--final_validation_prompt',
        type=str,
        help='A prompt that is used during a final validation to verify that the model is learning. Ignored if `--validation_prompt` is provided.',
    )
    advanced(
        '--num_validation_images',
        type=int,
        default=4,
        help='Number of images that should be generated during validation with `validation_prompt`.',
    )
    advanced(
        '--validation_epochs',
        type=int,
        default=50,
        help='Validate every N optimizer steps. Set to 0 to disable periodic validation.',
    )
    advanced(
        '--run_initial_validation',
        action='store_true',
        help='Run systematic validation once at lora_step_0 before any optimizer update.',
    )

    # Runtime and checkpoints
    advanced('--lora_dropout', type=float, default=0.0, help='Dropout probability for LoRA layers')
    advanced('--num_train_epochs', type=int, default=1)
    advanced('--checkpoints_total_limit', type=int, help='Max number of checkpoints to store.')
    advanced(
        '--gradient_checkpointing',
        action='store_true',
        help='Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.',
    )
    advanced(
        '--guidance_scale',
        type=float,
        default=3.5,
        help='the FLUX.1 dev variant is a guidance distilled model',
    )
    advanced(
        '--dataloader_num_workers',
        type=int,
        default=0,
        help='Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.',
    )
    advanced(
        '--lora_layers',
        type=str,
        help='The transformer modules to apply LoRA training on. Please specify the layers in a comma separated. E.g. - "to_k,to_q,to_v,to_out.0" will result in lora training of attention layers only',
    )
    advanced(
        '--logging_dir',
        type=str,
        default='logs',
        help='[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***.',
    )
    advanced(
        '--allow_tf32',
        action='store_true',
        help='Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices',
    )
    advanced(
        '--report_to',
        type=str,
        default='tensorboard',
        help='The integration to report the results and logs to. Supported platforms are `"tensorboard"` (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.',
    )
    advanced(
        '--upcast_before_saving',
        action='store_true',
        default=False,
        help='Whether to upcast the trained transformer layers to float32 before saving (at the end of training). Defaults to precision dtype used for training to save memory',
    )
    advanced(
        '--offload',
        action='store_true',
        help='Whether to offload the VAE and the text encoder to CPU when they are not used.',
    )
    advanced('--enable_npu_flash_attention', action='store_true', help='Enabla Flash Attention for NPU')
    advanced(
        '--debug_first_batch_timing',
        action='store_true',
        help='Print timing checkpoints for dataloader warmup and the first training batch.',
    )

    # Image composition
    advanced(
        '--stroke_alpha_edge_loss_weight',
        type=float,
        default=0.03,
        help='Weight for the alpha-panel latent gradient loss near stroke boundaries.',
    )
    advanced(
        '--stroke_edge_band_kernel',
        type=int,
        default=17,
        help='Morphological band kernel size used by stroke detail losses.',
    )
    advanced('--rgb_padding_blur', type=int, default=21, help='Gaussian kernel size for RGB contour padding.')
    advanced(
        '--rgb_padding_dilate',
        type=int,
        default=11,
        help='Dilation kernel size for RGB contour padding.',
    )
    advanced(
        '--rgb_padding_inner',
        type=int,
        default=5,
        help='Inner feather width for seamless RGB contour padding.',
    )
    advanced(
        '--alpha_edge_blur_kernel',
        type=int,
        default=5,
        help='Gaussian kernel size for target alpha edge blur.',
    )
    advanced(
        '--alpha_edge_blur_sigma',
        type=float,
        default=1.2,
        help='Gaussian sigma for target alpha edge blur.',
    )
    advanced(
        '--alpha_edge_band',
        type=int,
        default=9,
        help='Morphological band size around alpha contour for alpha blur.',
    )
    advanced(
        '--compose_min_dist',
        type=int,
        default=48,
        help='Minimum raw-mask distance in pixels between composed stroke patches.',
    )
    advanced(
        '--compose_layout_gap',
        type=int,
        default=48,
        help='Cell gap in pixels for multi-stroke composition layouts before compaction.',
    )
    advanced(
        '--compose_final_margin',
        type=int,
        default=24,
        help='Final canvas margin in pixels for composed target samples.',
    )
    advanced(
        '--compose_compact_strength',
        type=float,
        default=0.45,
        help='How far composed patches are pulled toward the center; lower values keep larger spacing.',
    )
    advanced(
        '--condition_mask_threshold',
        type=int,
        default=8,
        help='Alpha threshold used before deriving the filled condition mask from RGBA alpha.',
    )
    advanced(
        '--condition_mask_close',
        type=int,
        default=7,
        help='Morphological close kernel for the derived filled condition mask.',
    )
    advanced(
        '--condition_mask_dilate',
        type=int,
        default=11,
        help='Dilation kernel for expanding the derived filled condition mask.',
    )
    advanced(
        '--condition_mask_erode',
        type=int,
        default=0,
        help='Erosion kernel for shrinking the derived condition mask after dilation. 0 disables it.',
    )
    advanced(
        '--condition_mask_min_area',
        type=int,
        default=0,
        help='Drop derived condition-mask connected components smaller than this area before contour fill. 0 disables it.',
    )
    advanced(
        '--condition_mask_keep_largest',
        type=int,
        default=0,
        help='Keep only the N largest connected components for the derived condition mask. 0 disables it.',
    )
    advanced(
        '--condition_mask_feather',
        type=float,
        default=1.2,
        help='Gaussian sigma for feathering the derived condition mask after fill/dilation. 0 disables it.',
    )
    advanced(
        '--rgb_padding_softness',
        type=float,
        default=0.05,
        help='Soft blending denominator for Gaussian RGB padding outside the alpha contour.',
    )
    advanced(
        '--rgb_padding_max_weight',
        type=float,
        default=0.18,
        help='Maximum blend weight for Gaussian RGB padding so padded colors do not become a hard halo target.',
    )
    advanced(
        '--compose_num_patches_min',
        type=int,
        default=2,
        help='Minimum number of stroke patches composed into one training canvas.',
    )
    advanced(
        '--compose_num_patches_max',
        type=int,
        default=5,
        help='Maximum number of stroke patches composed into one training canvas.',
    )
    advanced(
        '--compose_within_sample_group',
        action='store_true',
        help='When composing multiple patches, sample additional patches only from the same sample group as the anchor.',
    )

    # Optimization
    advanced(
        '--scale_lr',
        action='store_true',
        default=False,
        help='Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.',
    )
    advanced(
        '--lr_scheduler',
        type=str,
        default='constant',
        help='The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"]',
    )
    advanced(
        '--lr_warmup_steps',
        type=int,
        default=500,
        help='Number of steps for the warmup in the lr scheduler.',
    )
    advanced(
        '--lr_num_cycles',
        type=int,
        default=1,
        help='Number of hard resets of the lr in cosine_with_restarts scheduler.',
    )
    advanced('--lr_power', type=float, default=1.0, help='Power factor of the polynomial scheduler.')
    advanced(
        '--weighting_scheme',
        type=str,
        default='none',
        choices=['sigma_sqrt', 'logit_normal', 'mode', 'cosmap', 'none'],
        help='We default to the "none" weighting scheme for uniform sampling and uniform loss',
    )
    advanced(
        '--logit_mean',
        type=float,
        default=0.0,
        help="mean to use when using the `'logit_normal'` weighting scheme.",
    )
    advanced(
        '--logit_std',
        type=float,
        default=1.0,
        help="std to use when using the `'logit_normal'` weighting scheme.",
    )
    advanced(
        '--mode_scale',
        type=float,
        default=1.29,
        help="Scale of mode weighting scheme. Only effective when using the `'mode'` as the `weighting_scheme`.",
    )
    advanced(
        '--optimizer',
        type=str,
        default='AdamW',
        help='The optimizer type to use. Choose between ["AdamW", "prodigy"]',
    )
    advanced(
        '--use_8bit_adam',
        action='store_true',
        help='Whether or not to use 8-bit Adam from bitsandbytes. Ignored if optimizer is not set to AdamW',
    )
    advanced(
        '--adam_beta1',
        type=float,
        default=0.9,
        help='The beta1 parameter for the Adam and Prodigy optimizers.',
    )
    advanced(
        '--adam_beta2',
        type=float,
        default=0.999,
        help='The beta2 parameter for the Adam and Prodigy optimizers.',
    )
    advanced(
        '--prodigy_beta3',
        type=float,
        help='coefficients for computing the Prodigy stepsize using running averages. If set to None, uses the value of square root of beta2. Ignored if optimizer is adamW',
    )
    advanced('--prodigy_decouple', type=bool, default=True, help='Use AdamW style decoupled weight decay')
    advanced('--adam_weight_decay', type=float, default=0.0001, help='Weight decay to use for unet params')
    advanced(
        '--adam_epsilon',
        type=float,
        default=1e-08,
        help='Epsilon value for the Adam optimizer and Prodigy optimizers.',
    )
    advanced(
        '--prodigy_use_bias_correction',
        type=bool,
        default=True,
        help="Turn on Adam's bias correction. True by default. Ignored if optimizer is adamW",
    )
    advanced(
        '--prodigy_safeguard_warmup',
        type=bool,
        default=True,
        help='Remove lr from the denominator of D estimate to avoid issues during warm-up stage. True by default. Ignored if optimizer is adamW',
    )
    advanced('--max_grad_norm', default=1.0, type=float, help='Max gradient norm.')

    if defaults:
        parser.set_defaults(**defaults)

    args = parser.parse_args(input_args)

    if not args.instance_data_dir:
        parser.error("--instance_data_dir is required")
    if args.do_fp8_training and args.bnb_quantization_config_path:
        raise ValueError("Both `do_fp8_training` and `bnb_quantization_config_path` cannot be passed.")

    args.pretrained_model_name_or_path = model_path(parser, args.pretrained_model_name_or_path, args.config)

    return args
