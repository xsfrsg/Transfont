import argparse
import warnings
import os

from variants import configure_parser, no_data_engine

def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--bnb_quantization_config_path",
        type=str,
        default=None,
        help="Quantization config in a JSON file that will be used to define the bitsandbytes quant config of the DiT.",
    )
    parser.add_argument(
        "--do_fp8_training",
        action="store_true",
        help="if we are doing FP8 training.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help=(
            "The name of the Dataset (from the HuggingFace hub) containing the training data of instance images (could be your own, possibly private,"
            " dataset). It can also be a path pointing to a local copy of a dataset in your filesystem,"
            " or to a folder containing files that 🤗 Datasets can understand."
        ),
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--instance_data_dir",
        type=str,
        default=None,
        help=("A folder containing the training data. "),
    )

    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )

    parser.add_argument(
        "--image_column",
        type=str,
        default="image",
        help="The column of the dataset containing the target image. By "
        "default, the standard Image Dataset maps out 'file_name' "
        "to 'image'.",
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default=None,
        help="The column of the dataset containing the instance prompt for each image",
    )

    parser.add_argument("--repeats", type=int, default=1, help="How many times to repeat the training data.")

    # dreambooth特有，无效，不占位
    parser.add_argument(
        "--class_data_dir",
        type=str,
        default=None,
        required=False,
        help="A folder containing the training data of class images.",
    )
    parser.add_argument(
        "--instance_prompt",
        type=str,
        default=None,
        required=True,
        help="The prompt with identifier specifying the instance, e.g. 'photo of a TOK dog', 'in the style of TOK'",
    )

    # dreambooth特有，无效，不占位
    parser.add_argument(
        "--class_prompt",
        type=str,
        default=None,
        help="The prompt to specify images in the same class as provided instance images.",
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=512,
        help="Maximum sequence length to use with with the T5 text encoder",
    )
    parser.add_argument(
        "--text_encoder_out_layers",
        type=int,
        nargs="+",
        default=[10, 20, 30],
        help="Text encoder hidden layers to compute the final text embeddings.",
    )
    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=None,
        help="1girl, solo, cyberpunk city, neon lights, looking at viewer.",
    )
    parser.add_argument(
        "--validation_ref_name",
        type=str,
        default="bubble_rgba.png",
        help=(
            "Fallback reference filename under VAL_ROOT/generalization/ref. Systematic validation first "
            "uses instance_data_dir/ref/global_ref_rgba.png or global_ref.png when available."
        ),
    )
    parser.add_argument(
        "--validation_cfg_scales",
        type=str,
        default="",
        help="Optional comma-separated guidance scales for CFG edit-control validation, e.g. '1,2,3.5,5,7.5'.",
    )
    parser.add_argument(
        "--validation_prompt_pair",
        action="store_true",
        default=False,
        help="During systematic validation, also run a no-edit/edit prompt pair at a fixed guidance scale.",
    )
    parser.add_argument(
        "--validation_prompt_cfg_mix",
        action="store_true",
        default=False,
        help=(
            "Use validation_noedit_prompt as the negative/unconditional prompt and validation_edit_prompt "
            "as the positive prompt for the main validation CFG sweep."
        ),
    )
    parser.add_argument(
        "--validation_noedit_prompt",
        type=str,
        default=None,
        help="No-edit validation prompt used when --validation_prompt_pair is enabled.",
    )
    parser.add_argument(
        "--validation_edit_prompt",
        type=str,
        default=None,
        help="Edit validation prompt used when --validation_prompt_pair is enabled.",
    )
    parser.add_argument(
        "--validation_prompt_pair_cfg_scale",
        type=float,
        default=3.5,
        help="Guidance scale used by the no-edit/edit prompt-pair validation.",
    )
    parser.add_argument(
        "--validation_max_cases",
        type=int,
        default=0,
        help="Limit systematic validation to the first N cases. 0 keeps the full validation suite.",
    )
    parser.add_argument(
        "--ref_quad_view",
        action="store_true",
        default=False,
        help=(
            "Pack the RGBA material reference into one 1024x1024 four-quadrant image: "
            "black composite, green composite, straight RGB, and alpha."
        ),
    )
    parser.add_argument(
        "--ref_guide_mode",
        type=str,
        default="full",
        choices=["full", "no_green"],
        help=(
            "Material guide ablation mode. 'full' uses black, green, straight RGB, and alpha; "
            "'no_green' blanks the green-composite quadrant while keeping the 2x2 token shape."
        ),
    )
    parser.add_argument(
        "--skip_final_inference",
        default=False,
        action="store_true",
        help="Whether to skip the final inference step with loaded lora weights upon training completion. This will run intermediate validation inference if `validation_prompt` is provided. Specify to reduce memory.",
    )
    parser.add_argument(
        "--final_validation_prompt",
        type=str,
        default=None,
        help="A prompt that is used during a final validation to verify that the model is learning. Ignored if `--validation_prompt` is provided.",
    )
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=4,
        help="Number of images that should be generated during validation with `validation_prompt`.",
    )
    
    # 每validation_epochs下保存一次lora文件，并做
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=50,
        help=(
            "Run dreambooth validation every X epochs. Dreambooth validation consists of running the prompt"
            " `args.validation_prompt` multiple times: `args.num_validation_images`."
        ),
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=4,
        help=("The dimension of the LoRA update matrices."),
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=4,
        help="LoRA alpha to be used for additional scaling.",
    )
    parser.add_argument("--lora_dropout", type=float, default=0.0, help="Dropout probability for LoRA layers")
    parser.add_argument(
        "--train_alpha_branch",
        action="store_true",
        help="Train an auxiliary alpha Flux branch that predicts VAE latents for an alpha-as-RGB proxy.",
    )
    parser.add_argument(
        "--joint_rgb_alpha_canvas",
        action="store_true",
        default=False,
        help=(
            "Train one 2:1 RGB canvas: left half is the material RGB glyph and right half is the "
            "grayscale alpha map. Validation splits the generated canvas back into RGBA."
        ),
    )
    parser.add_argument(
        "--joint_single_mask_ref",
        action="store_true",
        default=False,
        help=(
            "When --joint_rgb_alpha_canvas is enabled, keep the mask reference image as one square "
            "mask instead of duplicating it into a 2:1 [mask | mask] canvas. This is for ablation."
        ),
    )
    parser.add_argument(
        "--disable_mask_ref_image_condition",
        dest="use_mask_ref_image_condition",
        action="store_false",
        default=True,
        help=(
            "Do not append the glyph mask as a VAE-encoded reference image token. "
            "Use this for adapter-only mask conditioning ablations."
        ),
    )
    parser.add_argument(
        "--alpha_loss_weight",
        type=float,
        default=0.1,
        help="Loss weight for the auxiliary alpha branch when --train_alpha_branch is enabled.",
    )
    parser.add_argument(
        "--alpha_fusion_loss_weight",
        type=float,
        default=0.05,
        help="Loss weight for the learnable 3-channel alpha proxy to 1-channel alpha fusion head.",
    )
    parser.add_argument(
        "--alpha_composite_loss_weight",
        type=float,
        default=0.02,
        help="Loss weight for multi-background RGBA compositing supervision.",
    )
    parser.add_argument(
        "--stroke_alpha_edge_loss_weight",
        type=float,
        default=0.03,
        help="Loss weight for Sobel alpha edge supervision around stroke boundaries.",
    )
    parser.add_argument(
        "--stroke_rgb_hf_loss_weight",
        type=float,
        default=0.005,
        help="Loss weight for weak Laplacian RGB high-frequency supervision around stroke boundaries.",
    )
    parser.add_argument(
        "--stroke_edge_band_kernel",
        type=int,
        default=17,
        help="Morphological band kernel size used by stroke detail losses.",
    )
    parser.add_argument(
        "--use_font_mask_adapter",
        action="store_true",
        default=False,
        help="Inject packed [mask, contour] into target tokens through font_gate_fc. Disabled by default when using mask as a reference image.",
    )
    parser.add_argument(
        "--use_glyph_contour_ref_condition",
        action="store_true",
        default=False,
        help="Append an extra VAE-encoded reference image containing only the glyph contour mask.",
    )
    parser.add_argument(
        "--glyph_contour_ref_kernel",
        type=int,
        default=9,
        help="Morphological kernel size used to derive the extra glyph contour reference.",
    )
    parser.add_argument(
        "--glyph_contour_ref_blur",
        type=float,
        default=0.8,
        help="Gaussian blur sigma for the extra glyph contour reference. 0 disables blur.",
    )
    parser.add_argument(
        "--rgb_gaussian_padding",
        action="store_true",
        default=True,
        help="Pad straight RGB colors around the alpha contour with alpha-weighted Gaussian colors.",
    )
    parser.add_argument(
        "--no_rgb_gaussian_padding",
        action="store_false",
        dest="rgb_gaussian_padding",
        help="Disable alpha-contour Gaussian RGB padding.",
    )
    parser.add_argument("--rgb_padding_blur", type=int, default=21, help="Gaussian kernel size for RGB contour padding.")
    parser.add_argument("--rgb_padding_dilate", type=int, default=11, help="Dilation kernel size for RGB contour padding.")
    parser.add_argument("--rgb_padding_inner", type=int, default=5, help="Inner feather width for seamless RGB contour padding.")
    parser.add_argument(
        "--alpha_edge_blur",
        action="store_true",
        default=True,
        help="Slightly blur the target alpha edge to reduce stair-step aliasing.",
    )
    parser.add_argument(
        "--no_alpha_edge_blur",
        action="store_false",
        dest="alpha_edge_blur",
        help="Disable target alpha edge blur.",
    )
    parser.add_argument("--alpha_edge_blur_kernel", type=int, default=5, help="Gaussian kernel size for target alpha edge blur.")
    parser.add_argument("--alpha_edge_blur_sigma", type=float, default=1.2, help="Gaussian sigma for target alpha edge blur.")
    parser.add_argument("--alpha_edge_band", type=int, default=9, help="Morphological band size around alpha contour for alpha blur.")
    parser.add_argument(
        "--rgb_edge_blur",
        action="store_true",
        default=False,
        help="Blur only a narrow RGB band around the alpha contour.",
    )
    parser.add_argument(
        "--no_rgb_edge_blur",
        action="store_false",
        dest="rgb_edge_blur",
        help="Disable RGB contour-band blur.",
    )
    parser.add_argument("--rgb_edge_blur_kernel", type=int, default=5, help="Gaussian kernel size for RGB contour-band blur.")
    parser.add_argument("--rgb_edge_band", type=int, default=9, help="Morphological band size around alpha contour for RGB blur.")
    parser.add_argument("--rgb_edge_blur_strength", type=float, default=0.5, help="Blend strength for RGB contour-band blur.")
    parser.add_argument(
        "--compose_min_dist",
        type=int,
        default=48,
        help="Minimum raw-mask distance in pixels between composed stroke patches.",
    )
    parser.add_argument(
        "--compose_layout_gap",
        type=int,
        default=48,
        help="Cell gap in pixels for multi-stroke composition layouts before compaction.",
    )
    parser.add_argument(
        "--compose_final_margin",
        type=int,
        default=24,
        help="Final canvas margin in pixels for composed target samples.",
    )
    parser.add_argument(
        "--compose_compact_strength",
        type=float,
        default=0.45,
        help="How far composed patches are pulled toward the center; lower values keep larger spacing.",
    )
    parser.add_argument(
        "--condition_mask_threshold",
        type=int,
        default=8,
        help="Alpha threshold used before deriving the filled condition mask from RGBA alpha.",
    )
    parser.add_argument(
        "--condition_mask_close",
        type=int,
        default=7,
        help="Morphological close kernel for the derived filled condition mask.",
    )
    parser.add_argument(
        "--condition_mask_dilate",
        type=int,
        default=11,
        help="Dilation kernel for expanding the derived filled condition mask.",
    )
    parser.add_argument(
        "--condition_mask_erode",
        type=int,
        default=0,
        help="Erosion kernel for shrinking the derived condition mask after dilation. 0 disables it.",
    )
    parser.add_argument(
        "--condition_mask_min_area",
        type=int,
        default=0,
        help="Drop derived condition-mask connected components smaller than this area before contour fill. 0 disables it.",
    )
    parser.add_argument(
        "--condition_mask_keep_largest",
        type=int,
        default=0,
        help="Keep only the N largest connected components for the derived condition mask. 0 disables it.",
    )
    parser.add_argument(
        "--condition_mask_feather",
        type=float,
        default=1.2,
        help="Gaussian sigma for feathering the derived condition mask after fill/dilation. 0 disables it.",
    )
    parser.add_argument(
        "--rgb_padding_softness",
        type=float,
        default=0.05,
        help="Soft blending denominator for Gaussian RGB padding outside the alpha contour.",
    )
    parser.add_argument(
        "--rgb_padding_max_weight",
        type=float,
        default=0.18,
        help="Maximum blend weight for Gaussian RGB padding so padded colors do not become a hard halo target.",
    )

    # dreambooth特有，是否使用先验保持损失（prior preservation loss），如果使用，需要提供--class_data_dir和--class_prompt参数，-with_prior_preservation在下面已经略过了，故这个参数也是无效的，也不需要占位
    parser.add_argument(
        "--with_prior_preservation",
        default=False,
        action="store_true",
        help="Flag to add prior preservation loss.",
    )
    parser.add_argument("--prior_loss_weight", type=float, default=1.0, help="The weight of prior preservation loss.")

    # dreambooth特有，利用模型自身生成n张普通物体的图片，作为参考图片，和--with_prior_preservation绑定的，-with_prior_preservation在下面已经略过了，故这个参数也是无效的，也不需要占位
    parser.add_argument(
        "--num_class_images",
        type=int,
        default=100,
        help=(
            "Minimal class images for prior preservation loss. If there are not enough images already present in"
            " class_data_dir, additional images will be sampled with class_prompt."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="flux-dreambooth-lora",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")

    # 当不启用--aspect_ratio_buckets参数时，则一定会用到--resolution，为固定桶大小的分辨率为resolution * resolution
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )

    # 用于设置分桶操作的各个桶的分辨率，在我们的实验中不启用该函数即可
    parser.add_argument(
        "--aspect_ratio_buckets",
        type=str,
        default=None,
        help=(
            "Aspect ratio buckets to use for training. Define as a string of 'h1,w1;h2,w2;...'. "
            "e.g. '1024,1024;768,1360;1360,768;880,1168;1168,880;1248,832;832,1248'"
            "Images will be resized and cropped to fit the nearest bucket. If provided, --resolution is ignored."
        ),
    )
    parser.add_argument(
        "--center_crop",
        default=False,
        action="store_true",
        help=(
            "Whether to center crop the input images to the resolution. If not set, the images will be randomly"
            " cropped. The images will be resized to the resolution first before cropping."
        ),
    )
    parser.add_argument(
        "--random_flip",
        action="store_true",
        help="whether to randomly flip images horizontally",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=4, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--sample_batch_size", type=int, default=4, help="Batch size (per device) for sampling images."
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints can be used both as final"
            " checkpoints in case they are better than the last checkpoint, and are also suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )

    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=3.5,
        help="the FLUX.1 dev variant is a guidance distilled model",
    )

    parser.add_argument(
        "--text_encoder_lr",
        type=float,
        default=5e-6,
        help="Text encoder learning rate to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument("--lr_power", type=float, default=1.0, help="Power factor of the polynomial scheduler.")
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument(
        "--weighting_scheme",
        type=str,
        default="none",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"],
        help=('We default to the "none" weighting scheme for uniform sampling and uniform loss'),
    )
    parser.add_argument(
        "--logit_mean", type=float, default=0.0, help="mean to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--logit_std", type=float, default=1.0, help="std to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--mode_scale",
        type=float,
        default=1.29,
        help="Scale of mode weighting scheme. Only effective when using the `'mode'` as the `weighting_scheme`.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="AdamW",
        help=('The optimizer type to use. Choose between ["AdamW", "prodigy"]'),
    )

    parser.add_argument(
        "--use_8bit_adam",
        action="store_true",
        help="Whether or not to use 8-bit Adam from bitsandbytes. Ignored if optimizer is not set to AdamW",
    )

    parser.add_argument(
        "--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam and Prodigy optimizers."
    )
    parser.add_argument(
        "--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam and Prodigy optimizers."
    )
    parser.add_argument(
        "--prodigy_beta3",
        type=float,
        default=None,
        help="coefficients for computing the Prodigy stepsize using running averages. If set to None, "
        "uses the value of square root of beta2. Ignored if optimizer is adamW",
    )
    parser.add_argument("--prodigy_decouple", type=bool, default=True, help="Use AdamW style decoupled weight decay")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-04, help="Weight decay to use for unet params")
    parser.add_argument(
        "--adam_weight_decay_text_encoder", type=float, default=1e-03, help="Weight decay to use for text_encoder"
    )

    parser.add_argument(
        "--lora_layers",
        type=str,
        default=None,
        help=(
            'The transformer modules to apply LoRA training on. Please specify the layers in a comma separated. E.g. - "to_k,to_q,to_v,to_out.0" will result in lora training of attention layers only'
        ),
    )

    parser.add_argument(
        "--adam_epsilon",
        type=float,
        default=1e-08,
        help="Epsilon value for the Adam optimizer and Prodigy optimizers.",
    )

    parser.add_argument(
        "--prodigy_use_bias_correction",
        type=bool,
        default=True,
        help="Turn on Adam's bias correction. True by default. Ignored if optimizer is adamW",
    )
    parser.add_argument(
        "--prodigy_safeguard_warmup",
        type=bool,
        default=True,
        help="Remove lr from the denominator of D estimate to avoid issues during warm-up stage. True by default. "
        "Ignored if optimizer is adamW",
    )
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )

    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )

    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--upcast_before_saving",
        action="store_true",
        default=False,
        help=(
            "Whether to upcast the trained transformer layers to float32 before saving (at the end of training). "
            "Defaults to precision dtype used for training to save memory"
        ),
    )
    parser.add_argument(
        "--offload",
        action="store_true",
        help="Whether to offload the VAE and the text encoder to CPU when they are not used.",
    )
    parser.add_argument(
        "--prior_generation_precision",
        type=str,
        default=None,
        choices=["no", "fp32", "fp16", "bf16"],
        help=(
            "Choose prior generation precision between fp32, fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to  fp16 if a GPU is available else fp32."
        ),
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument("--enable_npu_flash_attention", action="store_true", help="Enabla Flash Attention for NPU")
    parser.add_argument("--fsdp_text_encoder", action="store_true", help="Use FSDP for text encoder")

    parser.add_argument(
        "--caption_prefix",
        type=str,
        default="",
        help="Optional prefix to prepend to each caption prompt (e.g. '<yarnstyle>, ')",
    )
    parser.add_argument(
        "--caption_suffix",
        type=str,
        default="",
        help="Optional suffix to append to each caption prompt (e.g. ', high quality')",
    )
    parser.add_argument(
        "--use_caption_instead_of_instance_prompt",
        action="store_true",
        help="If set and caption_column is provided, use caption (with optional prefix/suffix) as prompt; "
             "otherwise fall back to instance_prompt.",
    )
    parser.add_argument(
        "--use_sample_captions",
        action="store_true",
        help="Use per-sample captions returned by SemiTransFontDataset instead of the fixed instance prompt.",
    )
    parser.add_argument(
        "--empty_noedit_sample_prompt",
        action="store_true",
        help="When using grouped noedit/edit samples, force noedit samples to use an empty prompt.",
    )
    parser.add_argument(
        "--run_initial_validation",
        action="store_true",
        help="Run systematic validation once at lora_step_0 before any optimizer update.",
    )
    parser.add_argument(
        "--compose_num_patches_min",
        type=int,
        default=2,
        help="Minimum number of stroke patches composed into one training canvas.",
    )
    parser.add_argument(
        "--compose_num_patches_max",
        type=int,
        default=5,
        help="Maximum number of stroke patches composed into one training canvas.",
    )
    parser.add_argument(
        "--compose_within_sample_group",
        action="store_true",
        help="When composing multiple patches, sample additional patches only from the same sample group as the anchor.",
    )
    parser.add_argument(
        "--disable_patch_transform",
        action="store_true",
        help="Disable random flip, rotation, and scale in SemiTransFontDataset.transform_patch for no-augmentation ablations.",
    )
    parser.add_argument(
        "--debug_first_batch_timing",
        action="store_true",
        help="Print timing checkpoints for dataloader warmup and the first training batch.",
    )

    # ### 【新增】参考图路径
    # parser.add_argument(
    #     "--ref_data_dir",
    #     type=str,
    #     default=None,
    #     help="A folder containing the reference images (must have same filenames as instance images).",
    # )

    # ### 【新增】Mask路径
    # parser.add_argument(
    #     "--mask_data_dir", 
    #     type=str, 
    #     default=None, 
    #     help="Path to mask data"
    # )
    configure_parser(parser, "train", input_args)
    args = parser.parse_args(input_args)

    if args.flux_variant == "no_data_engine" and args.instance_data_dir is None and args.dataset_name is None:
        args.instance_data_dir = no_data_engine.training_data(os.environ)

    if args.dataset_name is None and args.instance_data_dir is None:
        raise ValueError("Specify either `--dataset_name` or `--instance_data_dir`")

    if args.dataset_name is not None and args.instance_data_dir is not None:
        raise ValueError("Specify only one of `--dataset_name` or `--instance_data_dir`")
    if args.do_fp8_training and args.bnb_quantization_config_path:
        raise ValueError("Both `do_fp8_training` and `bnb_quantization_config_path` cannot be passed.")

    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    if args.with_prior_preservation:
        if args.class_data_dir is None:
            raise ValueError("You must specify a data directory for class images.")
        if args.class_prompt is None:
            raise ValueError("You must specify prompt for class images.")
    else:
        # logger is not available yet
        if args.class_data_dir is not None:
            warnings.warn("You need not use --class_data_dir without --with_prior_preservation.")
        if args.class_prompt is not None:
            warnings.warn("You need not use --class_prompt without --with_prior_preservation.")

    return args
