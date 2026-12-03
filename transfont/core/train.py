#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import copy
import itertools
import json
import logging
import math
import os
import random
import shutil
import time

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from huggingface_hub import create_repo, upload_folder
from huggingface_hub.utils import insecure_hashlib
from peft import LoraConfig, prepare_model_for_kbit_training, set_peft_model_state_dict
from peft.utils import get_peft_model_state_dict
from PIL import Image
from PIL.ImageOps import exif_transpose
from torch.utils.data import Dataset
from torch.utils.data.sampler import BatchSampler
from torchvision import transforms
from torchvision.transforms import functional as TF
import csv

from tqdm.auto import tqdm
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

from datasets import load_from_disk, load_dataset

from dataset import SemiTransFontDataset


import diffusers
from diffusers import (
    AutoencoderKLFlux2,
    BitsAndBytesConfig,
    FlowMatchEulerDiscreteScheduler,
)
from flux_backend import condition_kwargs, flux_classes

from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    _collate_lora_metadata,
    _to_cpu_contiguous,
    cast_training_params,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
    find_nearest_bucket,
    free_memory,
    get_fsdp_kwargs_from_accelerator,
    offload_models,
    parse_buckets_string,
    wrap_with_fsdp,
)
from diffusers.utils import (
    check_min_version,
    convert_unet_state_dict_to_peft,
    is_wandb_available,
)
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.utils.import_utils import is_torch_npu_available
from diffusers.utils.torch_utils import is_compiled_module

from parser_helper import parse_args

from utils import (
    patchify_latents,
    unpatchify_latents,
    build_packed_font_condition,
    prepare_latent_ids,
    save_model_card,
    log_validation,
    module_filter_fn
)

# Smoke prompt backup:
# FIXED_PROMPT = (
#     "pink smoke texture strokes arranged into a Chinese character-like shape, "
#     "disconnected smoke strokes, varying stroke thickness, "
#     "broad and fine smoke wisps, soft dense and airy texture variation, "
#     "black background"
# )
# FIXED_PROMPT = (
#     "translucent magenta smoke typography, wispy vapor trails, "
#         "soft semi-transparent smoke texture, black background"
#         "a complex Chinese character, dense typographic structure"
# )
# Bubble prompt backup:
# FIXED_PROMPT = (
#         "translucent soap bubble arranged into a Chinese character-like shape, continuous bubble film, "
#         "glossy transparent surface, bright rim highlights, subtle blue and violet refraction, black background"
# )
# The active training prompt is controlled by run_lora_train.sh via --instance_prompt.

if getattr(torch, "distributed", None) is not None:
    import torch.distributed as dist

if is_wandb_available():
    import wandb

# Will error if the minimal vesion of diffusers is not installed. Remove at your own risks.
check_min_version("0.38.0.dev0")

logger = get_logger(__name__)


def materialize_custom_meta_parameters(module: torch.nn.Module, dtype: torch.dtype) -> int:
    """Initialize custom parameters that are not present in the pretrained Flux checkpoint."""
    materialized = 0
    for name, param in list(module.named_parameters()):
        if not getattr(param, "is_meta", False):
            continue

        ref_dtype, ref_device = dtype, torch.device("cpu")
        for _, ref_param in module.named_parameters():
            if not getattr(ref_param, "is_meta", False):
                ref_dtype, ref_device = ref_param.dtype, ref_param.device
                break

        parts = name.split(".")
        param_name = parts[-1]
        parent_module = module
        for part in parts[:-1]:
            if hasattr(parent_module, part):
                parent_module = getattr(parent_module, part)
            else:
                try:
                    parent_module = parent_module[int(part)]
                except Exception as exc:
                    raise RuntimeError(f"Cannot resolve module path for '{name}', stuck at '{part}'") from exc

        linear_idx = parts[-2] if len(parts) >= 2 else ""
        if "font_gate_fc" in name and param_name == "weight" and linear_idx == "0":
            new_tensor = torch.empty(param.shape, dtype=ref_dtype, device=ref_device)
            torch.nn.init.kaiming_uniform_(new_tensor, a=math.sqrt(5))
            init_type = "kaiming"
        elif name == "alpha_fusion_head.weight":
            new_tensor = torch.full(param.shape, 1.0 / 3.0, dtype=ref_dtype, device=ref_device)
            init_type = "mean_fusion"
        else:
            new_tensor = torch.zeros(param.shape, dtype=ref_dtype, device=ref_device)
            init_type = "zeros"

        setattr(parent_module, param_name, torch.nn.Parameter(new_tensor, requires_grad=param.requires_grad))
        logger.debug(f"Initialized meta param '{name}' -> {init_type}")
        materialized += 1

    return materialized


def initialize_alpha_branch_for_lora(module: torch.nn.Module, dtype: torch.dtype, reason: str) -> None:
    materialize_custom_meta_parameters(module, dtype)
    if hasattr(module, "initialize_alpha_branch_from_rgb"):
        module.initialize_alpha_branch_from_rgb()
        logger.info(f"alpha Flux branch initialized from RGB before {reason}")


def load_font_gate_fc_state(font_gate_fc: torch.nn.Module, path: str) -> None:
    state = torch.load(path, map_location="cpu", weights_only=True)
    current = font_gate_fc.state_dict()
    first_weight = "0.weight"
    if (
        first_weight in state
        and first_weight in current
        and state[first_weight].shape != current[first_weight].shape
    ):
        adapted = current[first_weight].clone()
        copy_cols = min(adapted.shape[1], state[first_weight].shape[1])
        adapted[:, :copy_cols] = state[first_weight][:, :copy_cols].to(adapted.dtype)
        state[first_weight] = adapted
        logger.info(
            "font_gate_fc first layer adapted to %s; compatible columns copied and remaining columns kept initialized",
            tuple(current[first_weight].shape),
        )
    font_gate_fc.load_state_dict(state, strict=False)


def compute_alpha_composite_loss(
    pred_alpha: torch.Tensor,
    target_alpha: torch.Tensor,
    target_img: torch.Tensor,
) -> torch.Tensor:
    pred_alpha = pred_alpha.float().clamp(0, 1)
    target_alpha = target_alpha.float().clamp(0, 1)
    target_rgb = (target_img.float() / 2.0 + 0.5).clamp(0, 1)

    batch_size, _, height, width = target_rgb.shape
    device = target_rgb.device
    dtype = target_rgb.dtype
    constant_backgrounds = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]],
        device=device,
        dtype=dtype,
    ).view(3, 1, 3, 1, 1)
    constant_backgrounds = constant_backgrounds.expand(-1, batch_size, -1, height, width)
    random_background = torch.rand(1, batch_size, 3, 1, 1, device=device, dtype=dtype).expand(
        -1, -1, -1, height, width
    )
    backgrounds = torch.cat([constant_backgrounds, random_background], dim=0)

    pred_comp = target_rgb.unsqueeze(0) * pred_alpha.unsqueeze(0) + backgrounds * (1.0 - pred_alpha.unsqueeze(0))
    gt_comp = target_rgb.unsqueeze(0) * target_alpha.unsqueeze(0) + backgrounds * (1.0 - target_alpha.unsqueeze(0))
    return F.mse_loss(pred_comp, gt_comp)


def _to_luma(image: torch.Tensor) -> torch.Tensor:
    if image.shape[1] == 1:
        return image
    weights = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (image * weights).sum(dim=1, keepdim=True)


def sobel_edge_map(image: torch.Tensor) -> torch.Tensor:
    image = _to_luma(image.float())
    kx = image.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
    ky = image.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3)
    gx = F.conv2d(image, kx, padding=1)
    gy = F.conv2d(image, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def laplacian_high_frequency_map(image: torch.Tensor) -> torch.Tensor:
    image = _to_luma(image.float())
    kernel = image.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]]).view(1, 1, 3, 3)
    return F.conv2d(image, kernel, padding=1).abs()


def stroke_edge_band(mask: torch.Tensor, kernel_size: int = 17) -> torch.Tensor:
    mask = (mask.float() > 0.5).to(mask.dtype)
    kernel_size = max(3, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = 1.0 - F.max_pool2d(1.0 - mask, kernel_size=kernel_size, stride=1, padding=pad)
    return (dilated - eroded).clamp(0, 1).detach()


def compute_stroke_detail_losses(
    pred_alpha: torch.Tensor | None,
    target_alpha: torch.Tensor,
    pred_rgb: torch.Tensor | None,
    target_img: torch.Tensor,
    edge_band_kernel: int = 17,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_alpha = target_alpha.float().clamp(0, 1)
    edge_weight = 0.25 + 1.75 * stroke_edge_band(target_alpha, kernel_size=edge_band_kernel)

    if pred_alpha is not None:
        pred_alpha = pred_alpha.float().clamp(0, 1)
        alpha_edge_loss = F.l1_loss(
            sobel_edge_map(pred_alpha) * edge_weight,
            sobel_edge_map(target_alpha) * edge_weight,
        )
    else:
        alpha_edge_loss = target_alpha.new_zeros(())

    if pred_rgb is not None:
        pred_rgb = pred_rgb.float().clamp(0, 1)
        target_rgb = (target_img.float() / 2.0 + 0.5).clamp(0, 1)
        rgb_hf_loss = F.l1_loss(
            laplacian_high_frequency_map(pred_rgb) * edge_weight,
            laplacian_high_frequency_map(target_rgb) * edge_weight,
        )
    else:
        rgb_hf_loss = target_alpha.new_zeros(())

    return alpha_edge_loss, rgb_hf_loss


def compute_joint_alpha_latent_edge_loss(
    pred_joint_x0: torch.Tensor,
    target_joint_latents: torch.Tensor,
    target_alpha: torch.Tensor,
    edge_band_kernel: int = 17,
) -> torch.Tensor:
    """Constrain the alpha half of a joint RGB|alpha canvas without VAE decoding."""
    split = pred_joint_x0.shape[-1] // 2
    pred_alpha_latents = pred_joint_x0[:, :, :, split:].float()
    target_alpha_latents = target_joint_latents[:, :, :, split:].float()

    # A mean absolute spatial derivative over all latent channels preserves the
    # VAE's alpha-panel boundary information while keeping the extra loss cheap.
    def latent_edge_map(latents: torch.Tensor) -> torch.Tensor:
        dx = F.pad((latents[:, :, :, 1:] - latents[:, :, :, :-1]).abs(), (0, 1, 0, 0))
        dy = F.pad((latents[:, :, 1:, :] - latents[:, :, :-1, :]).abs(), (0, 0, 0, 1))
        return (dx + dy).mean(dim=1, keepdim=True)

    alpha_lowres = F.interpolate(
        target_alpha.float().clamp(0, 1),
        size=pred_alpha_latents.shape[-2:],
        mode="area",
    )
    edge_weight = 0.25 + 1.75 * stroke_edge_band(alpha_lowres, kernel_size=edge_band_kernel)
    return F.l1_loss(
        latent_edge_map(pred_alpha_latents) * edge_weight,
        latent_edge_map(target_alpha_latents) * edge_weight,
    )


def main(args):
    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError(
            "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
            " Please use `hf auth login` to authenticate with the Hub."
        )

    if torch.backends.mps.is_available() and args.mixed_precision == "bf16":
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )
    if args.do_fp8_training:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    logging_dir = Path(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[kwargs],
    )

    # Disable AMP for MPS.
    if torch.backends.mps.is_available():
        accelerator.native_amp = False

    if args.report_to == "wandb":
        if not is_wandb_available():
            raise ImportError("Make sure to install wandb if you want to use it for logging during training.")

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_warning()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if args.joint_rgb_alpha_canvas and args.train_alpha_branch:
        logger.warning(
            "--joint_rgb_alpha_canvas uses the main RGB denoising branch to predict both RGB and alpha; "
            "--train_alpha_branch is disabled for this run."
        )
        args.train_alpha_branch = False

    use_extensions = args.train_alpha_branch or args.use_font_mask_adapter
    pipeline_class, transformer_class = flux_classes(use_extensions)
    logger.info("Klein backend: %s", "extended" if use_extensions else "native Diffusers")

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

        if args.push_to_hub:
            repo_id = create_repo(
                repo_id=args.hub_model_id or Path(args.output_dir).name,
                exist_ok=True,
            ).repo_id

    # Load the tokenizers
    tokenizer = Qwen2TokenizerFast.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="tokenizer",
        revision=args.revision,
    )

    # For mixed precision training we cast all non-trainable weights (vae, text_encoder and transformer) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Load scheduler and models
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="scheduler",
        revision=args.revision,
    )
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)
    vae = AutoencoderKLFlux2.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        revision=args.revision,
        variant=args.variant,
    )
    latents_bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(accelerator.device)
    latents_bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(
        accelerator.device
    )
    
    # Encode latents and patchify them.
    latents_bn_mean_3d = latents_bn_mean.view(1, 1, -1)
    latents_bn_std_3d = latents_bn_std.view(1, 1, -1)

    quantization_config = None
    if args.bnb_quantization_config_path is not None:
        with open(args.bnb_quantization_config_path, "r") as f:
            config_kwargs = json.load(f)
            if "load_in_4bit" in config_kwargs and config_kwargs["load_in_4bit"]:
                config_kwargs["bnb_4bit_compute_dtype"] = weight_dtype
        quantization_config = BitsAndBytesConfig(**config_kwargs)

    transformer = transformer_class.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        revision=args.revision,
        variant=args.variant,
        quantization_config=quantization_config,
        torch_dtype=weight_dtype,
    )
    materialize_custom_meta_parameters(transformer, weight_dtype)
    if args.train_alpha_branch:
        initialize_alpha_branch_for_lora(transformer, weight_dtype, "adapter training")
    # ==============================================================================
    if args.bnb_quantization_config_path is not None:
        transformer = prepare_model_for_kbit_training(transformer, use_gradient_checkpointing=False)

    text_encoder = Qwen3ForCausalLM.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision, variant=args.variant
    )
    text_encoder.requires_grad_(False)

    # We only train the additional adapter LoRA layers
    transformer.requires_grad_(False)
    vae.requires_grad_(False)

    if args.enable_npu_flash_attention:
        if is_torch_npu_available():
            logger.info("npu flash attention enabled.")
            transformer.set_attention_backend("_native_npu")
        else:
            raise ValueError("npu flash attention requires torch_npu extensions and is supported only on npu device ")

    if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    to_kwargs = {"dtype": weight_dtype, "device": accelerator.device} if not args.offload else {"dtype": weight_dtype}
    # flux vae is stable in bf16 so load it in weight_dtype to reduce memory
    vae.to(**to_kwargs)
    # we never offload the transformer to CPU, so we can just use the accelerator device
    transformer_to_kwargs = (
        {"device": accelerator.device}
        if args.bnb_quantization_config_path is not None
        else {"device": accelerator.device, "dtype": weight_dtype}
    )

    is_fsdp = getattr(accelerator.state, "fsdp_plugin", None) is not None
    if not is_fsdp:
        transformer.to(**transformer_to_kwargs)

    if args.do_fp8_training:
        convert_to_float8_training(
            transformer, module_filter_fn=module_filter_fn, config=Float8LinearConfig(pad_inner_dim=True)
        )

    text_encoder.to(**to_kwargs)
    # Initialize a text encoding pipeline and keep it to CPU for now.
    text_encoding_pipeline = pipeline_class.from_pretrained(
        args.pretrained_model_name_or_path,
        vae=None,
        transformer=None,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=None,
        revision=args.revision,
    )

    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()

    if args.lora_layers is not None:
        target_modules = [layer.strip() for layer in args.lora_layers.split(",")]
    else:
        # Save LoRA weights.
        # target_modules = [
        #     "x_embedder",
        #     "attn.to_k",
        #     "attn.to_q",
        #     "attn.to_v",
        #     "attn.to_out.0",
        #     "attn.add_k_proj",
        #     "attn.add_q_proj",
        #     "attn.add_v_proj",
        #     "attn.to_add_out",
        #     "ff.net.0.proj",
        #     "ff.net.2",
        #     "ff_context.net.0.proj",
        #     "ff_context.net.2",
        # ]
        target_modules = [

            "x_embedder",

            "attn.to_k",
            "attn.to_q",
            "attn.to_v",
            "attn.to_out.0",
            "attn.add_k_proj",
            "attn.add_q_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
            "ff.linear_in",

            # Double-stream feed-forward LoRA layers.
            "ff.linear_out",
            "ff_context.linear_in",
            "ff_context.linear_out",
            "attn.to_qkv_mlp_proj",

            # Single-stream fused attention/MLP LoRA layer.
        ]
    if args.train_alpha_branch:
        for alpha_target_module in ("alpha_x_embedder", "alpha_proj_out"):
            if alpha_target_module not in target_modules:
                target_modules.append(alpha_target_module)
        for adapter_prefix in ("rgb_to_alpha_double", "rgb_to_alpha_single"):
            adapter_layers = getattr(transformer, adapter_prefix, None)
            if adapter_layers is not None:
                for layer_idx in range(len(adapter_layers)):
                    alpha_target_module = f"{adapter_prefix}.{layer_idx}.cross_proj"
                    if alpha_target_module not in target_modules:
                        target_modules.append(alpha_target_module)


    # now we will add new LoRA weights the transformer layers
    transformer_lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=target_modules,
    )
    transformer.add_adapter(transformer_lora_config)

    if args.use_font_mask_adapter and hasattr(transformer, 'font_gate_fc') and transformer.font_gate_fc is not None:
        transformer.font_gate_fc.requires_grad_(True)
        transformer._font_gate_fc_untrained = False
        logger.info("font_gate_fc was unfrozen after add_adapter to avoid PEFT freezing it")
    elif hasattr(transformer, 'font_gate_fc') and transformer.font_gate_fc is not None:
        transformer.font_gate_fc.requires_grad_(False)
        logger.info("font_gate_fc mask adapter is disabled; glyph mask is only used as a reference image")
    if args.train_alpha_branch and hasattr(transformer, "alpha_proj_out"):
        logger.info("alpha branch will be trained through LoRA adapters; base alpha modules stay frozen")
        for adapter_prefix in ("alpha_to_rgb_double", "alpha_to_rgb_single"):
            adapter_layers = getattr(transformer, adapter_prefix, None)
            if adapter_layers is not None:
                adapter_layers.requires_grad_(False)
        logger.info("cross-branch adapters are one-way: RGB -> alpha; alpha -> RGB is disabled")
        if (
            (
                args.alpha_fusion_loss_weight > 0
                or args.alpha_composite_loss_weight > 0
                or args.stroke_alpha_edge_loss_weight > 0
            )
            and hasattr(transformer, "alpha_fusion_head")
        ):
            transformer.alpha_fusion_head.requires_grad_(True)
            logger.info("alpha_fusion_head was unfrozen for learned RGB-to-alpha channel fusion")

        alpha_trainable_names = [
            name
            for name, param in transformer.named_parameters()
            if param.requires_grad
            and (
                "alpha_transformer_blocks" in name
                or "alpha_single_transformer_blocks" in name
                or "alpha_x_embedder" in name
                or "alpha_proj_out" in name
                or "rgb_to_alpha" in name
            )
        ]
        if not alpha_trainable_names:
            raise RuntimeError("train_alpha_branch is enabled, but no alpha LoRA parameters are trainable.")
        logger.info(
            "alpha LoRA trainable tensors: %d; examples: %s",
            len(alpha_trainable_names),
            ", ".join(alpha_trainable_names[:8]),
        )

    if args.use_font_mask_adapter and args.debug_first_batch_timing:
        # Check font_gate_fc initialization and trainability.
        for name, param in transformer.named_parameters():
            if "font_gate_fc" in name:
                is_zero = torch.all(param.data == 0).item()
                logger.info(f"{name}: all_zero={is_zero}, requires_grad={param.requires_grad}")

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
    def save_model_hook(models, weights, output_dir):
        transformer_cls = type(unwrap_model(transformer))

        # 1) Validate and pick the transformer model
        modules_to_save: dict[str, Any] = {}
        transformer_model = None

        for model in models:
            if isinstance(unwrap_model(model), transformer_cls):
                transformer_model = model
                modules_to_save["transformer"] = model
            else:
                raise ValueError(f"unexpected save model: {model.__class__}")

        if transformer_model is None:
            raise ValueError("No transformer model found in 'models'")

        # 2) Optionally gather FSDP state dict once
        state_dict = accelerator.get_state_dict(model) if is_fsdp else None

        # 3) Only main process materializes the LoRA state dict
        transformer_lora_layers_to_save = None
        if accelerator.is_main_process:
            peft_kwargs = {}
            if is_fsdp:
                peft_kwargs["state_dict"] = state_dict

            transformer_lora_layers_to_save = get_peft_model_state_dict(
                unwrap_model(transformer_model) if is_fsdp else transformer_model,
                **peft_kwargs,
            )

            if is_fsdp:
                transformer_lora_layers_to_save = _to_cpu_contiguous(transformer_lora_layers_to_save)

            # make sure to pop weight so that corresponding model is not saved again
            if weights:
                weights.pop()

            pipeline_class.save_lora_weights(
                output_dir,
                transformer_lora_layers=transformer_lora_layers_to_save,
                **_collate_lora_metadata(modules_to_save),
            )

            # Handle font_gate_fc parameters.
            raw_transformer = unwrap_model(transformer)
            if args.use_font_mask_adapter and hasattr(raw_transformer, 'font_gate_fc') and raw_transformer.font_gate_fc is not None:
                torch.save(raw_transformer.font_gate_fc.state_dict(), os.path.join(output_dir, "font_gate_fc.bin"))
            if hasattr(raw_transformer, "alpha_proj_out"):
                torch.save(raw_transformer.alpha_proj_out.state_dict(), os.path.join(output_dir, "alpha_proj_out.bin"))
            if hasattr(raw_transformer, "alpha_fusion_head"):
                torch.save(
                    raw_transformer.alpha_fusion_head.state_dict(),
                    os.path.join(output_dir, "alpha_fusion_head.bin"),
                )

    def load_model_hook(models, input_dir):
        transformer_ = None

        if not is_fsdp:
            while len(models) > 0:
                model = models.pop()

                if isinstance(unwrap_model(model), type(unwrap_model(transformer))):
                    transformer_ = unwrap_model(model)
                else:
                    raise ValueError(f"unexpected save model: {model.__class__}")
        else:
            transformer_ = transformer_class.from_pretrained(
                args.pretrained_model_name_or_path,
                subfolder="transformer",
                torch_dtype=weight_dtype,
            )
            if args.train_alpha_branch:
                initialize_alpha_branch_for_lora(transformer_, weight_dtype, "checkpoint load")
            transformer_.add_adapter(transformer_lora_config)
            if (
                args.train_alpha_branch
                and (
                    args.alpha_fusion_loss_weight > 0
                    or args.alpha_composite_loss_weight > 0
                    or args.stroke_alpha_edge_loss_weight > 0
                )
                and hasattr(transformer_, "alpha_fusion_head")
            ):
                transformer_.alpha_fusion_head.requires_grad_(True)

        # lora_state_dict = pipeline_class.lora_state_dict(input_dir)
        lora_state_dict = pipeline_class.lora_state_dict(
            input_dir,
            weight_name="pytorch_lora_weights.safetensors",
        )

        transformer_state_dict = {
            f"{k.replace('transformer.', '')}": v for k, v in lora_state_dict.items() if k.startswith("transformer.")
        }
        transformer_state_dict = convert_unet_state_dict_to_peft(transformer_state_dict)
        incompatible_keys = set_peft_model_state_dict(transformer_, transformer_state_dict, adapter_name="default")
        if incompatible_keys is not None:
            # check only for unexpected keys
            unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
            if unexpected_keys:
                logger.warning(
                    f"Loading adapter weights from state_dict led to unexpected keys not found in the model: "
                    f" {unexpected_keys}. "
                )

        # Make sure the trainable params are in float32. This is again needed since the base models
        # are in `weight_dtype`. More details:
        # https://github.com/huggingface/diffusers/pull/6514#discussion_r1449796804
        if args.mixed_precision == "fp16":
            models = [transformer_]
            # only upcast trainable parameters (LoRA) into fp32
            cast_training_params(models)

        # Handle font_gate_fc parameters.
        fg_path = os.path.join(input_dir, "font_gate_fc.bin")
        if args.use_font_mask_adapter and os.path.exists(fg_path) and hasattr(transformer_, 'font_gate_fc') and transformer_.font_gate_fc is not None:
            load_font_gate_fc_state(transformer_.font_gate_fc, fg_path)
            logger.info(f"font_gate_fc weights loaded from {fg_path}")
        alpha_path = os.path.join(input_dir, "alpha_proj_out.bin")
        if os.path.exists(alpha_path) and hasattr(transformer_, "alpha_proj_out"):
            transformer_.alpha_proj_out.load_state_dict(torch.load(alpha_path, map_location="cpu", weights_only=True))
            logger.info(f"alpha_proj_out weights loaded from {alpha_path}")
        alpha_fusion_path = os.path.join(input_dir, "alpha_fusion_head.bin")
        if os.path.exists(alpha_fusion_path) and hasattr(transformer_, "alpha_fusion_head"):
            transformer_.alpha_fusion_head.load_state_dict(
                torch.load(alpha_fusion_path, map_location="cpu", weights_only=True)
            )
            logger.info(f"alpha_fusion_head weights loaded from {alpha_fusion_path}")

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Make sure the trainable params are in float32.
    if args.mixed_precision == "fp16":
        models = [transformer]
        # only upcast trainable parameters (LoRA) into fp32
        cast_training_params(models, dtype=torch.float32)

    # Handle font_gate_fc parameters.
    lora_params = []
    adapter_params = []
    for name, param in transformer.named_parameters():
        if param.requires_grad:
            if "font_gate_fc" in name:
                adapter_params.append(param)
            else:
                lora_params.append(param)

    params_to_optimize = [{"params": lora_params, "lr": args.learning_rate}]

    if len(adapter_params) > 0:
        params_to_optimize.append({"params": adapter_params, "lr": args.learning_rate})
        logger.info(f"mask/ref-alpha adapter params added to optimizer: {len(adapter_params)} tensor(s)")

    # Optimizer creation
    if not (args.optimizer.lower() == "prodigy" or args.optimizer.lower() == "adamw"):
        logger.warning(
            f"Unsupported choice of optimizer: {args.optimizer}.Supported optimizers include [adamW, prodigy]."
            "Defaulting to adamW"
        )
        args.optimizer = "adamw"

    if args.use_8bit_adam and not args.optimizer.lower() == "adamw":
        logger.warning(
            f"use_8bit_adam is ignored when optimizer is not set to 'AdamW'. Optimizer was "
            f"set to {args.optimizer.lower()}"
        )

    if args.optimizer.lower() == "adamw":
        if args.use_8bit_adam:
            try:
                import bitsandbytes as bnb
            except ImportError:
                raise ImportError(
                    "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
                )

            optimizer_class = bnb.optim.AdamW8bit
        else:
            optimizer_class = torch.optim.AdamW

        optimizer = optimizer_class(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
        )

    if args.optimizer.lower() == "prodigy":
        try:
            import prodigyopt
        except ImportError:
            raise ImportError("To use Prodigy, please install the prodigyopt library: `pip install prodigyopt`")

        optimizer_class = prodigyopt.Prodigy

        if args.learning_rate <= 0.1:
            logger.warning(
                "Learning rate is too low. When using prodigy, it's generally better to set learning rate around 1.0"
            )

        optimizer = optimizer_class(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            beta3=args.prodigy_beta3,
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
            decouple=args.prodigy_decouple,
            use_bias_correction=args.prodigy_use_bias_correction,
            safeguard_warmup=args.prodigy_safeguard_warmup,
        )

    if args.aspect_ratio_buckets is not None:
        buckets = parse_buckets_string(args.aspect_ratio_buckets)
    else:
        buckets = [(args.resolution, args.resolution)]
    logger.info(f"Using parsed aspect ratio buckets: {buckets}")

    train_dataset = SemiTransFontDataset(
        dataset_dir=args.instance_data_dir,
        target_resolution=args.resolution, 
        args=args
    )
    if args.debug_first_batch_timing:
        for debug_idx in range(min(2, len(train_dataset))):
            debug_start = time.perf_counter()
            debug_sample = train_dataset[debug_idx]
            debug_elapsed = time.perf_counter() - debug_start
            debug_text = debug_sample.get("text", "<fixed prompt>")
            logger.info(
                f"[debug timing] dataset[{debug_idx}] loaded in {debug_elapsed:.3f}s, "
                f"target={tuple(debug_sample['target_img'].shape)}, mask={tuple(debug_sample['mask_ref_img'].shape)}, "
                f"prompt={debug_text[:120]}"
            )
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.dataloader_num_workers,
    )

    def compute_text_embeddings(prompt, text_encoding_pipeline):

        with torch.no_grad():

            prompt_embeds, text_ids = text_encoding_pipeline.encode_prompt(
                prompt=prompt,
                max_sequence_length=args.max_sequence_length,
                text_encoder_out_layers=args.text_encoder_out_layers,
            )
        return prompt_embeds, text_ids

    fixed_prompt = args.instance_prompt or ""
    logger.info(f"Pre-computing text embeddings for fixed prompt: '{fixed_prompt}'")

    def apply_caption_affixes(text):
        return f"{args.caption_prefix or ''}{text}{args.caption_suffix or ''}"
    
    with offload_models(text_encoding_pipeline, device=accelerator.device, offload=args.offload):
        empty_prompt_embeds, empty_text_ids = compute_text_embeddings([fixed_prompt], text_encoding_pipeline)
        empty_prompt_embeds = empty_prompt_embeds.to(accelerator.device, dtype=weight_dtype)
        empty_text_ids = empty_text_ids.to(accelerator.device, dtype=weight_dtype)

    sample_prompt_embed_cache = {}
    if args.use_sample_captions:
        unique_prompts = []
        seen_prompts = set()
        for quad in getattr(train_dataset, "patch_quads", []):
            text = train_dataset._caption_for_quad(quad) if hasattr(train_dataset, "_caption_for_quad") else None
            prompt = apply_caption_affixes(text) if text is not None else fixed_prompt
            if prompt not in seen_prompts:
                seen_prompts.add(prompt)
                unique_prompts.append(prompt)
        logger.info(f"Pre-computing per-sample caption embeddings: {len(unique_prompts)} unique prompt(s)")
        if unique_prompts:
            prompt_t0 = time.perf_counter()
            with offload_models(text_encoding_pipeline, device=accelerator.device, offload=args.offload):
                cached_embeds, cached_ids = compute_text_embeddings(unique_prompts, text_encoding_pipeline)
            cached_embeds = cached_embeds.to(accelerator.device, dtype=weight_dtype)
            cached_ids = cached_ids.to(accelerator.device, dtype=weight_dtype)
            for prompt_idx, prompt in enumerate(unique_prompts):
                sample_prompt_embed_cache[prompt] = (
                    cached_embeds[prompt_idx : prompt_idx + 1],
                    cached_ids[prompt_idx : prompt_idx + 1],
                )
            text_encoding_pipeline = text_encoding_pipeline.to("cpu")
            logger.info(
                f"[caption cache] encoded {len(unique_prompts)} prompt(s) in "
                f"{time.perf_counter() - prompt_t0:.3f}s"
            )
            for prompt in unique_prompts:
                logger.info(f"[caption cache] cached prompt: {prompt[:160]}")

    text_encoding_pipeline = text_encoding_pipeline.to("cpu")
    del text_encoder, tokenizer
    free_memory()

    def format_sample_prompts(batch):
        texts = batch.get("text")
        if texts is None:
            batch_size = batch["target_img"].shape[0]
            return [fixed_prompt] * batch_size
        if isinstance(texts, str):
            texts = [texts]
        return [
            apply_caption_affixes(text)
            for text in texts
        ]

    # Scheduler and math around the number of training steps.
    # Check the PR https://github.com/huggingface/diffusers/pull/8312 for detailed explanation.
    num_warmup_steps_for_scheduler = args.lr_warmup_steps * accelerator.num_processes
    if args.max_train_steps is None:
        len_train_dataloader_after_sharding = math.ceil(len(train_dataloader) / accelerator.num_processes)
        num_update_steps_per_epoch = math.ceil(len_train_dataloader_after_sharding / args.gradient_accumulation_steps)
        num_training_steps_for_scheduler = (
            args.num_train_epochs * accelerator.num_processes * num_update_steps_per_epoch
        )
    else:
        num_training_steps_for_scheduler = args.max_train_steps * accelerator.num_processes

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps_for_scheduler,
        num_training_steps=num_training_steps_for_scheduler,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    # Prepare everything with our `accelerator`.
    transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, train_dataloader, lr_scheduler
    )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        if num_training_steps_for_scheduler != args.max_train_steps:
            logger.warning(
                f"The length of the 'train_dataloader' after 'accelerator.prepare' ({len(train_dataloader)}) does not match "
                f"the expected length ({len_train_dataloader_after_sharding}) when the learning rate scheduler was created. "
                f"This inconsistency may result in the learning rate scheduler not functioning properly."
            )
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_name = "dreambooth-flux2-klein-lora"
        args_cp = vars(args).copy()
        args_cp["text_encoder_out_layers"] = str(args_cp["text_encoder_out_layers"])
        accelerator.init_trackers(tracker_name, config=args_cp)

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the mos recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            global_step = int(path.split("-")[1])

            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch

    else:
        initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    _sigmas_cached = noise_scheduler_copy.sigmas.to(device=accelerator.device, dtype=torch.float32)
    _schedule_timesteps_cached = noise_scheduler_copy.timesteps.to(accelerator.device)

    if (
        args.run_initial_validation
        and initial_global_step == 0
        and args.validation_epochs > 0
        and (args.validation_prompt or args.final_validation_prompt or args.instance_prompt)
    ):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            logger.info("Step 0: running initial validation before any optimizer update.")
            step0_save_dir = os.path.join(args.output_dir, "lora_step_0")
            os.makedirs(step0_save_dir, exist_ok=True)
            temp_transformer = unwrap_model(transformer)
            pipeline = pipeline_class.from_pretrained(
                args.pretrained_model_name_or_path,
                transformer=temp_transformer,
                revision=args.revision,
                variant=args.variant,
                torch_dtype=weight_dtype,
            )
            try:
                log_validation(
                    pipeline=pipeline,
                    args=args,
                    accelerator=accelerator,
                    epoch=0,
                    torch_dtype=weight_dtype,
                    epoch_save_dir=step0_save_dir,
                )
            except Exception:
                logger.exception("Step 0 validation failed; continuing training.")
            finally:
                del pipeline
                free_memory()
        accelerator.wait_for_everyone()

    def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
        sigmas = _sigmas_cached.to(dtype=dtype)
        step_indices = [(_schedule_timesteps_cached == t).nonzero().item() for t in timesteps.to(accelerator.device)]
        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    for epoch in range(first_epoch, args.num_train_epochs):
        transformer.train()
        _use_guidance_embeds = unwrap_model(transformer).config.guidance_embeds
        _guidance_base = torch.full([1], args.guidance_scale, device=accelerator.device) if _use_guidance_embeds else None

        for step, batch in enumerate(train_dataloader):
            debug_batch_t0 = time.perf_counter() if args.debug_first_batch_timing and global_step == 0 and step == 0 else None
            # if step == 0 and accelerator.is_main_process:
            models_to_accumulate = [transformer]

            with accelerator.accumulate(models_to_accumulate):
                # -----------------------------------------------------------

                target_img = batch['target_img'].to(accelerator.device, weight_dtype) # (B, 3, 512, 512)

                ref_img = batch['ref_img'].to(accelerator.device, weight_dtype)       # (B, 3, 512, 512)
                use_mask_ref_image_condition = bool(getattr(args, "use_mask_ref_image_condition", True))
                mask_ref_img = batch.get('mask_ref_img') if use_mask_ref_image_condition else None
                if mask_ref_img is not None:
                    mask_ref_img = mask_ref_img.to(accelerator.device, weight_dtype)
                use_glyph_contour_ref_condition = bool(getattr(args, "use_glyph_contour_ref_condition", False))
                glyph_contour_ref_img = batch.get('glyph_contour_ref_img') if use_glyph_contour_ref_condition else None
                if glyph_contour_ref_img is not None:
                    glyph_contour_ref_img = glyph_contour_ref_img.to(accelerator.device, weight_dtype)
                ref_alpha = batch.get('ref_alpha')
                if ref_alpha is not None:
                    ref_alpha = ref_alpha.to(accelerator.device, weight_dtype)
                smooth_mask = batch['smooth_mask'].to(accelerator.device, weight_dtype) # (B, 1, 512, 512)
                target_alpha = batch.get('target_alpha', batch['smooth_mask']).to(accelerator.device, weight_dtype)
                if mask_ref_img is None and use_mask_ref_image_condition:
                    mask_ref_img = smooth_mask.repeat(1, 3, 1, 1) * 2.0 - 1.0
                B = target_img.shape[0]
                if debug_batch_t0 is not None:
                    logger.info(f"[debug timing] first batch tensors moved in {time.perf_counter() - debug_batch_t0:.3f}s")

                if args.use_sample_captions:
                    debug_text_t0 = time.perf_counter() if debug_batch_t0 is not None else None
                    sample_prompts = format_sample_prompts(batch)
                    if debug_batch_t0 is not None:
                        logger.info(f"[debug timing] first batch prompts: {sample_prompts}")
                    missing_prompts = [prompt for prompt in sample_prompts if prompt not in sample_prompt_embed_cache]
                    if missing_prompts:
                        raise KeyError(f"Missing cached text embeddings for prompt(s): {missing_prompts}")
                    prompt_embeds = torch.cat([sample_prompt_embed_cache[prompt][0] for prompt in sample_prompts], dim=0)
                    text_ids = torch.cat([sample_prompt_embed_cache[prompt][1] for prompt in sample_prompts], dim=0)
                    if debug_text_t0 is not None:
                        logger.info(f"[debug timing] first batch text cache lookup took {time.perf_counter() - debug_text_t0:.3f}s")
                else:
                    prompt_embeds = empty_prompt_embeds.repeat(B, 1, 1)
                    text_ids = empty_text_ids.repeat(B, 1, 1)

                # -----------------------------------------------------------
                # Encode latents and patchify them.
                # -----------------------------------------------------------
                with torch.no_grad():
                    debug_vae_t0 = time.perf_counter() if debug_batch_t0 is not None else None
                    with offload_models(vae, device=accelerator.device, offload=args.offload):

                        target_latents = vae.encode(target_img).latent_dist.mode()

                        ref_latents = vae.encode(ref_img).latent_dist.mode()
                        if use_mask_ref_image_condition:
                            mask_ref_latents = vae.encode(mask_ref_img).latent_dist.mode()
                        if glyph_contour_ref_img is not None:
                            glyph_contour_ref_latents = vae.encode(glyph_contour_ref_img).latent_dist.mode()

                        if args.train_alpha_branch:
                            alpha_rgb_img = target_alpha.repeat(1, 3, 1, 1) * 2.0 - 1.0
                            target_alpha_latents = vae.encode(alpha_rgb_img).latent_dist.mode()
                            if args.alpha_fusion_loss_weight > 0:
                                target_alpha_rgb_recon = vae.decode(
                                    target_alpha_latents.to(device=accelerator.device, dtype=vae.dtype),
                                    return_dict=False,
                                )[0]
                    if debug_vae_t0 is not None:
                        logger.info(f"[debug timing] first batch VAE encode took {time.perf_counter() - debug_vae_t0:.3f}s")

                # Encode latents and patchify them.
                H_latent, W_latent = target_latents.shape[2], target_latents.shape[3]
                ref_H_latent, ref_W_latent = ref_latents.shape[2], ref_latents.shape[3]
                packed_target = patchify_latents(target_latents)

                # Encode latents and patchify them.
                packed_ref = patchify_latents(ref_latents)
                if use_mask_ref_image_condition:
                    mask_ref_H_latent, mask_ref_W_latent = mask_ref_latents.shape[2], mask_ref_latents.shape[3]
                    packed_mask_ref = patchify_latents(mask_ref_latents)
                if glyph_contour_ref_img is not None:
                    glyph_contour_H_latent, glyph_contour_W_latent = glyph_contour_ref_latents.shape[2], glyph_contour_ref_latents.shape[3]
                    packed_glyph_contour_ref = patchify_latents(glyph_contour_ref_latents)

                # Encode latents and patchify them.
                packed_target = (packed_target - latents_bn_mean_3d) / latents_bn_std_3d
                packed_ref = (packed_ref - latents_bn_mean_3d) / latents_bn_std_3d
                if use_mask_ref_image_condition:
                    packed_mask_ref = (packed_mask_ref - latents_bn_mean_3d) / latents_bn_std_3d
                if glyph_contour_ref_img is not None:
                    packed_glyph_contour_ref = (packed_glyph_contour_ref - latents_bn_mean_3d) / latents_bn_std_3d
                if args.train_alpha_branch:
                    packed_target_alpha = patchify_latents(target_alpha_latents)
                    packed_target_alpha = (packed_target_alpha - latents_bn_mean_3d) / latents_bn_std_3d

                noise = torch.randn_like(packed_target)
                u = compute_density_for_timestep_sampling(
                    weighting_scheme=args.weighting_scheme, batch_size=B,
                    logit_mean=args.logit_mean, logit_std=args.logit_std, mode_scale=args.mode_scale
                )
                indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                timesteps = noise_scheduler_copy.timesteps[indices].to(accelerator.device)

                sigmas = get_sigmas(timesteps, n_dim=packed_target.ndim, dtype=packed_target.dtype)
                noisy_target_latents = (1.0 - sigmas) * packed_target + sigmas * noise

                # Generate separate latent ids for target (T=0) and reference image (T=10).
                target_ids = prepare_latent_ids(B, H_latent // 2, W_latent // 2, accelerator.device, time_idx=0)
                ref_ids = prepare_latent_ids(B, ref_H_latent // 2, ref_W_latent // 2, accelerator.device, time_idx=10)
                if use_mask_ref_image_condition:
                    mask_ref_ids = prepare_latent_ids(
                        B,
                        mask_ref_H_latent // 2,
                        mask_ref_W_latent // 2,
                        accelerator.device,
                        time_idx=20,
                    )
                    final_hidden_states = torch.cat([noisy_target_latents, packed_ref, packed_mask_ref], dim=1)
                    final_img_ids = torch.cat([target_ids, ref_ids, mask_ref_ids], dim=1)
                else:
                    final_hidden_states = torch.cat([noisy_target_latents, packed_ref], dim=1)
                    final_img_ids = torch.cat([target_ids, ref_ids], dim=1)
                if glyph_contour_ref_img is not None:
                    glyph_contour_ref_ids = prepare_latent_ids(
                        B,
                        glyph_contour_H_latent // 2,
                        glyph_contour_W_latent // 2,
                        accelerator.device,
                        time_idx=30,
                    )
                    final_hidden_states = torch.cat([final_hidden_states, packed_glyph_contour_ref], dim=1)
                    final_img_ids = torch.cat([final_img_ids, glyph_contour_ref_ids], dim=1)

                packed_font_mask = (
                    build_packed_font_condition(smooth_mask) # (B, target_tokens, 8)
                    if args.use_font_mask_adapter
                    else None
                )
                if args.train_alpha_branch:
                    alpha_noise = torch.randn_like(packed_target_alpha)
                    noisy_alpha_latents = (1.0 - sigmas) * packed_target_alpha + sigmas * alpha_noise

                guidance = _guidance_base.expand(B) if _guidance_base is not None else None

                # -----------------------------------------------------------
                # Compute training loss.
                # -----------------------------------------------------------
                model_outputs = transformer(
                    hidden_states=final_hidden_states,
                    timestep=timesteps / 1000,
                    guidance=guidance,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=final_img_ids,
                    return_dict=False,
                    **condition_kwargs(
                        font_mask=packed_font_mask,
                        return_alpha=args.train_alpha_branch,
                        alpha_hidden_states=noisy_alpha_latents if args.train_alpha_branch else None,
                    ),
                )
                if debug_batch_t0 is not None:
                    logger.info(f"[debug timing] first batch transformer forward reached at {time.perf_counter() - debug_batch_t0:.3f}s")
                model_pred = model_outputs[0]
                alpha_pred = model_outputs[1] if args.train_alpha_branch else None

                # Keep only target-image predictions; reference-image tokens are conditioning only.
                model_pred = model_pred[:, :packed_target.size(1), :]
                if args.train_alpha_branch:
                    alpha_pred = alpha_pred[:, :packed_target_alpha.size(1), :]

                # Encode latents and patchify them.
                target = noise - packed_target

                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
                rgb_loss = torch.mean((weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(B, -1), 1).mean()
                if args.train_alpha_branch:
                    alpha_target = alpha_noise - packed_target_alpha
                    alpha_loss = torch.mean(
                        (weighting.float() * (alpha_pred.float() - alpha_target.float()) ** 2).reshape(B, -1),
                        1,
                    ).mean()
                    if args.alpha_fusion_loss_weight > 0:
                        alpha_rgb_recon_01 = (target_alpha_rgb_recon.float() / 2.0 + 0.5).clamp(0, 1)
                        alpha_fusion_pred = unwrap_model(transformer).alpha_fusion_head(
                            alpha_rgb_recon_01.to(accelerator.device, weight_dtype)
                        )
                        alpha_fusion_loss = F.mse_loss(alpha_fusion_pred.float(), target_alpha.float())
                    else:
                        alpha_fusion_loss = alpha_loss.new_zeros(())
                    need_pred_alpha_image = (
                        args.alpha_composite_loss_weight > 0
                        or args.stroke_alpha_edge_loss_weight > 0
                    )
                    need_pred_rgb_image = args.stroke_rgb_hf_loss_weight > 0
                    pred_alpha_for_detail = None
                    pred_rgb_for_detail = None
                    if need_pred_alpha_image:
                        pred_alpha_x0 = noisy_alpha_latents - sigmas * alpha_pred
                        pred_alpha_x0 = pred_alpha_x0 * latents_bn_std_3d + latents_bn_mean_3d
                        pred_alpha_latents = unpatchify_latents(pred_alpha_x0, H_latent, W_latent)
                        pred_alpha_latents = pred_alpha_latents.to(device=accelerator.device, dtype=vae.dtype)
                        pred_alpha_rgb = vae.decode(pred_alpha_latents, return_dict=False)[0]
                        pred_alpha_rgb_01 = (pred_alpha_rgb.float() / 2.0 + 0.5).clamp(0, 1)
                        pred_alpha_for_detail = unwrap_model(transformer).alpha_fusion_head(
                            pred_alpha_rgb_01.to(accelerator.device, weight_dtype)
                        )
                    if args.alpha_composite_loss_weight > 0:
                        alpha_composite_loss = compute_alpha_composite_loss(
                            pred_alpha_for_detail,
                            target_alpha,
                            target_img,
                        )
                    else:
                        alpha_composite_loss = alpha_loss.new_zeros(())
                    if need_pred_rgb_image:
                        pred_rgb_x0 = noisy_target_latents - sigmas * model_pred
                        pred_rgb_x0 = pred_rgb_x0 * latents_bn_std_3d + latents_bn_mean_3d
                        pred_rgb_latents = unpatchify_latents(pred_rgb_x0, H_latent, W_latent)
                        pred_rgb_latents = pred_rgb_latents.to(device=accelerator.device, dtype=vae.dtype)
                        pred_rgb_decoded = vae.decode(pred_rgb_latents, return_dict=False)[0]
                        pred_rgb_for_detail = (pred_rgb_decoded.float() / 2.0 + 0.5).clamp(0, 1)
                    if args.stroke_alpha_edge_loss_weight > 0 or args.stroke_rgb_hf_loss_weight > 0:
                        stroke_alpha_edge_loss, stroke_rgb_hf_loss = compute_stroke_detail_losses(
                            pred_alpha_for_detail,
                            target_alpha,
                            pred_rgb_for_detail,
                            target_img,
                            edge_band_kernel=args.stroke_edge_band_kernel,
                        )
                    else:
                        stroke_alpha_edge_loss = alpha_loss.new_zeros(())
                        stroke_rgb_hf_loss = alpha_loss.new_zeros(())
                    loss = (
                        rgb_loss
                        + args.alpha_loss_weight * alpha_loss
                        + args.alpha_fusion_loss_weight * alpha_fusion_loss
                        + args.alpha_composite_loss_weight * alpha_composite_loss
                        + args.stroke_alpha_edge_loss_weight * stroke_alpha_edge_loss
                        + args.stroke_rgb_hf_loss_weight * stroke_rgb_hf_loss
                    )
                else:
                    alpha_loss = None
                    alpha_fusion_loss = None
                    alpha_composite_loss = None
                    if args.joint_rgb_alpha_canvas and args.stroke_alpha_edge_loss_weight > 0:
                        pred_joint_x0 = noisy_target_latents - sigmas * model_pred
                        pred_joint_x0 = pred_joint_x0 * latents_bn_std_3d + latents_bn_mean_3d
                        pred_joint_latents = unpatchify_latents(pred_joint_x0, H_latent, W_latent)
                        target_joint_latents = target_latents
                        stroke_alpha_edge_loss = compute_joint_alpha_latent_edge_loss(
                            pred_joint_latents,
                            target_joint_latents,
                            target_alpha,
                            edge_band_kernel=args.stroke_edge_band_kernel,
                        )
                        loss = rgb_loss + args.stroke_alpha_edge_loss_weight * stroke_alpha_edge_loss
                    else:
                        stroke_alpha_edge_loss = None
                        loss = rgb_loss
                    stroke_rgb_hf_loss = None

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    params_to_clip = transformer.parameters()
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if accelerator.is_main_process:
                    csv_path = os.path.join(args.output_dir, "loss_log.csv")

                    write_header = not os.path.exists(csv_path)
                    
                    try:
                        with open(csv_path, 'a', newline='') as f:
                            writer = csv.writer(f)
                            if write_header:
                                writer.writerow(["step", "loss"])
                            # Record the current training loss.
                            writer.writerow([global_step, loss.detach().item()])
                    except Exception as e:
                        logger.warning(f"Could not write loss log: {e}")

                if accelerator.is_main_process:
                    # Monitor font_gate_fc weights and gradients.
                    if args.debug_first_batch_timing and accelerator.sync_gradients and global_step % args.validation_epochs == 0:
                        _raw_transformer = unwrap_model(transformer)
                        if args.use_font_mask_adapter and hasattr(_raw_transformer, 'font_gate_fc'):
                            fc = _raw_transformer.font_gate_fc
                            for idx in (0, 2):
                                w = fc[idx].weight
                                g = w.grad
                                logger.info(f"font_gate_fc.{idx}.weight sum: {w.data.sum().item():.6f}")
                                if g is None:
                                    logger.info(f"font_gate_fc.{idx}.weight grad: None")
                                else:
                                    logger.info(f"font_gate_fc.{idx}.weight grad sum: {g.data.sum().item():.6f}")
                    # Save LoRA weights and run validation every validation_epochs steps.
                    if args.validation_epochs > 0 and global_step % args.validation_epochs == 0: 
                        logger.info(f"Step {global_step}: saving LoRA weights and running validation.")
                        
                        # Create output folders for images and weights.
                        step_save_dir = os.path.join(args.output_dir, f"lora_step_{global_step}")
                        step_weight_dir = os.path.join(args.output_dir, "weight", f"lora_step_{global_step}")
                        os.makedirs(step_save_dir, exist_ok=True)
                        os.makedirs(step_weight_dir, exist_ok=True)

                        # Save LoRA weights.
                        temp_transformer = unwrap_model(transformer)
                        transformer_lora_layers = get_peft_model_state_dict(temp_transformer)
                        pipeline_class.save_lora_weights(
                            save_directory=step_weight_dir,
                            transformer_lora_layers=transformer_lora_layers,
                            **_collate_lora_metadata({"transformer": temp_transformer}),
                        )

                        # Handle font_gate_fc parameters.
                        if args.use_font_mask_adapter and hasattr(temp_transformer, 'font_gate_fc') and temp_transformer.font_gate_fc is not None:
                            fg_state = temp_transformer.font_gate_fc.state_dict()
                            torch.save(fg_state, os.path.join(step_weight_dir, "font_gate_fc.bin"))
                            fg_flat = torch.cat([v.flatten() for v in fg_state.values()])
                            logger.info(f"[Step {global_step}] font_gate_fc weight: mean={fg_flat.mean().item():.6f}, std={fg_flat.std().item():.6f}, min={fg_flat.min().item():.6f}, max={fg_flat.max().item():.6f}")
                        if hasattr(temp_transformer, "alpha_proj_out"):
                            torch.save(
                                temp_transformer.alpha_proj_out.state_dict(),
                                os.path.join(step_weight_dir, "alpha_proj_out.bin"),
                            )
                        if hasattr(temp_transformer, "alpha_fusion_head"):
                            torch.save(
                                temp_transformer.alpha_fusion_head.state_dict(),
                                os.path.join(step_weight_dir, "alpha_fusion_head.bin"),
                            )

                        # Read loss log and generate a loss curve.
                        csv_path = os.path.join(args.output_dir, "loss_log.csv")
                        if os.path.exists(csv_path):
                            try:
                                import matplotlib.pyplot as plt
                                steps, losses = [], []
                                with open(csv_path, 'r') as f:
                                    reader = csv.DictReader(f)
                                    for row in reader:
                                        steps.append(int(row['step']))
                                        losses.append(float(row['loss']))
                                
                                plt.figure(figsize=(10, 5))
                                plt.plot(steps, losses, label='Raw Loss', color='lightblue', alpha=0.5)
                                
                                if len(losses) > 20:
                                    smoothed = [sum(losses[i-20:i])/20 for i in range(20, len(losses))]
                                    plt.plot(steps[20:], smoothed, label='Smoothed Loss (Window=20)', color='blue')
                                    
                                plt.xlabel('Training Steps')
                                plt.ylabel('Loss')
                                plt.title(f'Training Loss up to Step {global_step}')
                                plt.legend()
                                plt.grid(True, linestyle='--', alpha=0.6)
                                
                                loss_img_path = os.path.join(step_save_dir, f"loss_curve_step_{global_step}.png")
                                plt.savefig(loss_img_path, dpi=150, bbox_inches='tight')
                                plt.close()
                            except Exception as e:
                                logger.warning(f"Could not generate loss curve: {e}")

                        pipeline = pipeline_class.from_pretrained(
                            args.pretrained_model_name_or_path,
                            transformer=temp_transformer,
                            revision=args.revision,
                            variant=args.variant,
                            torch_dtype=weight_dtype,
                        )
                        try:
                            images = log_validation(
                                pipeline=pipeline,
                                args=args,
                                accelerator=accelerator,
                                epoch=global_step,
                                torch_dtype=weight_dtype,
                                epoch_save_dir=step_save_dir,
                            )
                        except Exception:
                            logger.exception(
                                "Step %s validation failed; continuing training because LoRA weights were already saved.",
                                global_step,
                            )
                            images = []
                        finally:
                            del pipeline
                            free_memory()
                if accelerator.is_main_process or is_fsdp:
                    if global_step % args.checkpointing_steps == 0:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(args.output_dir)
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                            # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]

                                logger.info(
                                    f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                )
                                logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)

                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")

            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            if args.train_alpha_branch and alpha_loss is not None:
                logs["alpha_loss"] = alpha_loss.detach().item()
                logs["alpha_fusion_loss"] = alpha_fusion_loss.detach().item()
                logs["alpha_composite_loss"] = alpha_composite_loss.detach().item()
                logs["stroke_rgb_hf_loss"] = stroke_rgb_hf_loss.detach().item()
            if stroke_alpha_edge_loss is not None:
                logs["stroke_alpha_edge_loss"] = stroke_alpha_edge_loss.detach().item()
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

                
    # Save the lora layers
    accelerator.wait_for_everyone()

    if is_fsdp:
        transformer = unwrap_model(transformer)
        state_dict = accelerator.get_state_dict(transformer)
    if accelerator.is_main_process:
        modules_to_save = {}
        if is_fsdp:
            if args.bnb_quantization_config_path is None:
                if args.upcast_before_saving:
                    state_dict = {
                        k: v.to(torch.float32) if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()
                    }
                else:
                    state_dict = {
                        k: v.to(weight_dtype) if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()
                    }

            transformer_lora_layers = get_peft_model_state_dict(
                transformer,
                state_dict=state_dict,
            )
            transformer_lora_layers = {
                k: v.detach().cpu().contiguous() if isinstance(v, torch.Tensor) else v
                for k, v in transformer_lora_layers.items()
            }

        else:
            transformer = unwrap_model(transformer)
            if args.bnb_quantization_config_path is None:
                if args.upcast_before_saving:
                    transformer.to(torch.float32)
                else:
                    transformer = transformer.to(weight_dtype)
            transformer_lora_layers = get_peft_model_state_dict(transformer)

        modules_to_save["transformer"] = transformer

        pipeline_class.save_lora_weights(
            save_directory=args.output_dir,
            transformer_lora_layers=transformer_lora_layers,
            **_collate_lora_metadata(modules_to_save),
        )

        # Handle font_gate_fc parameters.
        if args.use_font_mask_adapter and hasattr(transformer, 'font_gate_fc') and transformer.font_gate_fc is not None:
            torch.save(
                transformer.font_gate_fc.state_dict(),
                os.path.join(args.output_dir, "font_gate_fc.bin")
            )
        if hasattr(transformer, "alpha_proj_out"):
            torch.save(
                transformer.alpha_proj_out.state_dict(),
                os.path.join(args.output_dir, "alpha_proj_out.bin")
            )
        if hasattr(transformer, "alpha_fusion_head"):
            torch.save(
                transformer.alpha_fusion_head.state_dict(),
                os.path.join(args.output_dir, "alpha_fusion_head.bin")
            )

        images = []
        run_validation = (args.validation_prompt and args.num_validation_images > 0) or (args.final_validation_prompt)
        should_run_final_inference = not args.skip_final_inference and run_validation
        if should_run_final_inference:
            pipeline = pipeline_class.from_pretrained(
                args.pretrained_model_name_or_path,
                revision=args.revision,
                variant=args.variant,
                torch_dtype=weight_dtype,
            )
            if args.train_alpha_branch:
                initialize_alpha_branch_for_lora(pipeline.transformer, weight_dtype, "final LoRA inference load")
            # load attention processors
            # pipeline.load_lora_weights(args.output_dir)
            pipeline.load_lora_weights(args.output_dir, weight_name="pytorch_lora_weights.safetensors")

            # Handle font_gate_fc parameters.
            fg_path = os.path.join(args.output_dir, "font_gate_fc.bin")
            if args.use_font_mask_adapter and os.path.exists(fg_path) and hasattr(pipeline.transformer, 'font_gate_fc') and pipeline.transformer.font_gate_fc is not None:
                load_font_gate_fc_state(pipeline.transformer.font_gate_fc, fg_path)
                logger.info(f"font_gate_fc weights loaded from {fg_path}")
            alpha_path = os.path.join(args.output_dir, "alpha_proj_out.bin")
            if os.path.exists(alpha_path) and hasattr(pipeline.transformer, "alpha_proj_out"):
                pipeline.transformer.alpha_proj_out.load_state_dict(
                    torch.load(alpha_path, map_location="cpu", weights_only=True)
                )
                logger.info(f"alpha_proj_out weights loaded from {alpha_path}")
            alpha_fusion_path = os.path.join(args.output_dir, "alpha_fusion_head.bin")
            if os.path.exists(alpha_fusion_path) and hasattr(pipeline.transformer, "alpha_fusion_head"):
                pipeline.transformer.alpha_fusion_head.load_state_dict(
                    torch.load(alpha_fusion_path, map_location="cpu", weights_only=True)
                )
                logger.info(f"alpha_fusion_head weights loaded from {alpha_fusion_path}")

            # run inference
            images = None
            del pipeline
            free_memory()

        validation_prompt = args.validation_prompt if args.validation_prompt else args.final_validation_prompt
        quant_training = None
        if args.do_fp8_training:
            quant_training = "FP8 TorchAO"
        elif args.bnb_quantization_config_path:
            quant_training = "BitsandBytes"
        save_model_card(
            (args.hub_model_id or Path(args.output_dir).name) if not args.push_to_hub else repo_id,
            images=images,
            base_model=args.pretrained_model_name_or_path,
            instance_prompt=args.instance_prompt,
            validation_prompt=validation_prompt,
            repo_folder=args.output_dir,
            quant_training=quant_training,
        )

        if args.push_to_hub:
            upload_folder(
                repo_id=repo_id,
                folder_path=args.output_dir,
                commit_message="End of training",
                ignore_patterns=["step_*", "epoch_*"],
            )

    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)
