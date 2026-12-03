"""Resolve native Klein and the legacy ablation backend."""

import math

import torch
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel


def flux_classes(extended=False):
    if extended:
        from extensions.pipeline_flux2_klein import Flux2KleinPipeline as ExtendedPipeline
        from extensions.transformer_flux2 import Flux2Transformer2DModel as ExtendedTransformer

        return ExtendedPipeline, ExtendedTransformer
    return Flux2KleinPipeline, Flux2Transformer2DModel


def load_pipeline(model_path, dtype, extended=False):
    pipeline_class, transformer_class = flux_classes(extended)
    if not extended:
        return pipeline_class.from_pretrained(model_path, torch_dtype=dtype)

    transformer = transformer_class.from_pretrained(model_path, subfolder="transformer", torch_dtype=dtype)
    materialize_meta_parameters(transformer, dtype)
    transformer.initialize_alpha_branch_from_rgb()
    return pipeline_class.from_pretrained(model_path, transformer=transformer, torch_dtype=dtype)


def condition_kwargs(font_mask=None, return_alpha=False, alpha_hidden_states=None):
    """Pass extension-only arguments when the caller actually enables them."""
    kwargs = {}
    if font_mask is not None:
        kwargs["font_mask"] = font_mask
    if return_alpha:
        kwargs["return_alpha"] = True
    if alpha_hidden_states is not None:
        kwargs["alpha_hidden_states"] = alpha_hidden_states
    return kwargs


def materialize_meta_parameters(module: torch.nn.Module, dtype: torch.dtype) -> None:
    for name, param in list(module.named_parameters()):
        if not getattr(param, "is_meta", False):
            continue
        parent = module
        parts = name.split(".")
        for part in parts[:-1]:
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
        param_name = parts[-1]
        linear_idx = parts[-2] if len(parts) >= 2 else ""
        new_tensor = torch.empty(param.shape, dtype=dtype, device="cpu")
        if "font_gate_fc" in name and param_name == "weight" and linear_idx == "0":
            torch.nn.init.kaiming_uniform_(new_tensor, a=math.sqrt(5))
        elif name == "alpha_fusion_head.weight":
            torch.nn.init.constant_(new_tensor, 1.0 / 3.0)
        else:
            torch.nn.init.zeros_(new_tensor)
        setattr(parent, param_name, torch.nn.Parameter(new_tensor, requires_grad=param.requires_grad))
        print(f"[info] Initialized missing base parameter: {name}")
