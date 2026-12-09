"""Use the official Diffusers FLUX.2 Klein model for TransFont and BSG."""

from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel


def flux_classes():
    return Flux2KleinPipeline, Flux2Transformer2DModel


def load_pipeline(model_path, dtype):
    return Flux2KleinPipeline.from_pretrained(model_path, torch_dtype=dtype)
