"""Low-strength BSG prompt mixing with the official Klein pipeline."""

import torch


def mix_prompt_embeddings(noedit: torch.Tensor, edit: torch.Tensor, strength: float) -> torch.Tensor:
    """Compute the BSG approximation before denoising at guidance_scale=1."""
    return noedit + float(strength) * (edit - noedit)
