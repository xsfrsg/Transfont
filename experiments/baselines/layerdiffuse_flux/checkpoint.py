from pathlib import Path

import torch


def load_checkpoint(location, requested_rank):
    if not location:
        return None, requested_rank if requested_rank is not None else 16
    path = Path(location).expanduser()
    if path.is_dir():
        path = path / "trainable.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    ranks = {tensor.shape[0] for name, tensor in state.items() if name.endswith(".lora_A.glyph.weight")}
    if len(ranks) != 1:
        raise ValueError(f"Expected a single glyph LoRA rank in {path}, found {sorted(ranks)}")
    rank = ranks.pop()
    if requested_rank is not None and requested_rank != rank:
        raise ValueError(f"Checkpoint {path} has rank {rank}; requested {requested_rank}")
    print(f"[info] LayerDiffuse checkpoint: {path} (rank {rank})", flush=True)
    return state, rank


def apply_checkpoint(transformer, state):
    expected = {name for name, param in transformer.named_parameters() if param.requires_grad}
    provided = set(state)
    if expected != provided:
        raise ValueError(
            f"Incompatible LayerDiffuse weights: {len(expected - provided)} missing, "
            f"{len(provided - expected)} unexpected trainable tensors. "
            f"Examples: missing={sorted(expected - provided)[:3]}, "
            f"unexpected={sorted(provided - expected)[:3]}"
        )
    transformer.load_state_dict(state, strict=False)
    print(f"[info] Loaded all {len(state)} LayerDiffuse trainable tensors", flush=True)
