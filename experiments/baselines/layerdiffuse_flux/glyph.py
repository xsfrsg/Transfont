"""Shared training and rendering for the LayerDiffuse glyph adapter."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

import os

ROOT = Path(os.environ.get("LAYERDIFFUSE_ROOT", "."))
sys.path.insert(0, str(Path(os.environ.get("LAYERDIFFUSE_REPO", str(ROOT / "repo"))).resolve()))

from diffusers import FluxPipeline  # noqa: E402
from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel  # noqa: E402
from checkpoint import load_checkpoint, apply_checkpoint
from peft import LoraConfig  # noqa: E402
from lib_layerdiffuse.vae import TransparentVAE, pad_rgb  # noqa: E402

CKPT = Path(os.environ.get("LAYERDIFFUSE_MODEL_DIR", str(ROOT / "models/FLUX.1-dev")))
LORA_T = Path(os.environ.get("LAYERDIFFUSE_TRANSPARENCY_LORA", str(ROOT / "models/layerdiffuse/layerlora.safetensors")))
TVAE = Path(os.environ.get("LAYERDIFFUSE_TRANSPARENT_VAE", str(ROOT / "models/layerdiffuse/TransparentVAE.pth")))

VAE_FACTOR = 8
PATCH = 2


def patch_x_embedder(transformer: FluxTransformer2DModel) -> nn.Linear:
    old = transformer.x_embedder
    in_f, out_f = old.in_features, old.out_features
    new = nn.Linear(in_f * 2, out_f, bias=True).to(old.weight.device, old.weight.dtype)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :in_f] = old.weight
        if old.bias is not None:
            new.bias.copy_(old.bias)
    transformer.x_embedder = new
    return new


def pack(lat: torch.Tensor) -> torch.Tensor:
    b, c, h, w = lat.shape
    lat = lat.view(b, c, h // PATCH, PATCH, w // PATCH, PATCH)
    return lat.permute(0, 2, 4, 1, 3, 5).reshape(b, (h // PATCH) * (w // PATCH), c * PATCH * PATCH)


def unpack(lat: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b, seq, ch = lat.shape
    c = ch // (PATCH * PATCH)
    lat = lat.view(b, h // PATCH, w // PATCH, c, PATCH, PATCH)
    return lat.permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)


def img_ids_for(h: int, w: int, dev, dtype) -> torch.Tensor:
    ids = torch.zeros((h // PATCH) * (w // PATCH), 3, device=dev, dtype=dtype)
    ids[:, 1] = torch.repeat_interleave(torch.arange(h // PATCH, device=dev, dtype=dtype), w // PATCH)
    ids[:, 2] = torch.tile(torch.arange(w // PATCH, device=dev, dtype=dtype), (h // PATCH,))
    return ids


# ---------------------------------------------------------------- validation
def mask_to_latent(trans_vae, mask_path: Path, size: int, dev):
    g = Image.open(mask_path).convert("L").resize((size, size), Image.LANCZOS)
    rgba = Image.merge("RGBA", (g, g, g, g))
    t = transforms.ToTensor()(rgba).unsqueeze(0)
    feed = t.clone()
    feed[:, :3] = feed[:, :3] * 2.0 - 1.0
    alpha = t[:, 3:4]
    premult = feed[:, :3] * alpha
    padding = [x for x in t.movedim(1, -1).float().cpu().numpy()]
    padded = torch.from_numpy(np.stack([pad_rgb(x) for x in padding], 0)).float().movedim(-1, 1)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lat = trans_vae.encode(feed.to(dev), premult.to(dev), padded.to(dev), use_offset=True)
    return lat.to(torch.bfloat16)


@torch.no_grad()
def validate(tr, trans_vae, pipe, pe, pooled, text_ids, masks, out_dir: Path,
             size: int, steps: int, seed: int, guidance: float, mu):
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    lat_h = lat_w = size // VAE_FACTOR
    img_ids = img_ids_for(lat_h, lat_w, dev, torch.bfloat16).unsqueeze(0)
    gd = torch.tensor([guidance], device=dev, dtype=torch.bfloat16)
    tr.eval()
    for mp in masks:
        zm = mask_to_latent(trans_vae, mp, size, dev)
        packed_mask = pack(zm)
        if mu is not None:
            sigmas = np.linspace(1.0, 1.0 / steps, steps)
            pipe.scheduler.set_timesteps(num_inference_steps=steps, device=dev, sigmas=sigmas, mu=mu)
        else:
            pipe.scheduler.set_timesteps(steps, device=dev)
        gen = torch.Generator(dev).manual_seed(seed)
        lat = torch.randn(1, 16, lat_h, lat_w, device=dev, dtype=torch.bfloat16, generator=gen)
        lp = pack(lat)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for t in pipe.scheduler.timesteps:
                hidden = torch.cat([lp, packed_mask], dim=-1)
                pred = tr(hidden_states=hidden, timestep=(t / 1000).expand(1), guidance=gd,
                          pooled_projections=pooled, encoder_hidden_states=pe,
                          txt_ids=text_ids, img_ids=img_ids, return_dict=False)[0]
                lp = pipe.scheduler.step(pred[:, :, :64], t, lp, return_dict=False)[0]
            lat = unpack(lp, lat_h, lat_w)
            lat = (lat / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
            _o, x = trans_vae.decode(lat)
        arr = (x.clamp(0, 1).permute(0, 2, 3, 1) * 255).float().cpu().numpy().astype(np.uint8)[0]
        Image.fromarray(arr).save(out_dir / (mp.stem + ".png"))
    tr.train()


def run(args, prompt):
    checkpoint, args.rank = load_checkpoint(args.init_from, args.rank)

    dev = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    if not args.infer_only:
        with np.load(args.latents) as latents:
            zmask = torch.from_numpy(latents["zmask"]).float()
            ztgt = torch.from_numpy(latents["ztgt"]).float()
        print("latents:", zmask.shape, flush=True)

    print("loading FluxPipeline ...", flush=True)
    pipe = FluxPipeline.from_pretrained(str(CKPT), torch_dtype=torch.bfloat16)
    pipe.text_encoder.to(dev)
    pipe.text_encoder_2.to(dev)
    with torch.no_grad():
        pe, pooled, text_ids = pipe.encode_prompt(
            prompt=prompt, prompt_2=None, device=dev, num_images_per_prompt=1, max_sequence_length=512
        )
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    torch.cuda.empty_cache()
    pipe.transformer.to(dev)
    pipe.load_lora_weights(str(LORA_T), weight_name="layerlora.safetensors")
    pipe.fuse_lora()
    pipe.unload_lora_weights()
    tr = pipe.transformer
    for p in tr.parameters():
        p.requires_grad_(False)
    print("fused layerlora", flush=True)

    # TransparentVAE（验证用）
    trans_vae = None
    if not args.no_val:
        trans_vae = TransparentVAE(pipe.vae, pipe.vae.dtype)
        trans_vae.load_state_dict(torch.load(str(TVAE)), strict=False)
        trans_vae.to(dev).eval()
        try:
            from diffusers.pipelines.flux.pipeline_flux import compute_empirical_mu
            seq = (args.size // 16) * (args.size // 16)
            val_mu = compute_empirical_mu(image_seq_len=seq, num_steps=args.val_steps)
        except Exception:
            val_mu = None
            pipe.scheduler.register_to_config(use_dynamic_shifting=False)
        if args.all_masks:
            val_masks = sorted(Path(args.val_masks).glob("*.png"))
        else:
            val_masks = []
            for k in [s.strip() for s in args.val_keys.split(",") if s.strip()]:
                hits = sorted(Path(args.val_masks).glob(k + "*.png"))
                if hits:
                    val_masks.append(hits[0])
        print("validation masks:", [m.stem for m in val_masks],
              "mu=%s" % ("%.3f" % val_mu if val_mu is not None else "none(dynamic off)"), flush=True)

    xe = patch_x_embedder(tr)
    print("x_embedder in_features: %d" % xe.in_features, flush=True)

    cfg = LoraConfig(r=args.rank, lora_alpha=args.rank,
                     target_modules=["to_q", "to_k", "to_v", "to_out.0"],
                     lora_dropout=0.05, bias="none")
    tr.add_adapter(cfg, adapter_name="glyph")
    for n, p in tr.named_parameters():
        if "lora" in n.lower() and "glyph" in n.lower():
            p.requires_grad_(True)
    xe.weight.requires_grad_(True)
    if xe.bias is not None:
        xe.bias.requires_grad_(True)

    trainable = [p for p in tr.parameters() if p.requires_grad]
    print("trainable params: %.2fM" % (sum(p.numel() for p in trainable) / 1e6), flush=True)

    if checkpoint is not None:
        apply_checkpoint(tr, checkpoint)

    lat_h = lat_w = args.size // VAE_FACTOR
    img_ids = img_ids_for(lat_h, lat_w, dev, torch.bfloat16).unsqueeze(0)
    guidance = torch.tensor([3.5], device=dev, dtype=torch.bfloat16)

    if args.infer_only:
        if args.no_val or not val_masks:
            raise ValueError("--infer_only requires validation enabled and at least one --val_key")
        infer_dir = out / "val" / ("step_%d" % args.start_step)
        validate(tr, trans_vae, pipe, pe, pooled, text_ids, val_masks,
                 infer_dir, args.size, args.val_steps, args.val_seed,
                 args.val_guidance, val_mu)
        print("inferred %d glyphs to %s" % (len(val_masks), infer_dir), flush=True)
        return

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)

    N = zmask.shape[0]
    steps = args.smoke if args.smoke else args.steps
    base = args.start_step
    log = out / "loss_log.csv"
    if not log.exists():
        log.write_text("step,loss\n", encoding="utf-8")
    t_start = time.time()
    loss_acc = 0.0
    tr.train()

    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (args.batch,))
        x0 = ztgt[idx].to(dev, torch.bfloat16)
        zm = zmask[idx].to(dev, torch.bfloat16)

        t = torch.rand(args.batch, device=dev, dtype=torch.bfloat16)
        noise = torch.randn_like(x0)
        xt = (1 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * noise
        v_target = noise - x0

        packed = pack(torch.cat([xt, zm], dim=1)).to(torch.bfloat16)
        ids = img_ids.repeat(args.batch, 1, 1)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = tr(hidden_states=packed, timestep=t, guidance=guidance.repeat(args.batch),
                      pooled_projections=pooled, encoder_hidden_states=pe,
                      txt_ids=text_ids, img_ids=ids, return_dict=False)[0]
            loss = torch.nn.functional.mse_loss(pred[:, :, :64].float(), pack(v_target).float())

        (loss / args.accum).backward()
        loss_acc += loss.item()

        if step % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        if step % 10 == 0 or step == 1:
            avg = loss_acc / 10 if step % 10 == 0 else loss.item()
            if step % 10 == 0:
                loss_acc = 0.0
            print("step %4d  loss %.5f  %.1fs" % (base + step, avg, time.time() - t_start), flush=True)
            with log.open("a", encoding="utf-8") as f:
                f.write("%d,%.6f\n" % (base + step, avg))

        if step % args.save_every == 0 or step == steps:
            gstep = base + step
            sd = out / ("step_%d" % gstep)
            sd.mkdir(parents=True, exist_ok=True)
            st = {n: p.detach().cpu() for n, p in tr.named_parameters() if p.requires_grad}
            torch.save(st, sd / "trainable.pt")
            print("  saved %s (%d tensors)" % (sd, len(st)), flush=True)

            if trans_vae is not None and val_masks:
                t_v = time.time()
                validate(tr, trans_vae, pipe, pe, pooled, text_ids, val_masks,
                         out / "val" / ("step_%d" % gstep), args.size, args.val_steps,
                         args.val_seed, args.val_guidance, val_mu)
                print("  validated %d chars in %.1fs" % (len(val_masks), time.time() - t_v), flush=True)

    print("done in %.1f min" % ((time.time() - t_start) / 60), flush=True)
