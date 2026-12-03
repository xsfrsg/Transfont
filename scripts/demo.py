#!/usr/bin/env python3
"""Gradio demo wrapper for TransFont AAAI core.

The app shells out to the existing inference scripts so the public demo follows
exactly the same code path as command-line inference. Runtime artifacts are
written under outputs/gradio by default.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = Path(os.environ.get("TRANSFONT_RUN_ROOT", PROJECT_ROOT / "outputs")).resolve()
GRADIO_ROOT = RUN_ROOT / "gradio"
GRADIO_TMP = GRADIO_ROOT / "tmp"
GRADIO_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(GRADIO_TMP))
os.environ.setdefault("TEMP", str(GRADIO_TMP))
os.environ.setdefault("TMP", str(GRADIO_TMP))
os.environ.setdefault("GRADIO_TEMP_DIR", str(GRADIO_TMP))
os.environ.setdefault("GRADIO_CACHE_DIR", str(GRADIO_TMP))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("GRADIO_SHARE", "False")
import gradio as gr
from PIL import Image

BASE_MODEL_PATH = os.environ.get("BASE_MODEL_PATH", "")

STYLIZE_PRESETS = {
    material: {
        "material": material,
        "ref": PROJECT_ROOT / "data/references" / f"{material}.png",
        "ckpt": PROJECT_ROOT / "weights/transfont" / material,
    }
    for material in ("water", "bubble", "flame", "smoke", "glass", "acid_glass", "ice", "tape", "ribbon", "plastic")
}
STYLIZE_PRESETS["flame"]["ref"] = PROJECT_ROOT / "examples/references/flame.png"

BSG_PRESETS = {
    material: {
        "material": material,
        "ref": PROJECT_ROOT / "data/bsg_references" / f"{material}.png",
        "ckpt": PROJECT_ROOT / "weights/bsg" / material,
    }
    for material in ("water", "flame", "smoke")
}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

COMPACT_CSS = """
.gradio-container {max-width: 100% !important; padding-top: 10px !important;}
#title h1 {font-size: 24px !important; margin: 0 0 4px 0 !important;}
#title p {font-size: 13px !important; margin: 0 !important;}
.compact-card {padding: 8px !important;}
.mask-box, .ref-box {height: 300px !important; min-height: 300px !important;}
.preview-box {height: 430px !important; min-height: 430px !important;}
.mask-box img, .ref-box img, .preview-box img {object-fit: contain !important; max-height: 100% !important;}
.compact-gallery {height: 210px !important; min-height: 210px !important;}
textarea, input {font-size: 12px !important;}
footer {display: none !important;}
"""


def _safe_stamp(prefix: str) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = GRADIO_ROOT / f"{prefix}_{stamp}_{int(time.time() * 1000) % 1000:03d}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def _save_upload(image, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if image is None:
        raise gr.Error("Please upload an input mask image.")
    if isinstance(image, str):
        shutil.copy2(image, out_path)
    else:
        Image.fromarray(image).save(out_path)
    return out_path


def _copy_optional_upload(image, fallback: Path, out_path: Path) -> Path:
    if image is None:
        return fallback
    return _save_upload(image, out_path)


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def _images_under(path: Path, limit: int = 24) -> list[str]:
    if not path.exists():
        return []
    files = [p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
    files.sort(key=lambda p: (p.parent.as_posix(), p.name))
    return [str(p) for p in files[:limit]]


def _run_shell(script: str, env: dict[str, str], timeout_sec: int = 900) -> str:
    child_env = {**os.environ, "TRANSFONT_PYTHON": sys.executable}
    child_env.update({key: str(value) for key, value in env.items() if value is not None and value != ""})
    proc = subprocess.run(
        ["sh", str(PROJECT_ROOT / script)],
        cwd=PROJECT_ROOT,
        env=child_env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        raise gr.Error(proc.stdout[-4000:])
    return proc.stdout


def _validate_lora(path: Path) -> None:
    if not path.exists():
        raise gr.Error(f"Checkpoint path does not exist: {path}")
    if not path.is_file() and not (path / "pytorch_lora_weights.safetensors").is_file():
        raise gr.Error(f"Missing pytorch_lora_weights.safetensors under: {path}")


def run_transfont(material_name, mask_image, ref_image, checkpoint_override, steps, guidance, seed, ref_guide_mode):
    preset = STYLIZE_PRESETS[material_name]
    session = _safe_stamp(f"transfont_{material_name}")
    mask_dir = session / "mask"
    mask_path = _save_upload(mask_image, mask_dir / "upload_mask.png")
    ref_path = _copy_optional_upload(ref_image, preset["ref"], session / "ref" / "upload_ref.png")
    ckpt = Path(checkpoint_override.strip()) if checkpoint_override and checkpoint_override.strip() else preset["ckpt"]
    _validate_lora(ckpt)

    out_dir = session / "output"
    log = _run_shell(
        "scripts/infer.sh",
        {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "BASE_MODEL_PATH": BASE_MODEL_PATH,
            "FLUX_VARIANT": "transfont",
            "MATERIAL_TYPE": preset["material"],
            "REF_PATH": str(ref_path),
            "CHECKPOINT_DIR": str(ckpt),
            "MASK_PATH": str(mask_path),
            "MASK_DIR": str(mask_dir),
            "LIMIT": "1",
            "STEPS": str(int(steps)),
            "GUIDANCE_SCALE": str(guidance),
            "SEED": str(int(seed)),
            "REF_GUIDE_MODE": ref_guide_mode,
            "OUTPUT_DIR": str(out_dir),
        },
    )
    gallery = _images_under(out_dir / "rgba_png") or _images_under(out_dir)
    preview = _first_existing([out_dir / "comparison_grid" / "upload_mask_comparison.png", *[Path(p) for p in gallery]])
    return str(preview) if preview else None, gallery, log[-3000:], str(out_dir)


def _scale_token(scale: float) -> str:
    return f"{float(scale):.3f}".replace(".", "p")


def _pick_bsg_mask(output_dir: Path, scale: float) -> Path:
    token = _scale_token(scale)
    candidates = []
    candidates.extend(sorted((output_dir / "composite_cfg").glob(f"*cfg{token}*.png")))
    if scale <= 1:
        candidates.extend(sorted((output_dir / "noedit_to_edit_mix").glob(f"*mix{token}.png")))
    candidates.extend(sorted((output_dir / "empty_to_edit_cfg").glob(f"*cfg{token}.png")))
    if candidates:
        return candidates[0]
    fallback_dirs = [output_dir / "composite_cfg", output_dir / "noedit_to_edit_mix", output_dir / "empty_to_edit_cfg"]
    for folder in fallback_dirs:
        files = sorted(folder.glob("*.png"))
        if files:
            return files[-1]
    raise gr.Error(f"BSG finished, but no generated mask was found under: {output_dir}")


def run_bsg(material_name, mask_image, ref_image, checkpoint_override, dataset_override, scales, steps, seed, run_empty_to_edit):
    preset = BSG_PRESETS[material_name]
    session = _safe_stamp(f"bsg_{material_name}")
    mask_dir = session / "mask"
    mask_path = _save_upload(mask_image, mask_dir / "upload_mask.png")
    ref_path = _copy_optional_upload(ref_image, preset["ref"], session / "ref" / "upload_ref.png")
    ckpt = Path(checkpoint_override.strip()) if checkpoint_override and checkpoint_override.strip() else preset["ckpt"]
    dataset = (dataset_override or "").strip()
    _validate_lora(ckpt)
    if dataset and not Path(dataset).is_dir():
        raise gr.Error(f"Dataset path does not exist: {dataset}")

    out_dir = session / "output"
    log = _run_shell(
        "scripts/infer.sh",
        {
            "FLUX_VARIANT": "bsg",
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "BASE_MODEL_PATH": BASE_MODEL_PATH,
            "MATERIAL_TYPE": preset["material"],
            "DATASET_NAME": str(dataset),
            "REF_PATH": str(ref_path),
            "CHECKPOINT_DIR": str(ckpt),
            "MASK_PATH": str(mask_path),
            "MASK_DIR": str(mask_dir),
            "LIMIT": "1",
            "STEPS": str(int(steps)),
            "CFG_SCALES": scales,
            "SEED": str(int(seed)),
            "RUN_EMPTY_TO_EDIT": "1" if run_empty_to_edit else "0",
            "RUN_COMPOSITE_CFG": "1",
            "OUTPUT_DIR": str(out_dir),
        },
    )
    gallery = _images_under(out_dir)
    preview = Path(gallery[0]) if gallery else None
    return str(preview) if preview else None, gallery, log[-3000:], str(out_dir)


def run_full_pipeline(
    bsg_material,
    rgba_material,
    mask_image,
    bsg_ref_image,
    rgba_ref_image,
    bsg_checkpoint_override,
    rgba_checkpoint_override,
    bsg_dataset_override,
    bsg_strength,
    bsg_steps,
    rgba_steps,
    guidance,
    seed,
):
    bsg_preset = BSG_PRESETS[bsg_material]
    rgba_preset = STYLIZE_PRESETS[rgba_material]
    session = _safe_stamp(f"full_{bsg_material}_to_{rgba_material}")
    mask_dir = session / "input_mask"
    input_mask_path = _save_upload(mask_image, mask_dir / "upload_mask.png")

    bsg_ref_path = _copy_optional_upload(bsg_ref_image, bsg_preset["ref"], session / "bsg_ref" / "upload_ref.png")
    rgba_ref_path = _copy_optional_upload(rgba_ref_image, rgba_preset["ref"], session / "rgba_ref" / "upload_ref.png")
    bsg_ckpt = Path(bsg_checkpoint_override.strip()) if bsg_checkpoint_override and bsg_checkpoint_override.strip() else bsg_preset["ckpt"]
    rgba_ckpt = Path(rgba_checkpoint_override.strip()) if rgba_checkpoint_override and rgba_checkpoint_override.strip() else rgba_preset["ckpt"]
    bsg_dataset = (bsg_dataset_override or "").strip()
    _validate_lora(bsg_ckpt)
    _validate_lora(rgba_ckpt)
    if bsg_dataset and not Path(bsg_dataset).is_dir():
        raise gr.Error(f"BSG dataset path does not exist: {bsg_dataset}")

    bsg_out = session / "01_bsg_mask"
    scale_text = str(float(bsg_strength)).rstrip("0").rstrip(".")
    bsg_log = _run_shell(
        "scripts/infer.sh",
        {
            "FLUX_VARIANT": "bsg",
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "BASE_MODEL_PATH": BASE_MODEL_PATH,
            "MATERIAL_TYPE": bsg_preset["material"],
            "DATASET_NAME": str(bsg_dataset),
            "REF_PATH": str(bsg_ref_path),
            "CHECKPOINT_DIR": str(bsg_ckpt),
            "MASK_PATH": str(input_mask_path),
            "MASK_DIR": str(mask_dir),
            "LIMIT": "1",
            "STEPS": str(int(bsg_steps)),
            "CFG_SCALES": scale_text,
            "SEED": str(int(seed)),
            "RUN_EMPTY_TO_EDIT": "1" if float(bsg_strength) >= 1 else "0",
            "RUN_COMPOSITE_CFG": "1",
            "OUTPUT_DIR": str(bsg_out),
        },
    )
    stylized_mask = _pick_bsg_mask(bsg_out, float(bsg_strength))

    rgba_out = session / "02_transfont_rgba"
    rgba_log = _run_shell(
        "scripts/infer.sh",
        {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "BASE_MODEL_PATH": BASE_MODEL_PATH,
            "FLUX_VARIANT": "transfont",
            "MATERIAL_TYPE": rgba_preset["material"],
            "REF_PATH": str(rgba_ref_path),
            "CHECKPOINT_DIR": str(rgba_ckpt),
            "MASK_PATH": str(stylized_mask),
            "MASK_DIR": str(stylized_mask.parent),
            "LIMIT": "1",
            "STEPS": str(int(rgba_steps)),
            "GUIDANCE_SCALE": str(guidance),
            "SEED": str(int(seed)),
            "REF_GUIDE_MODE": "full",
            "OUTPUT_DIR": str(rgba_out),
        },
    )
    rgba_gallery = _images_under(rgba_out / "rgba_png") or _images_under(rgba_out)
    rgba_preview = _first_existing([rgba_out / "comparison_grid" / f"{stylized_mask.stem}_comparison.png", *[Path(x) for x in rgba_gallery]])
    bsg_gallery = _images_under(bsg_out / "comparison_grid", limit=8) + [str(stylized_mask)]
    log = "[BSG selected mask]\n" + str(stylized_mask) + "\n\n[BSG log tail]\n" + bsg_log[-1800:] + "\n\n[RGBA log tail]\n" + rgba_log[-1800:]
    return str(rgba_preview) if rgba_preview else None, str(stylized_mask), rgba_gallery, bsg_gallery, log, str(session)


def build_demo():
    with gr.Blocks(title="TransFont AAAI Demo") as demo:
        gr.Markdown("# TransFont Demo\nSingle-reference transparent glyph generation and Boundary Stylization Guidance.", elem_id="title")
        with gr.Tab("Transparent RGBA Glyph"):
            with gr.Row():
                with gr.Column(scale=1):
                    mat = gr.Dropdown(list(STYLIZE_PRESETS), value="glass", label="Material", container=False)
                    mask = gr.Image(label="Glyph Mask", image_mode="L", type="numpy", height=300, elem_classes=["mask-box"])
                    ref = gr.Image(label="RGBA Material Reference", image_mode="RGBA", type="numpy", height=160, elem_classes=["ref-box"])
                    with gr.Accordion("Advanced", open=False):
                        ckpt = gr.Textbox(label="Checkpoint Override", placeholder="leave empty to use preset")
                        with gr.Row():
                            steps = gr.Slider(1, 40, value=8, step=1, label="Steps")
                            guidance = gr.Slider(0, 8, value=3.5, step=0.1, label="Guidance")
                        with gr.Row():
                            seed = gr.Number(value=42, precision=0, label="Seed")
                            guide_mode = gr.Dropdown(["full", "no_green"], value="full", label="Reference Guide")
                    btn = gr.Button("Run TransFont", variant="primary")
                with gr.Column(scale=2):
                    preview = gr.Image(label="Preview", height=430, elem_classes=["preview-box"])
                    gallery = gr.Gallery(label="Outputs", columns=5, height=210, elem_classes=["compact-gallery"])
                    with gr.Accordion("Run details", open=False):
                        out_path = gr.Textbox(label="Output Directory")
                        log = gr.Textbox(label="Log Tail", lines=6)
            btn.click(run_transfont, [mat, mask, ref, ckpt, steps, guidance, seed, guide_mode], [preview, gallery, log, out_path])
    
        with gr.Tab("Full Pipeline"):
            with gr.Row():
                with gr.Column(scale=1):
                    full_bsg_mat = gr.Dropdown(list(BSG_PRESETS), value="flame", label="BSG Boundary Style", container=False)
                    full_rgba_mat = gr.Dropdown(list(STYLIZE_PRESETS), value="glass", label="RGBA Material", container=False)
                    full_mask = gr.Image(label="Glyph Mask", image_mode="L", type="numpy", height=260, elem_classes=["mask-box"])
                    full_btn = gr.Button("Run Full Pipeline", variant="primary")
                    with gr.Accordion("References", open=False):
                        full_bsg_ref = gr.Image(label="Boundary Reference", image_mode="RGBA", type="numpy", height=130, elem_classes=["ref-box"])
                        full_rgba_ref = gr.Image(label="RGBA Material Reference", image_mode="RGBA", type="numpy", height=130, elem_classes=["ref-box"])
                    with gr.Accordion("Advanced", open=False):
                        with gr.Row():
                            full_strength = gr.Slider(0, 4, value=0.65, step=0.05, label="BSG Strength")
                            full_guidance = gr.Slider(0, 8, value=3.5, step=0.1, label="RGBA Guidance")
                        with gr.Row():
                            full_bsg_steps = gr.Slider(1, 40, value=8, step=1, label="BSG Steps")
                            full_rgba_steps = gr.Slider(1, 40, value=8, step=1, label="RGBA Steps")
                            full_seed = gr.Number(value=42, precision=0, label="Seed")
                        full_bsg_ckpt = gr.Textbox(label="BSG Checkpoint Override", placeholder="leave empty to use preset")
                        full_rgba_ckpt = gr.Textbox(label="RGBA Checkpoint Override", placeholder="leave empty to use preset")
                        full_bsg_data = gr.Textbox(label="BSG Dataset Override", placeholder="leave empty to use preset")
                with gr.Column(scale=2):
                    full_preview = gr.Image(label="Final RGBA Result", height=410, elem_classes=["preview-box"])
                    with gr.Row():
                        full_mid_mask = gr.Image(label="BSG Output Mask", height=210, elem_classes=["mask-box"])
                        full_bsg_gallery = gr.Gallery(label="BSG Outputs", columns=3, height=210, elem_classes=["compact-gallery"])
                    full_gallery = gr.Gallery(label="RGBA Outputs", columns=5, height=190, elem_classes=["compact-gallery"])
                    with gr.Accordion("Run details", open=False):
                        full_out_path = gr.Textbox(label="Output Directory")
                        full_log = gr.Textbox(label="Log Tail", lines=8)
            full_btn.click(
                run_full_pipeline,
                [full_bsg_mat, full_rgba_mat, full_mask, full_bsg_ref, full_rgba_ref, full_bsg_ckpt, full_rgba_ckpt, full_bsg_data, full_strength, full_bsg_steps, full_rgba_steps, full_guidance, full_seed],
                [full_preview, full_mid_mask, full_gallery, full_bsg_gallery, full_log, full_out_path],
            )

        with gr.Tab("BSG Mask Preprocess"):
            with gr.Row():
                with gr.Column(scale=1):
                    bmat = gr.Dropdown(list(BSG_PRESETS), value="water", label="Material", container=False)
                    bmask = gr.Image(label="Glyph Mask", image_mode="L", type="numpy", height=300, elem_classes=["mask-box"])
                    bref = gr.Image(label="Boundary Reference", image_mode="RGBA", type="numpy", height=160, elem_classes=["ref-box"])
                    with gr.Accordion("Advanced", open=False):
                        bckpt = gr.Textbox(label="Checkpoint Override", placeholder="leave empty to use preset")
                        bdata = gr.Textbox(label="Dataset Override", placeholder="optional dataset directory")
                        scales = gr.Textbox(value="0,0.25,0.5,0.75,1,2,4", label="CFG Scales")
                        with gr.Row():
                            bsteps = gr.Slider(1, 40, value=8, step=1, label="Steps")
                            bseed = gr.Number(value=42, precision=0, label="Seed")
                        empty_to_edit = gr.Checkbox(value=False, label="Also Run Empty Prompt To Edit Prompt")
                    bbtn = gr.Button("Run BSG", variant="primary")
                with gr.Column(scale=2):
                    bpreview = gr.Image(label="Preview", height=430, elem_classes=["preview-box"])
                    bgallery = gr.Gallery(label="CFG Sweep Outputs", columns=5, height=210, elem_classes=["compact-gallery"])
                    with gr.Accordion("Run details", open=False):
                        bout_path = gr.Textbox(label="Output Directory")
                        blog = gr.Textbox(label="Log Tail", lines=6)
            bbtn.click(run_bsg, [bmat, bmask, bref, bckpt, bdata, scales, bsteps, bseed, empty_to_edit], [bpreview, bgallery, blog, bout_path])
    return demo


if __name__ == "__main__":
    GRADIO_ROOT.mkdir(parents=True, exist_ok=True)
    demo = build_demo()
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")), allowed_paths=[str(GRADIO_ROOT)], css=COMPACT_CSS)
