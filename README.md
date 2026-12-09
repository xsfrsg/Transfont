<div align="center">

<h1>TransFont</h1>
<h3>Learning Transparent Typography from a Single Example with Controllable Boundary Stylization</h3>

Wuyang Luo<sup>1,2,*</sup>, Yiwei Qu<sup>1</sup>, Su Yang<sup>3</sup>

<sup>1</sup> Dalian University of Technology<br>
<sup>2</sup> State Key Laboratory of Integrated Services Networks, Xidian University<br>
<sup>3</sup> Shanghai Key Laboratory of Intelligent Information Processing, Fudan University<br>
<sup>*</sup> Corresponding author

<strong>AAAI 2027</strong>

[![Paper](https://img.shields.io/badge/Paper-OpenReview-red)](https://openreview.net/forum?id=cZcV7ypD4V)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://transfont.github.io/)

</div>

## Overview

![Figure 1 from the TransFont paper showing transparent typography generation and controllable boundary stylization](assets/teaser.jpg)

TransFont generates transparent glyphs from an RGBA material exemplar and a target glyph mask. The Data Engine makes pseudo-glyph training samples from a single exemplar. A FLUX.2 Klein LoRA generates RGB and alpha together in a side-by-side canvas, which is split into a transparent PNG after decoding. For materials with adjustable boundaries, Boundary Stylization Guidance (BSG) can reshape the glyph mask before RGBA generation.

![TransFont workflow from the material exemplar to joint RGB and alpha generation](assets/framework.png)

## Getting Started

### 1. Install

Use Python 3.10 or later and an NVIDIA GPU. Install [PyTorch and TorchVision](https://pytorch.org/get-started/locally/) for your CUDA environment first.

```bash
git clone https://github.com/xsfrsg/Transfont.git
cd Transfont
python -m pip install -r requirements.txt
```

### 2. Configure weights

Download the complete FLUX.2 Klein Base 4B Diffusers model. Accept the model terms and sign in to the download service as required. [Hugging Face](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) · [ModelScope](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-4B)

```bash
hf download black-forest-labs/FLUX.2-klein-base-4B --local-dir weight/FLUX.2-klein-base-4B
```

| Weight | Default location |
| --- | --- |
| Base model directory containing `model_index.json` | `weight/FLUX.2-klein-base-4B/` |
| Material LoRA | `weight/rgba_lora.safetensors` |
| BSG LoRA, needed for BSG or the full pipeline | `weight/bsg_lora.safetensors` |

Author LoRA download links are pending. Use your existing Diffusers LoRA or train one with the commands below. For the Flame example, use the matching Flame LoRA for each stage.

Edit [`weights.ini`](weights.ini) to point to your model and LoRA files. Empty values use the defaults above. A LoRA may also be a checkpoint folder containing `pytorch_lora_weights.safetensors`. Relative paths in the INI are resolved from the configuration file. Use `--config` for an alternate INI, or override individual paths with `--model`, `--lora`, and `--bsg-lora`. With empty LoRA settings and an empty `weight/`, inference also checks the default training output folders.

### 3. Generate a transparent glyph

Give the model an RGBA material reference and a grayscale glyph mask. The repository includes a [Flame reference](examples/references/flame.png), a [glyph mask](examples/masks/000001.png), and an [example result](examples/results/flame.png).

```bash
python infer.py rgba --reference examples/references/flame.png --mask examples/masks/000001.png --output outputs/flame
```

Transparent PNGs are saved in `outputs/flame/rgba_png/`, with separate RGB and alpha images in `rgb_png/` and `alpha_png/`. Use `--mask-dir` to process a directory of masks. To see the direct Diffusers call and the RGB–alpha split in one file, open [`infer_minimal.py`](training_inference/rgba/infer_minimal.py).

### 4. Apply boundary stylization

`full` first stylizes the glyph mask with BSG and then uses the generated mask for RGBA generation. Supply a grayscale BSG reference from the same material as the BSG LoRA.

```bash
python infer.py full --reference examples/references/flame.png --bsg-reference path/to/flame_style_mask.png --mask examples/masks/000001.png --bsg-strength 0.5 --output outputs/flame_bsg
```

The intermediate masks are in `outputs/flame_bsg/bsg/composite_cfg/` and the transparent glyphs are in `outputs/flame_bsg/rgba_stage/rgba_png/`. Use `infer.py bsg` to generate masks alone. Strengths below 1 use prompt-embedding interpolation. Strengths above 1 use the pipeline's classifier-free guidance.

![Two input glyphs and their BSG masks at four paper strengths](assets/bsg.jpg)

The figure shows matched glyph masks from the paper at four boundary stylization strengths (δ). Each row uses the same input glyph.

## Training

### 1. Material LoRA

Build training primitives from a transparent RGBA reference. Swirl is the default strategy. Use `--strategy tape` with a set of tape layers for rotated overlap composition.

```bash
python prepare_data.py rgba --source examples/references/flame.png --count 128
python train.py rgba
```

The dataset is written to `data/rgba/` and the adapter to `outputs/rgba_train/pytorch_lora_weights.safetensors`. The dataset loader composes primitives into pseudo-glyphs during training.

### 2. BSG LoRA

Provide an aligned pair of grayscale masks for the same shape, one clean and one with the desired material boundary. The builder applies shared transforms to the pair and creates the no-edit and edit training groups.

```bash
python prepare_data.py bsg --clean-mask path/to/clean.png --styled-mask path/to/stylized.png --count 48
python train.py bsg
```

The dataset is written to `data/bsg/` and the adapter to `outputs/bsg_train/pytorch_lora_weights.safetensors`. Built-in BSG prompts describe Flame. Use the matching prompt and LoRA when running the Flame example.

Use `--dataset` and `--output` for custom training folders, `--steps` and `--resolution` to set the training run, or `--resume latest` to continue a run. Pass advanced trainer options after `--`.

## Acknowledgements

TransFont uses [FLUX.2 Klein](https://github.com/black-forest-labs/flux2), [Diffusers](https://github.com/huggingface/diffusers), and [PEFT](https://github.com/huggingface/peft). See [THIRD_PARTY.md](THIRD_PARTY.md) for dependency and model terms.

## Citation

```bibtex
@inproceedings{luo2027transfont,
  title     = {TransFont: Learning Transparent Typography from a Single Example with Controllable Boundary Stylization},
  author    = {Luo, Wuyang and Qu, Yiwei and Yang, Su},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://openreview.net/forum?id=cZcV7ypD4V}
}
```
