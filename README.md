# TransFont

**Learning Transparent Typography from a Single Example with Controllable Boundary Stylization**  
Wuyang Luo · Yiwei Qu · Su Yang · AAAI 2027

[Project Page](https://transfont.github.io/) · [Paper and review record](https://openreview.net/forum?id=cZcV7ypD4V) · [Flame example](examples/README.md) · [Model weights](docs/MODELS.md)

TransFont generates transparent glyphs from an RGBA material exemplar and a glyph mask. The model generates appearance and opacity in a shared RGB canvas. Boundary Stylization Guidance (BSG) can adapt the input glyph boundary for materials with adjustable stylization.

![Flame glyph, material reference, RGB result and opacity](assets/teaser.jpg)

## Installation and weights

Install CUDA-enabled PyTorch and TorchVision, followed by the [verified dependencies](docs/SETUP.md). Put the FLUX.2-klein-base-4B Diffusers directory and matching LoRA in the [default locations](docs/MODELS.md). Use [configs/paths.env](configs/paths.env) to configure custom locations. Author LoRA download links are pending.

## Pretrained inference

With the matching Flame LoRA in place, run:

```bash
sh scripts/demo.sh
```

Outputs include `rgba_png/`, `alpha_png/` and `rgb_png/` under `outputs/demo_flame/`. For other inputs set `MASK_PATH`, `REF_PATH` and `CHECKPOINT_DIR` and use `scripts/infer.sh`. Run `python scripts/demo.py` in the same environment for the Gradio interface.

For the architecture in one file, see [minimal_transfont.py](examples/minimal_transfont.py). It uses the official Diffusers Klein pipeline, conditions on the material guide and glyph mask, and splits the decoded canvas into RGB and opacity. [Run the standalone example](examples/README.md#standalone-python-example).

## Train a material

Prepare primitives from one RGBA exemplar using `scripts/prepare_data.sh`, then train a material LoRA with `scripts/train.sh`. See [run commands](docs/TRAINING.md) and [dataset layout](docs/DATASET.md).

## Boundary-controlled inference

Run `FLUX_VARIANT=bsg sh scripts/infer.sh` with the BSG LoRA and reference. Select a stylized mask at the desired CFG scale, then pass it as `MASK_PATH` to RGB/alpha generation. See [BSG training and inference](docs/TRAINING.md#boundary-stylization).

![TransFont workflow](assets/framework.png)

## Evaluation and ablations

See the [patch evaluation protocol](docs/EVALUATION.md), [FLUX ablation presets](experiments/ablations/README.md) and [baseline instructions](experiments/baselines/README.md).

## Project layout

`transfont/` implements joint generation, BSG and the Data Engine. `scripts/` contains public entry points, with shell helpers under `scripts/lib/`. `experiments/` holds baseline implementations, ablation instructions, metrics and user-study tools. `configs/` contains runtime profiles, `examples/` contains runnable inputs and output, and `assets/` contains documentation figures.

## Citation and acknowledgements

```bibtex
@inproceedings{luo2027transfont,
  title = {TransFont: Learning Transparent Typography from a Single Example with Controllable Boundary Stylization},
  author = {Luo, Wuyang and Qu, Yiwei and Yang, Su},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

See [citation metadata](CITATION.cff) and [third-party credits and model terms](THIRD_PARTY.md).
