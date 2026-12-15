<h1 align="center">TransFont: Learning Transparent Typography from a Single Example with Controllable Boundary Stylization</h1>

<p align="center">
  <strong>Wuyang Luo</strong><sup>1,2,✉</sup> ·
  <strong>Yiwei Qu</strong><sup>1</sup> ·
  <strong>Su Yang</strong><sup>3</sup>
</p>

<p align="center">
  <sup>1</sup> Dalian University of Technology<br>
  <sup>2</sup> State Key Laboratory of Integrated Services Networks, Xidian University<br>
  <sup>3</sup> Shanghai Key Laboratory of Intelligent Information Processing, Fudan University<br>
  <sup>✉</sup> Corresponding author
</p>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI-2027-963449?style=flat" alt="AAAI 2027">
  <a href="https://arxiv.org/abs/2612.21156"><img src="https://img.shields.io/badge/arXiv-2612.21156-b31b1b?style=flat" alt="arXiv 2612.21156"></a>
  <a href="https://transfont.github.io/"><img src="https://img.shields.io/badge/Project-Page-2563eb?style=flat&logo=github&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/Xsfrsg/Transfont"><img src="https://img.shields.io/badge/LoRAs-Hugging%20Face-ffd21e?style=flat&logo=huggingface" alt="LoRA checkpoints"></a>
</p>

<p align="center">
  <strong>TransFont</strong> learns a material from a single transparent image and applies it to new glyphs.
  It generates <strong>RGB and alpha together</strong> and lets you control how far the material extends beyond the glyph boundary.
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="95%" alt="Transparent lettering generated from different material exemplars">
</p>

<p align="center">
  Explore the <a href="https://transfont.github.io/"><strong>interactive boundary controls</strong></a>
  or browse the <a href="examples/README.md"><strong>material gallery</strong></a>.
</p>

## Quick start

Clone the repository and install [PyTorch and TorchVision](https://pytorch.org/get-started/locally/) for your CUDA version. Run the commands below from the repository root.

```bash
git clone https://github.com/xsfrsg/Transfont.git
cd Transfont
python -m pip install -r requirements.txt
hf download black-forest-labs/FLUX.2-klein-base-4B --local-dir weight/FLUX.2-klein-base-4B
hf download Xsfrsg/Transfont rgba/flame/pytorch_lora_weights.safetensors bsg/flame/pytorch_lora_weights.safetensors --local-dir weight
```

### Generate a transparent glyph

| Reference | Glyph mask | Example output |
| :---: | :---: | :---: |
| <img src="style/Flame/flame_000001.png" width="150" alt="Flame"> | <img src="examples/masks/000001.png" width="150" alt="Glyph mask"> | <img src="examples/results/flame.png" width="150" alt="Flame glyph"> |

```bash
python scripts/infer.py rgba --lora weight/rgba/flame \
  --reference style/Flame/flame_000001.png --mask examples/masks/000001.png \
  --steps 8 --output outputs/flame
```

Read the transparent PNG from `outputs/flame/rgba_png/`. Use `--mask-dir` to process a folder of glyphs.

### Stylize the boundary first

```bash
python scripts/infer.py full --lora weight/rgba/flame --bsg-lora weight/bsg/flame \
  --reference style/Flame/flame_000001.png --bsg-reference style/Flame/flame_000001_mask.png \
  --mask examples/masks/000001.png --bsg-strength 0.65 --steps 8 --output outputs/flame_bsg
```

The full pipeline saves stylized masks in `bsg/composite_cfg/` and transparent glyphs in `rgba_stage/rgba_png/` under the output directory. Use `bsg` for masks alone. The effect of `--bsg-strength` varies with the material and glyph.

## Models and references

| Model | Downloads |
| --- | --- |
| FLUX.2 Klein Base 4B | [Hugging Face](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) · [ModelScope](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-4B) |
| [RGBA LoRAs](https://huggingface.co/Xsfrsg/Transfont/tree/main/rgba) | 11 adapters for transparent glyph generation |
| [BSG LoRAs](https://huggingface.co/Xsfrsg/Transfont/tree/main/bsg) | [Flame](https://huggingface.co/Xsfrsg/Transfont/tree/main/bsg/flame) · [Water](https://huggingface.co/Xsfrsg/Transfont/tree/main/bsg/water) · [Smoke](https://huggingface.co/Xsfrsg/Transfont/tree/main/bsg/smoke) |

Browse [reference images and matching LoRAs](style/). Set `--bsg-material` to `flame` (default), `water`, or `smoke` to select the prompt. Supply the adapter separately with `--bsg-lora`. For persistent paths, edit [weights.ini](weights.ini).

<details>
<summary><strong>Training and data preparation</strong></summary>

Build material patches from one RGBA image. Training combines the patches into pseudo-glyphs. For tape, use `--strategy tape --source style/Tape` in place of the Flame source.

```bash
python scripts/prepare_data.py rgba --source style/Flame/flame_000001.png --count 128
python scripts/train.py rgba --steps 4000
```

For BSG, supply aligned clean and stylized masks of the same shape.

```bash
python scripts/prepare_data.py bsg --clean-mask path/to/clean.png --styled-mask path/to/styled.png
python scripts/train.py bsg --bsg-material flame --steps 1000
```

Default datasets go to `data/rgba/` and `data/bsg/`. Trained adapters go to `outputs/rgba_train/` and `outputs/bsg_train/`. Use a fresh output directory for each run or resume training with `--resume latest`.

</details>

<details>
<summary><strong>Code and command-line options</strong></summary>

| Entry point | Implementation |
| --- | --- |
| [Prepare data](scripts/prepare_data.py) | [Swirl and Tape](transfont/data_engine/rgba.py) · [Paired masks](transfont/data_engine/bsg.py) |
| [Train](scripts/train.py) | [Dataset](transfont/training/dataset.py) · [Shared LoRA trainer](transfont/training/trainer.py) |
| [Infer](scripts/infer.py) | [RGBA](transfont/inference/rgba.py) · [BSG](transfont/inference/bsg.py) · [Minimal Diffusers example](transfont/inference/minimal_inference.py) |

[Training presets](transfont/training/options.py) control both tasks. [Pipeline loading](transfont/inference/pipeline.py), [canvas layout](transfont/canvas.py), [prompts](transfont/prompts.py) and [weight paths](transfont/config.py) are shared across tasks.

The three launchers also accept Python argument lists, for example `from scripts import infer` followed by `infer.main(["--help"])`. For advanced options use `python scripts/infer.py --help-all` or `python scripts/train.py rgba -- --help-all`.

</details>

## 📚 Acknowledgements & Citation

TransFont builds on [FLUX.2 Klein](https://github.com/black-forest-labs/flux2), [Diffusers](https://github.com/huggingface/diffusers), and [PEFT](https://github.com/huggingface/peft). See [THIRD_PARTY.md](THIRD_PARTY.md) for dependency and model terms.

If you use TransFont in your research, please cite the paper.

```bibtex
@inproceedings{transfont2027,
  title     = {TransFont: Learning Transparent Typography from a Single Example with Controllable Boundary Stylization},
  author    = {Luo, Wuyang and Qu, Yiwei and Yang, Su},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
