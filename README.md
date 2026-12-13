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
  <a href="https://transfont.github.io/"><img src="https://img.shields.io/badge/Project-Page-2563eb?style=flat&logo=github&logoColor=white" alt="Project Page"></a>
  <a href="#weights"><img src="https://img.shields.io/badge/LoRA-Checkpoints-ffd21e?style=flat" alt="LoRA checkpoints"></a>
  <!-- Add the arXiv link when available. -->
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

## ✨ Highlights

- **Single-exemplar training** builds pseudo-glyphs from one RGBA material image.
- **Transparent output** pairs color and opacity on a single canvas. The resulting PNG can be composited over new backgrounds.
- **Boundary Stylization Guidance (BSG)** adjusts the glyph mask before generation, giving flame tips and other material details room to extend beyond the strokes.

<details>
<summary><strong>View the TransFont framework</strong></summary>

![TransFont data preparation, boundary stylization, and joint RGB–alpha generation](assets/framework.png)

</details>

## 📋 Release status

- [x] Data preparation and LoRA training for RGBA and BSG
- [x] Inference scripts and [Flame example](examples/README.md)
- [ ] Public download links for the TransFont LoRAs

<a id="weights"></a>

## 🧠 Checkpoints

| Model | Source | Default location |
| --- | --- | --- |
| FLUX.2 Klein Base 4B | [Hugging Face](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) · [ModelScope](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-4B) | `weight/FLUX.2-klein-base-4B/` |
| RGBA LoRA | [Train a material LoRA](#material-lora) | `weight/rgba_lora.safetensors` |
| BSG LoRA | [Train a BSG LoRA](#bsg-lora) | `weight/bsg_lora.safetensors` |

For the Flame example, use the Flame RGBA LoRA. Add the Flame BSG LoRA for boundary control. Set custom paths in [weights.ini](weights.ini) or pass `--model`, `--lora`, and `--bsg-lora` on the command line.

<details>
<summary><strong>Packaged adapters and weight paths</strong></summary>

| Stage | Material IDs |
| --- | --- |
| RGBA (11) | `acid_glass`, `bubble01`, `bubble02`, `flame`, `glass`, `ice`, `plastic`, `ribbon02`, `ribbon03`, `tape`, `water` |
| BSG (3) | `flame`, `smoke`, `water` |

Each adapter directory, such as `rgba/flame/` or `bsg/flame/`, contains `pytorch_lora_weights.safetensors`. You can point to the file or its directory. Relative paths in the INI resolve from the INI file's directory. With empty LoRA settings, inference checks the default weight locations first, then the training outputs.

</details>

## ⚙️ Installation

```bash
git clone https://github.com/xsfrsg/Transfont.git
cd Transfont
conda create -n transfont python=3.11 -y
conda activate transfont
```

Install [PyTorch and TorchVision](https://pytorch.org/get-started/locally/) for your CUDA version, then install the remaining dependencies and download the base model.

```bash
python -m pip install -r requirements.txt
hf download black-forest-labs/FLUX.2-klein-base-4B --local-dir weight/FLUX.2-klein-base-4B
```

## 🚀 Inference

| Material reference | Target glyph | Example output |
| :---: | :---: | :---: |
| <img src="style/Flame/flame_000001.png" width="180" alt="Flame reference"> | <img src="examples/masks/000001.png" width="180" alt="Clean glyph mask"> | <img src="examples/results/flame.png" width="180" alt="Transparent Flame glyph"> |

Keep material references in [style/](style/), one folder per material. The [Flame folder](style/Flame/) contains the transparent exemplar and its BSG boundary mask. Target glyphs go in [examples/masks/](examples/masks/).

### Generate a transparent glyph

With the Flame RGBA LoRA in place, run the following command from the repository root.

```bash
python -m scripts.infer rgba \
  --reference style/Flame/flame_000001.png \
  --mask examples/masks/000001.png \
  --output outputs/flame
```

Find the transparent PNG in `outputs/flame/rgba_png/` and the individual channels in `rgb_png/` and `alpha_png/`. Replace `--mask` with `--mask-dir` to process a folder. For the direct Diffusers call, see [minimal_inference.py](transfont/rgba/minimal_inference.py).

### Control the glyph boundary

<p align="center">
  <img src="assets/bsg.jpg" width="90%" alt="Two glyph masks at four boundary stylization strengths">
</p>

The `full` command stylizes the target mask with BSG, then passes that mask to RGBA generation. The included grayscale Flame mask supplies the boundary reference. The following example uses eight denoising steps per stage.

```bash
python -m scripts.infer full \
  --reference style/Flame/flame_000001.png \
  --bsg-reference style/Flame/flame_000001_mask.png \
  --mask examples/masks/000001.png \
  --bsg-strength 0.65 --resolution 1024 --steps 8 \
  --output outputs/flame_bsg
```

| Inference mode | Required LoRAs | Output relative to `--output` |
| --- | --- | --- |
| `rgba` | RGBA | `rgba_png/` |
| `bsg` | BSG | `composite_cfg/` |
| `full` | BSG + RGBA | `bsg/composite_cfg/` and `rgba_stage/rgba_png/` |

Below 1, BSG interpolates between the no-edit and edit prompt embeddings. At 1, it uses the edit prompt alone. Above 1, it uses classifier-free guidance in the Klein Base pipeline. Strength varies with the material and glyph. To preserve the original mask exactly, use `rgba`.

Choose a [BSG prompt preset](transfont/bsg/prompts.py) with `--bsg-material flame` (default), `water` or `smoke` in BSG training and in `bsg` or `full` inference. Set the matching adapter separately with `--bsg-lora`. In `full` mode, also supply the matching RGBA reference and adapter. The packaged Smoke adapter supports the BSG stage only.

## 🛠️ Training

### Material LoRA

The [data engine](transfont/data_engine/rgba/build_dataset.py) creates stroke fragments from an RGBA reference. The training dataset combines these fragments into pseudo-glyphs.

```bash
python -m scripts.prepare_data rgba --source style/Flame/flame_000001.png --count 128
python -m scripts.train rgba
```

The default dataset is `data/rgba/`. Training saves the adapter to `outputs/rgba_train/pytorch_lora_weights.safetensors`.

<details>
<summary><strong>Train on transparent tape layers</strong></summary>

The tape strategy rotates and alpha-composites two to four layers per sample without warping them.

```bash
python -m scripts.prepare_data rgba --strategy tape --source path/to/tape --output data/tape
python -m scripts.train rgba --dataset data/tape --output outputs/tape_train
```

</details>

### BSG LoRA

Provide two aligned masks of the same shape. One shows the clean outline and the other shows the desired material boundary. The builder transforms both masks together to create the edit and no-edit training groups.

```bash
python -m scripts.prepare_data bsg \
  --clean-mask path/to/clean.png --styled-mask path/to/stylized.png --count 48
python -m scripts.train bsg
```

The default dataset is `data/bsg/`. Training saves the adapter to `outputs/bsg_train/pytorch_lora_weights.safetensors`.

<details>
<summary><strong>How the code fits together</strong></summary>

Run commands from the repository root. Each launcher also accepts a Python list of command-line arguments via `main(argv)`. The root-level scripts forward to the same launchers.

| Starting point | BSG | RGBA |
| --- | --- | --- |
| [Prepare data](scripts/prepare_data.py) | [Transform aligned clean and styled masks together](transfont/data_engine/bsg/build_dataset.py) | [Generate material patches with Swirl or Tape](transfont/data_engine/rgba/build_dataset.py) |
| [Train](scripts/train.py) | [Mask editing, 1,000 steps](transfont/bsg/train.py) | [Joint color and opacity, 4,000 steps](transfont/rgba/train.py) |
| [Infer](scripts/infer.py) | [Generate a stylized mask](transfont/bsg/infer.py) | [Generate and split the RGB and alpha panels](transfont/rgba/infer.py) |

**Training.** The [dataset](transfont/shared/dataset.py) samples patches and composes a new layout for each training item. BSG draws from one group at a time. Both groups use the clean mask as the condition. The no-edit target preserves the clean shape with an empty prompt, while the edit target follows the stylized contour. RGBA packs the color image and three copies of the opacity channel side by side on a [joint canvas](transfont/shared/joint_canvas.py).

The [shared trainer](transfont/shared/trainer.py) freezes the text encoder, VAE and base Transformer weights and trains one LoRA per run. It adds noise to the target, appends the material and glyph tokens as clean conditions and computes flow matching loss on the target tokens. RGBA also supervises latent gradients in the alpha panel. See [LoRA defaults](transfont/shared/training_defaults.py) and [advanced options](transfont/shared/training_args.py).

**Inference.** Both stages load the official Klein pipeline through [inference_utils.py](transfont/shared/inference_utils.py). The full pipeline feeds the BSG mask into RGBA as the glyph condition. RGBA combines it with a [four-view material guide](transfont/shared/reference_guide.py) containing black and green composites, straight RGB and alpha. At resolution 1024, the pipeline decodes a 2048 × 1024 canvas and returns a 1024 × 1024 transparent PNG.

**Configuration.** [paths.py](transfont/shared/paths.py) resolves explicit weight arguments first, followed by [weights.ini](weights.ini) and repository defaults. Use a fresh output directory per run. The following Python example uses the configured Flame weights.

```python
from scripts import infer

infer.main([
    "full", "--mask", "examples/masks/000001.png",
    "--reference", "style/Flame/flame_000001.png",
    "--bsg-reference", "style/Flame/flame_000001_mask.png",
    "--bsg-material", "flame", "--bsg-strength", "0.65",
    "--steps", "8", "--output", "outputs/flame_python",
])
```

</details>

<details>
<summary><strong>Advanced options</strong></summary>

Use `--steps` and `--resolution` to configure training, or `--resume latest` to continue from a checkpoint. Pass trainer options after `--`.

```bash
python -m scripts.infer --help-all
python -m scripts.prepare_data rgba --help-all
python -m scripts.train rgba -- --help-all
```

</details>

## 📚 Acknowledgements & Citation

TransFont builds on [FLUX.2 Klein](https://github.com/black-forest-labs/flux2), [Diffusers](https://github.com/huggingface/diffusers), and [PEFT](https://github.com/huggingface/peft). See [THIRD_PARTY.md](THIRD_PARTY.md) for dependency and model terms.

If you use TransFont in your research, please cite the paper.


```bibtex
@inproceedings{luo2027transfont,
  title     = {TransFont: Learning Transparent Typography from a Single Example with Controllable Boundary Stylization},
  author    = {Luo, Wuyang and Qu, Yiwei and Yang, Su},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
