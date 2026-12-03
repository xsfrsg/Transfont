# Environment and paths

Use Linux or WSL with a POSIX shell. Use an NVIDIA GPU and a CUDA-enabled PyTorch build for training and generation. Patch evaluation can run on CPU. Use separate Python environments because the main method and LayerDiffuse use different Diffusers and Transformers versions.

| Workflow | Python used | PyTorch used | Dependency file |
| --- | --- | --- | --- |
| TransFont, BSG and evaluation | 3.11 | 2.11.0+cu128 | `requirements.txt` |
| LayerDiffuse baseline | 3.10 | 2.7.1+cu128 | `requirements/layerdiffuse.txt` |

The table records versions observed on the experiment server. Main Diffusers, Transformers, PEFT and Accelerate versions are pinned to the verified TransFont environment. The CUDA wheel must match your driver and GPU. Choose the appropriate installation command from the [PyTorch installer](https://pytorch.org/get-started/locally/) before installing repository dependencies.

```bash
conda create -n transfont python=3.11 pip
conda activate transfont
# Install a compatible torch and torchvision build first.
python -m pip install -r requirements.txt

conda create -n transfont-layerdiffuse python=3.10 pip
conda activate transfont-layerdiffuse
# Install a compatible torch and torchvision build first.
python -m pip install -r requirements/layerdiffuse.txt
```

Fill out [configs/paths.env](../configs/paths.env). Empty entries use project-relative defaults. Use quotes for paths with spaces. For example, set `WEIGHTS_DIR='/data/model weights'` to relocate all weights, or set `FLUX2_MODEL_DIR='/data/models/FLUX.2-klein-base-4B'` to relocate only the main backbone. Put downloaded models under [weights/](MODELS.md) or set explicit paths in the configuration. Set `TRANSFONT_CONFIG` to load a different configuration file. Set `VALIDATION_DATA_DIR` to a folder containing `generalization/mask/` and `generalization/ref/` for training previews. Per-command runtime variables such as `BASE_MODEL_PATH`, `CHECKPOINT_DIR` and `MASK_DIR` override the file for that run.

```bash
MATERIAL_TYPE=glass sh scripts/check_setup.sh paths
sh scripts/check_setup.sh transfont
# In the LayerDiffuse environment:
sh scripts/check_setup.sh layerdiffuse
# In the main or evaluation environment:
sh scripts/check_setup.sh evaluation
```

For LayerDiffuse, clone [Xiaohongshu's FireRedTeam implementation](https://github.com/FireRedTeam/LayerDiffuse-Flux) into `third_party/LayerDiffuse-Flux` or set `LAYERDIFFUSE_CODE_DIR`. The Gradio demo has its own preset configuration under `scripts/demo.py`.
