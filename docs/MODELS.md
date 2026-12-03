# Model weights

Place downloaded and trained files under the repository's local `weights/` directory. Fill in [configs/paths.env](../configs/paths.env) to use another location.

| Asset | Default location | Hugging Face | ModelScope (魔搭) |
| --- | --- | --- | --- |
| FLUX.2-klein-base-4B | `weights/FLUX.2-klein-base-4B/` | [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) | [Black Forest Labs](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-4B) |
| FLUX.1-dev | `weights/FLUX.1-dev/` | [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.1-dev) | [Black Forest Labs](https://www.modelscope.cn/models/black-forest-labs/FLUX.1-dev) |
| LayerDiffuse-Flux transparency LoRA and TransparentVAE | `weights/layerdiffuse/layerlora.safetensors` and `weights/layerdiffuse/TransparentVAE.pth` | [RedAIGC files linked by FireRedTeam](https://huggingface.co/RedAIGC/Flux-version-LayerDiffuse/tree/main) | Use the Hugging Face source. A matching ModelScope mirror was not verified. |
| OpenCLIP ViT-B/32 (LAION2B, s34B, b79K) | `weights/openclip/open_clip_model.safetensors` | [LAION files](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/tree/main) | [AI-ModelScope](https://modelscope.cn/models/AI-ModelScope/CLIP-ViT-B-32-laion2B-s34B-b79K) |
| TransFont material LoRA | `weights/transfont/<material>/pytorch_lora_weights.safetensors` | Author release link to be added | Author release link to be added |
| BSG LoRA | `weights/bsg/<material>/pytorch_lora_weights.safetensors` | Author release link to be added | Author release link to be added |
| Task-adapted LayerDiffuse | Checkpoint directory passed as `--init_from`, containing `trainable.pt` | Train with the supplied glyph adapter or use an author-provided checkpoint | Train with the supplied glyph adapter or use an author-provided checkpoint |

Download the complete **Diffusers** directories for both FLUX models. They contain `model_index.json`, `transformer/`, `vae/` and the tokenizer and text encoder files. For gated repositories, accept the host's model terms and sign in before downloading. Keep all files from a task checkpoint together.

Example commands from the repository root. Install the `hf` or `modelscope` CLI if needed, then choose the source for each model.

```bash
hf download black-forest-labs/FLUX.2-klein-base-4B --local-dir weights/FLUX.2-klein-base-4B
hf download black-forest-labs/FLUX.1-dev --local-dir weights/FLUX.1-dev
hf download RedAIGC/Flux-version-LayerDiffuse TransparentVAE.pth layerlora.safetensors --local-dir weights/layerdiffuse
hf download laion/CLIP-ViT-B-32-laion2B-s34B-b79K open_clip_model.safetensors --local-dir weights/openclip
```

```bash
modelscope download --model black-forest-labs/FLUX.2-klein-base-4B --local_dir weights/FLUX.2-klein-base-4B
modelscope download --model black-forest-labs/FLUX.1-dev --local_dir weights/FLUX.1-dev
modelscope download --model AI-ModelScope/CLIP-ViT-B-32-laion2B-s34B-b79K open_clip_model.safetensors --local_dir weights/openclip
```

## Existing checkpoints

For TransFont and BSG inference, `CHECKPOINT_DIR` can point to a checkpoint directory or directly to its LoRA file. Keep sidecar files in the same directory as the LoRA. For `separate_rgb_alpha`, supply both `alpha_proj_out.bin` and `alpha_fusion_head.bin` and reuse the checkpoint's reference guide and prompt settings.

LayerDiffuse accepts the checkpoint directory or the `trainable.pt` file as `--init_from`. The loader infers glyph LoRA rank from the checkpoint and validates that the input projection and all task LoRA tensors are present. An explicit `--rank` must match the checkpoint.
