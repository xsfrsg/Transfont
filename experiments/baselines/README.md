# Baselines

| Paper comparison | Source / integration |
| --- | --- |
| LayerDiffuse-Flux | [Glyph-conditioned adaptation](layerdiffuse_flux/README.md), based on [FireRedTeam/LayerDiffuse-Flux](https://github.com/FireRedTeam/LayerDiffuse-Flux). |
| FontCrafter, FontStudio, Shape-Matching GAN | Evaluate the methods' generated outputs using the input layouts in `experiments/evaluation/style_metrics.py`. |
| Qwen-Image-Edit, FLUX.2-Klein-4B | Evaluate external outputs using the `qwen` and `klein` loaders. Check the expected directory layout in the same script. |
| LayerDiff | Related work discussed in the rebuttal. The external experiment uses LayerDiffuse-Flux. |
