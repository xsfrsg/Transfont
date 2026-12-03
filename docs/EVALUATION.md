# Evaluation

Use `experiments/evaluation/evaluate.py` for **FIDₚ** and **CLIPₚ**. FIDₚ is the Fréchet distance between 60-dimensional color, spatial and gradient patch descriptors. CLIPₚ is the mean cosine similarity across reference and generated patch embeddings, using OpenCLIP ViT-B/32 (LAION2B).

Stage corresponding images and masks with six-digit glyph keys. References use material names such as `glass.png`. The evaluator reads `results/OURs/<material>/rgba_png/` for `ours`, and `results/<method>/<material>/` for an ordinary baseline such as `layerdiffuse`.

```bash
RESULT_ROOT=/absolute/path/to/results sh scripts/evaluate.sh \
  --methods ours,layerdiffuse --materials bubble,flame,glass,ice,tape \
  --mask_dir /absolute/path/to/masks --ref_dir /absolute/path/to/references \
  --clip_weight_path /absolute/path/to/open_clip_model.safetensors --seed 1234
```

If `OURs/<material>/inputs/` contains a reference, the evaluator uses it for that method. Verify that it matches the baseline reference. Log the test keys, references, checkpoint IDs and patch settings. Defaults are 64×64 patches, 64 patches per output, 512 per reference, 17-pixel erosion and minimum coverage 0.6. The paper reproduction mode salts the RNG with the method label. Report paired-sampling experiments separately. A paired-patch study should enforce identical coordinates or keep the label fixed across separate evaluations with the same seed, dimensions and ordered mask keys.

In the old reports, 12-patch visualizations and repeated 12×8 samples were diagnostics. Count unique glyphs in a reported comparison. User-study utilities and patch previews live in `evaluation/`.
