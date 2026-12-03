# Dataset Format

Each material dataset follows this layout:

```text
dataset_name/
  rgba/
  rgb/
  black/
  mask/
  smooth_mask/
  ref/
  dataset_format.json
```

Required fields:

- `rgba/`: RGBA material primitives. Alpha must be valid.
- `ref/`: material reference image, preferably `global_ref_rgba.png`.

Optional fields:

- `rgb/`: black-background RGB preview or training convention image.
- `black/`: black-composited preview.
- `mask/`: hard or filled structure mask. If absent, it can be derived from RGBA alpha.
- `smooth_mask/`: smooth structural mask. If absent, the dataloader can derive it from the condition mask.

During training, the dataloader randomly samples multiple primitives, normally 2--6, and composes them into a pseudo-glyph. RGB, alpha, mask, and smooth mask are transformed synchronously.
