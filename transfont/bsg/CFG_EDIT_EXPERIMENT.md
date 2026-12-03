# CFG Edit-Control Mask Experiment

This experiment checks whether CFG can control a mask editing task from
no-edit to full flame-style edit.

## Dataset Layout

Keep the local working copy here:

```text
data/bsg_pairs
```

Upload this ready-made dataset to the server. The training script does not
build it on the server.

```text
dataset/
  noedit/
    rgb/
      000001.png
    mask/
      000001.png
    smooth_mask/
      000001.png
  edit/
    rgb/
      000001.png
    mask/
      000001.png
    smooth_mask/
      000001.png
  ref/
    global_ref.png
  captions.json  # optional
```

For a no-edit sample:

```text
noedit/smooth_mask/xxx.png = clean glyph mask
noedit/rgb/xxx.png         = clean glyph mask
noedit/mask/xxx.png        = clean glyph mask
```

For an edit sample:

```text
edit/smooth_mask/xxx.png = the same clean glyph mask
edit/rgb/xxx.png         = flame-stylized target mask
edit/mask/xxx.png        = flame-stylized target mask
```

## Captions

`captions.json` maps file names to per-sample prompts. It is optional for the
two-folder CFG experiment because the dataloader supplies default prompts for
`noedit/` and `edit/`.

```json
{
  "000001_noedit.png": "Output a clean black-and-white glyph mask. Preserve the exact clean shape from reference image 2. Do not add flame edges, holes, wisps, deformation, or stylization.",
  "000001_edit.png": "Output a flame-stylized black-and-white glyph mask. Preserve readability while adding irregular flame tongues, torn edges, holes, and upward deformation."
}
```

`metadata.jsonl` is also supported:

```jsonl
{"file_name":"000001_noedit.png","text":"Output a clean black-and-white glyph mask. Preserve the exact clean shape from reference image 2. Do not stylize."}
{"file_name":"000001_edit.png","text":"Output a flame-stylized black-and-white glyph mask. Preserve readability while adding irregular flame tongues, torn edges, holes, and upward deformation."}
```

## Training Command

```bash
MASK_CFG_DATASET=/absolute/path/to/bsg_pairs \
sh ./run_mask_cfg_edit_train.sh
```

The script enables:

```text
USE_SAMPLE_CAPTIONS=1
COMPOSE_NUM_PATCHES_MIN=2
COMPOSE_NUM_PATCHES_MAX=5
COMPOSE_WITHIN_SAMPLE_GROUP=1
VALIDATION_CFG_SCALES=1,2,3.5,5,7.5,10
```

The original training path is unchanged unless these switches are enabled.

## Validation Output

Every validation step saves the input reference and mask under:

```text
lora_step_xxx/validation_inputs/
```

CFG sweep previews are saved under:

```text
lora_step_xxx/comparison_grid/*_cfg_sweep.png
```

A useful result should move gradually from clean glyph shape to stronger
flame-style deformation as CFG scale increases.
