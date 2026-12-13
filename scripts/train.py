"""Train an RGBA or BSG LoRA using the official FLUX.2 Klein backbone."""

import argparse
import sys
from pathlib import Path

# Allow direct execution from a source checkout.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transfont.training.options import BSG_DEFAULTS, LORA_DEFAULTS, RGBA_DEFAULTS, parse_args
from transfont.prompts import BSG_PROMPTS
from transfont.config import advanced_options, DATA, OUTPUTS, LORA_NAME, check_empty_output, model_path, size_arg


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    separator = argv.index("--") if "--" in argv else len(argv)
    launcher_args = argv[:separator]
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Pass trainer options after --. Use rgba -- --help-all or bsg -- --help-all to list them.",
    )
    advanced = advanced_options(parser, launcher_args)
    parser.add_argument("task", choices=("rgba", "bsg"))
    parser.add_argument("--config", type=Path, help="Weight settings INI file. Defaults to weights.ini.")
    parser.add_argument("--model", help="Diffusers model directory or Hugging Face ID.")
    parser.add_argument("--dataset", type=Path, help="Defaults to data/<task>.")
    parser.add_argument("--output", type=Path, help="Defaults to outputs/<task>_train.")
    parser.add_argument("--resolution", type=size_arg, default=1024)
    parser.add_argument("--steps", type=int, help="Override the task's training step count.")
    advanced("--precision", choices=("no", "fp16", "bf16"), default="bf16")
    parser.add_argument("--bsg-material", choices=BSG_PROMPTS, help="BSG prompt preset (default: flame).")
    parser.add_argument("--resume", help="Checkpoint folder name or 'latest'.")
    args = parser.parse_args(launcher_args)
    extra = argv[separator + 1:]
    if args.bsg_material:
        if args.task != "bsg":
            parser.error("--bsg-material requires the bsg task.")
        extra = ["--instance_prompt", BSG_PROMPTS[args.bsg_material][1], *extra]
    defaults = BSG_DEFAULTS if args.task == "bsg" else RGBA_DEFAULTS

    def train(flags):
        options = parse_args(flags, description=f"Train the {args.task.upper()} LoRA.",
                             defaults={**LORA_DEFAULTS, **defaults})
        from transfont.training.trainer import main as run_training
        run_training(options)

    if any(flag in extra for flag in ("-h", "--help", "--help-all")):
        return train(extra)
    dataset = (args.dataset or DATA / args.task).resolve()
    output = (args.output or OUTPUTS / f"{args.task}_train").resolve()
    if not any((dataset / "ref").glob("*.png")):
        parser.error(f"No reference PNG in {dataset / 'ref'}; run python scripts/prepare_data.py first.")
    groups = ("noedit", "edit") if args.task == "bsg" else (".",)
    for group in groups:
        if not any((dataset / group / "rgba").glob("*.png")):
            parser.error(f"No training PNG in {dataset / group / 'rgba'}.")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive.")
    if not args.resume:
        check_empty_output(parser, output)
    elif args.resume == "latest":
        if not any(path.is_dir() for path in output.glob("checkpoint-*")):
            parser.error(f"No resumable checkpoint in {output}")
    elif not (output / Path(args.resume).name).is_dir():
        parser.error(f"Checkpoint {Path(args.resume).name} was not found in {output}")
    flags = ["--pretrained_model_name_or_path", model_path(parser, args.model, args.config),
             "--instance_data_dir", str(dataset), "--output_dir", str(output),
             "--resolution", str(args.resolution), "--mixed_precision", args.precision,
             "--report_to", "none"]
    if args.steps is not None:
        flags += ["--max_train_steps", str(args.steps)]
    if args.resume:
        flags += ["--resume_from_checkpoint", args.resume]
    train(flags + extra)
    if (output / LORA_NAME).is_file():
        print(f"LoRA: {output / LORA_NAME}")


if __name__ == "__main__":
    main()
