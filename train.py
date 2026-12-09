"""Train an RGBA or BSG LoRA using the official FLUX.2 Klein backbone."""

import argparse
import sys
from pathlib import Path

from training_inference.shared.run_paths import DATA, OUTPUTS, LORA_NAME, check_empty_output, model_path, size_arg


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Extra trainer flags follow --, e.g. -- --train_batch_size 1 --gradient_accumulation_steps 1.",
    )
    parser.add_argument("task", choices=("rgba", "bsg"))
    parser.add_argument("--config", type=Path, help="Weight settings INI file. Defaults to weights.ini.")
    parser.add_argument("--model", help="Diffusers model directory or Hugging Face ID.")
    parser.add_argument("--dataset", type=Path, help="Defaults to data/<task>.")
    parser.add_argument("--output", type=Path, help="Defaults to outputs/<task>_train.")
    parser.add_argument("--resolution", type=size_arg, default=1024)
    parser.add_argument("--steps", type=int, help="Override the task's training step count.")
    parser.add_argument("--precision", choices=("no", "fp16", "bf16"), default="bf16")
    parser.add_argument("--resume", help="Checkpoint folder name or 'latest'.")
    argv = sys.argv[1:]
    separator = argv.index("--") if "--" in argv else len(argv)
    # Parse launcher options before the separator and forward the remaining flags verbatim.
    args = parser.parse_args(argv[:separator])
    dataset = (args.dataset or DATA / args.task).resolve()
    output = (args.output or OUTPUTS / f"{args.task}_train").resolve()
    if not any((dataset / "ref").glob("*.png")):
        parser.error(f"No reference PNG in {dataset / 'ref'}; run prepare_data.py first.")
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
    if args.task == "bsg":
        from training_inference.bsg.train import main as train
    else:
        from training_inference.rgba.train import main as train
    train(flags + argv[separator + 1:])
    if (output / LORA_NAME).is_file():
        print(f"LoRA: {output / LORA_NAME}")


if __name__ == "__main__":
    main()
