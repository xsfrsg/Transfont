"""Build the initial TransFont training dataset from references or paired masks."""

import argparse
from pathlib import Path

from training_inference.shared.run_paths import DATA, check_empty_output, size_arg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    rgba = tasks.add_parser("rgba", help="Build swirl or tape RGBA material primitives.")
    rgba.add_argument("--source", type=Path, action="append", required=True, help="RGBA file or folder, repeatable.")
    rgba.add_argument("--strategy", choices=("swirl", "tape"), default="swirl")
    rgba.add_argument("--count", type=int, help="Per source for swirl (default 128), total for tape (default 512).")
    rgba.add_argument("--structure-mask", type=Path, help="Optional aligned source mask for swirl.")
    bsg = tasks.add_parser("bsg", help="Build paired no-edit/edit examples from two aligned silhouettes.")
    bsg.add_argument("--clean-mask", type=Path, required=True)
    bsg.add_argument("--styled-mask", type=Path, required=True)
    bsg.add_argument("--count", type=int, default=48, help="Number of pairs.")
    for task in (rgba, bsg):
        task.add_argument("--output", type=Path, help="Defaults to data/<task>.")
        task.add_argument("--size", type=size_arg, default=1024)
        task.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output or DATA / args.task
    if args.count is not None and args.count < 1:
        parser.error("--count must be positive.")
    if args.task == "rgba":
        for path in args.source:
            if not path.exists():
                parser.error(f"Source does not exist: {path}")
        if args.structure_mask and (args.strategy != "swirl" or not args.structure_mask.is_file()):
            parser.error("--structure-mask must be an existing image and is only supported for swirl.")
    else:
        for path in (args.clean_mask, args.styled_mask):
            if not path.is_file():
                parser.error(f"Mask does not exist: {path}")
    check_empty_output(parser, output)
    flags = ["--out", str(output), "--seed", str(args.seed)]
    if args.task == "bsg":
        from data_engine.bsg.build_dataset import main as build
        build(flags + ["--core", str(args.clean_mask), "--target", str(args.styled_mask),
                       "--count", str(args.count), "--size", str(args.size)])
    elif args.strategy == "swirl":
        from data_engine.rgba import build_swirl_dataset as builder
        for path in args.source:
            flags += ["--src", str(path)]
        if args.structure_mask:
            flags += ["--mask-src", str(args.structure_mask)]
        flags += ["--fixed-output-size", str(args.size), "--alpha-mode", "existing",
                  "--count-per-source", str(args.count or 128)]
        builder.build_dataset(builder.parse_args(flags))
    else:
        from data_engine.rgba import build_tape_dataset as builder
        for path in args.source:
            flags += ["--src", str(path)]
        flags += ["--size", str(args.size), "--count", str(args.count or 512), "--flow-amp", "0"]
        builder.build_dataset(builder.parse_args(flags))
    print(f"Dataset: {output.resolve()}")


if __name__ == "__main__":
    main()
