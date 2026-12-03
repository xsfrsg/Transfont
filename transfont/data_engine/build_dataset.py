"""Select a material primitive generator."""

import argparse

import build_swirl_dataset
import build_tape_dataset


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("strategy", choices=("swirl", "tape"))
    args, builder_args = parser.parse_known_args()
    builder = {"swirl": build_swirl_dataset, "tape": build_tape_dataset}[args.strategy]
    builder.build_dataset(builder.parse_args(builder_args))


if __name__ == "__main__":
    main()
