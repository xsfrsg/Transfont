"""Select a material primitive generator."""

import argparse

from . import build_swirl_dataset, build_tape_dataset


def main():
    parser = argparse.ArgumentParser(description="Build RGBA primitives with swirl or tape composition.")
    parser.add_argument("strategy", choices=("swirl", "tape"))
    # The selected builder owns its flags, including the strategy-specific help.
    import sys
    args = parser.parse_args(sys.argv[1:2])
    builder_args = sys.argv[2:]
    builder = {"swirl": build_swirl_dataset, "tape": build_tape_dataset}[args.strategy]
    builder.build_dataset(builder.parse_args(builder_args))


if __name__ == "__main__":
    main()
