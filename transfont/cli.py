"""Keep standard help short while accepting advanced options on every run."""

import argparse
import sys


def advanced_options(parser, argv=None):
    parser.add_argument("--help-all", action="help", help="Show all options and exit.")
    full_help = "--help-all" in (sys.argv[1:] if argv is None else argv)
    group = parser.add_argument_group("Advanced options")

    def add_option(*flags, **kwargs):
        if not full_help:
            kwargs["help"] = argparse.SUPPRESS
        return group.add_argument(*flags, **kwargs)

    return add_option
