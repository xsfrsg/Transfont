"""Select experiment settings without changing model or checkpoint structure."""

import argparse
import os
import shlex

from . import no_data_engine, no_green_reference, separate_rgb_alpha, transfont

VARIANTS = {
    "transfont": transfont,
    "separate_rgb_alpha": separate_rgb_alpha,
    "no_data_engine": no_data_engine,
    "no_green_reference": no_green_reference,
}


def _add_variant_argument(parser):
    parser.add_argument(
        "--flux_variant", choices=VARIANTS, default=os.environ.get("FLUX_VARIANT") or None,
        help="Experiment preset. Defaults to FLUX_VARIANT when set.",
    )


def configure_parser(parser, stage, argv=None, default_prompt=None):
    """Apply a profile before parsing explicit model flags."""
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    _add_variant_argument(selector)
    selection, _ = selector.parse_known_args(argv)
    _add_variant_argument(parser)
    if selection.flux_variant is None or (
        os.environ.get("TRANSFONT_VARIANT_CONFIGURED") == "1"
        and selection.flux_variant == os.environ.get("FLUX_VARIANT")
    ):
        return
    if selection.flux_variant not in VARIANTS:
        parser.error(f"Unknown FLUX_VARIANT: {selection.flux_variant}. Choose from {', '.join(VARIANTS)}.")

    profile = VARIANTS[selection.flux_variant]
    options = {**profile.COMMON, **(profile.TRAIN if stage == "train" else profile.INFER)}
    if default_prompt is not None:
        if profile is separate_rgb_alpha:
            prefix = default_prompt.partition("Output a 2048 by 1024")[0]
            options["prompt"] = prefix + profile.OUTPUT_PROMPT
        elif profile is no_green_reference:
            options["prompt"] = default_prompt.replace(
                "green-background premultiplied RGB", "a blank ablation quadrant", 1,
            )
    parser.set_defaults(**options)


def shell_exports(name, stage, requested_train_data):
    """Translate the same profile for legacy launchers and their prompt builders."""
    if name not in VARIANTS:
        raise SystemExit(f"Unknown FLUX_VARIANT: {name}. Choose from {', '.join(VARIANTS)}.")
    if name == "transfont":
        return ""  # The original launcher accepts environment overrides.

    profile = VARIANTS[name]
    options = {**profile.COMMON, **profile.TRAIN, **profile.INFER}
    exports = {key.upper(): int(value) if isinstance(value, bool) else value for key, value in options.items()}
    if profile is separate_rgb_alpha:
        exports["FLUX_OUTPUT_PROMPT"] = profile.OUTPUT_PROMPT
    if profile is no_data_engine and stage == "train":
        exports["INSTANCE_DATA_DIR"] = requested_train_data or profile.training_data(os.environ)
    return "\n".join(f"export {key}={shlex.quote(str(value))}" for key, value in exports.items())
