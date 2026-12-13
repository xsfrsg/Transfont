"""Paths and checks shared by the TransFont entry points."""

import argparse
import sys
import configparser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
WEIGHT = ROOT / "weight"
DEFAULT_CONFIG = ROOT / "weights.ini"
DEFAULT_MODEL = WEIGHT / "FLUX.2-klein-base-4B"
LORA_NAME = "pytorch_lora_weights.safetensors"


def size_arg(value):
    size = int(value)
    if size < 32 or size % 16:
        raise argparse.ArgumentTypeError("resolution must be at least 32 and divisible by 16")
    return size


def configured_weight(parser, config_path, key):
    settings = (config_path or DEFAULT_CONFIG).expanduser().resolve()
    if not settings.is_file():
        if config_path is not None:
            parser.error(f"Weight configuration not found: {settings}")
        return None
    config = configparser.ConfigParser(interpolation=None)
    try:
        with settings.open(encoding="utf-8-sig") as stream:
            config.read_file(stream)
        value = config.get("weights", key, fallback="").strip()
    except (OSError, UnicodeError, configparser.Error) as error:
        parser.error(f"Cannot read weight configuration {settings}: {error}")
    if not value:
        return None
    if key == "base_model" and value.startswith("hf://"):
        return value.removeprefix("hf://")
    return settings.parent / Path(value).expanduser()


def model_path(parser, value=None, config_path=None):
    source = value or configured_weight(parser, config_path, "base_model") or DEFAULT_MODEL
    expanded = Path(source).expanduser()
    if expanded.is_dir() and (expanded / "model_index.json").is_file():
        return str(expanded.resolve())
    if isinstance(source, str) and not expanded.exists():
        parts = source.split("/")
        if (len(parts) == 2 and all(parts) and not source.startswith((".", "~"))
                and "\\" not in source and ":" not in source):
            return source
    parser.error(
        f"Expected a FLUX.2 Klein Diffusers directory containing model_index.json: {expanded}. "
        "Set base_model in weights.ini or pass the model path on the command line."
    )


def lora_path(parser, path, task, config_path=None, weight_name=LORA_NAME):
    source = path or configured_weight(parser, config_path, f"{task}_lora")
    if source is None:
        candidates = [
            WEIGHT / f"{task}_lora.safetensors",
            WEIGHT / f"{task}_lora" / weight_name,
            OUTPUTS / f"{task}_train" / weight_name,
        ]
        source = next((item for item in candidates if item.is_file()), candidates[0])
    source = Path(source).expanduser()
    weight = source / weight_name if source.is_dir() else source
    if not weight.is_file() or weight.suffix.lower() != ".safetensors":
        parser.error(f"LoRA weights not found: {weight}. Set {task}_lora in weights.ini or pass a LoRA path.")
    return weight.resolve()


def check_empty_output(parser, output):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Output already contains files. Choose a new directory: {output}")


def advanced_options(parser, argv=None):
    parser.add_argument("--help-all", action="help", help="Show all options and exit.")
    full_help = "--help-all" in (sys.argv[1:] if argv is None else argv)
    group = parser.add_argument_group("Advanced options")

    def add_option(*flags, **kwargs):
        if not full_help:
            kwargs["help"] = argparse.SUPPRESS
        return group.add_argument(*flags, **kwargs)

    return add_option
