"""Regression checks for the public Diffusers checkpoint paths."""

import argparse
from pathlib import Path
import tempfile
import unittest

from types import SimpleNamespace
from unittest.mock import patch

from diffusers import Flux2KleinPipeline
from transfont.shared.inference_utils import load_inference_pipeline
from transfont.shared.paths import LORA_NAME, lora_path, model_path


class CheckpointCompatibilityTests(unittest.TestCase):
    @patch.object(Flux2KleinPipeline, "from_pretrained")
    def test_official_klein_adapter(self, load):
        args = SimpleNamespace(pretrained_model_name_or_path="base", checkpoint_dir=Path("weight/style.safetensors"),
                               lora_adapter_name="style", lora_scale=0.8)
        load_inference_pipeline(args, "cpu", None)
        load.assert_called_once_with("base", torch_dtype=None)
        load.return_value.load_lora_weights.assert_called_once_with(
            "weight", weight_name="style.safetensors", adapter_name="style")
        load.return_value.set_adapters.assert_called_once_with(["style"], adapter_weights=[0.8])

    def test_ini_paths_and_explicit_override(self):
        parser = argparse.ArgumentParser()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "local model"
            base.mkdir()
            (base / "model_index.json").touch()
            adapter_dir = root / "adapter"
            adapter_dir.mkdir()
            (adapter_dir / LORA_NAME).touch()
            explicit = root / "explicit.safetensors"
            explicit.touch()
            config = root / "paths.ini"
            config.write_text("[weights]\nbase_model = local model\nrgba_lora = adapter\n", encoding="utf-8")

            self.assertEqual(model_path(parser, config_path=config), str(base.resolve()))
            self.assertEqual(lora_path(parser, None, "rgba", config), (adapter_dir / LORA_NAME).resolve())
            self.assertEqual(lora_path(parser, explicit, "rgba", config), explicit.resolve())


if __name__ == "__main__":
    unittest.main()
