"""Regression checks for the public Diffusers checkpoint paths."""

import argparse
from pathlib import Path
import tempfile
import unittest

from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
from training_inference.shared.flux_backend import flux_classes
from training_inference.shared.run_paths import LORA_NAME, lora_path, model_path


class CheckpointCompatibilityTests(unittest.TestCase):
    def test_official_klein_classes(self):
        self.assertEqual(flux_classes(), (Flux2KleinPipeline, Flux2Transformer2DModel))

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
