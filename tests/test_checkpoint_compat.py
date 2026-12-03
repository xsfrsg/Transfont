"""Regression tests for loading historical checkpoint layouts."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "transfont/core"), str(ROOT / "experiments/baselines/layerdiffuse_flux")]
from checkpoint import apply_checkpoint, load_checkpoint
from inference import load_alpha_projection
from flux_backend import materialize_meta_parameters


class CheckpointCompatibilityTests(unittest.TestCase):
    def test_explicit_lora_file_resolves_adjacent_sidecars(self):
        with tempfile.TemporaryDirectory(prefix="checkpoint test ") as directory:
            path = Path(directory) / "existing.safetensors"
            path.touch()
            script = '''
                root=$(pwd -P)
                . "$root/scripts/lib/load_paths.sh"
                check_lora_checkpoint "$1" pytorch_lora_weights.safetensors
                printf "%s" "$lora_sidecars"
            '''
            result = subprocess.check_output(
                ["sh", "-ec", script, "check", path.as_posix()], cwd=ROOT, text=True,
            )
            self.assertEqual(Path(result).resolve(), Path(directory).resolve())

    def test_bsg_inference_resolves_core_inference_module(self):
        search_paths = [str(ROOT / "transfont/core"), str(ROOT / "transfont")]
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(search_paths)}
        result = subprocess.check_output(
            [sys.executable, str(ROOT / "transfont/bsg/inference.py"), "--help"],
            cwd=ROOT, env=environment, text=True,
        )
        self.assertIn("--noedit_prompt", result)

    def test_legacy_mask_adapter_is_materialized(self):
        model = nn.Module()
        model.font_gate_fc = nn.Sequential(nn.Linear(8, 4, device="meta"))
        materialize_meta_parameters(model, torch.float32)
        weight = model.font_gate_fc[0].weight
        self.assertEqual(weight.device.type, "cpu")
        self.assertTrue(torch.isfinite(weight).all())
        self.assertGreater(torch.count_nonzero(weight), 0)

    def test_old_alpha_projection_maps_default_to_active_adapter(self):
        head = nn.Module()
        head.base_layer = nn.Linear(4, 3, bias=False)
        head.lora_A = nn.ModuleDict({"ice": nn.Linear(4, 2, bias=False)})
        head.lora_B = nn.ModuleDict({"ice": nn.Linear(2, 3, bias=False)})
        state = {
            name.replace(".ice.", ".default."): torch.full_like(weight, i + 1)
            for i, (name, weight) in enumerate(head.state_dict().items())
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "alpha_proj_out.bin"
            torch.save(state, path)
            load_alpha_projection(head, path, "ice")
            for name, value in head.state_dict().items():
                torch.testing.assert_close(value, state[name.replace(".ice.", ".default.")])

    def test_baseline_resolves_directory_or_file_and_validates_rank(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trainable.pt"
            torch.save({"x_embedder.weight": torch.ones(3, 4), "block.lora_A.glyph.weight": torch.zeros(4, 4)}, path)
            for location in (directory, path):
                _, rank = load_checkpoint(location, None)
                self.assertEqual(rank, 4)
            with self.assertRaisesRegex(ValueError, "rank 4; requested 16"):
                load_checkpoint(path, 16)
            with self.assertRaisesRegex(ValueError, "missing"):
                apply_checkpoint(nn.Linear(3, 3), {"weight": torch.ones(3, 3)})


if __name__ == "__main__":
    unittest.main()
