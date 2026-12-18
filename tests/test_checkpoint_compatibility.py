"""Check notebook/runtime tensor compatibility without weights or downloads.

Run: python -m unittest discover -s tests -v
Requires torch and torchvision from requirements.txt.
"""

import ast
import json
from pathlib import Path
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


ROOT = Path(__file__).resolve().parents[1]


def load_class(source, name):
    tree = ast.parse(source)
    definition = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == name
    )
    namespace = {"torch": torch, "nn": nn, "F": F, "models": models}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), name, "exec"), namespace)
    return namespace[name]


class CheckpointCompatibilityTests(unittest.TestCase):
    def test_notebook_checkpoint_loads_strictly_and_matches_logits(self):
        notebook = json.loads((ROOT / "FINAL_MODEL.ipynb").read_text(encoding="utf-8"))
        source = next(
            "".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code"
            and "class FrozenBackboneMLP(nn.Module):" in "".join(cell["source"])
        )
        training_class = load_class(source, "FrozenBackboneMLP")
        runtime_class = load_class(
            (ROOT / "helmet_cnn.py").read_text(encoding="utf-8"),
            "FrozenBackboneMLP_Clean",
        )
        torch.manual_seed(42)
        training_model = training_class(pretrained=False).eval()
        runtime_model = runtime_class(use_gap4=True, use_dome_layer3=False).eval()
        runtime_model.load_state_dict(training_model.state_dict(), strict=True)
        self.assertEqual(runtime_model.mlp[2].in_features, 448)
        image = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            expected = training_model(image)
            actual = runtime_model(image)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_dome_layer3_variant_preserves_mask_buffer(self):
        runtime_class = load_class(
            (ROOT / "helmet_cnn.py").read_text(encoding="utf-8"),
            "FrozenBackboneMLP_Clean",
        )
        model = runtime_class(use_gap4=False, use_dome_layer3=True)
        self.assertIn("center_mask_14", model.state_dict())
        self.assertEqual(model.mlp[2].in_features, 256)
        clone = runtime_class(use_gap4=False, use_dome_layer3=True)
        clone.load_state_dict(model.state_dict(), strict=True)


if __name__ == "__main__":
    unittest.main()
