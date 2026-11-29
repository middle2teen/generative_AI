import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from training.style_transfer_dataset import StyleTransferDataset


class StyleTransferDatasetTest(unittest.TestCase):
    def test_shapes_ranges_and_alignment(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            root = Path(temp)
            content = root / "content_0.png"
            style = root / "style_0.png"
            target = root / "target.png"
            Image.new("RGB", (40, 20), (64, 128, 192)).save(content)
            Image.new("RGB", (30, 50), (200, 100, 20)).save(style)
            with Image.open(content) as image:
                image.save(target)

            manifest = root / "train.jsonl"
            row = {
                "content_id": "0",
                "style_id": "0",
                "content_image": str(content),
                "style_image": str(style),
                "target_image": str(target),
                "caption_key": "content_0",
            }
            manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
            captions = root / "captions.json"
            captions.write_text(json.dumps({"content_0": "a color block"}), encoding="utf-8")

            dataset = StyleTransferDataset(manifest, captions, resolution=32)
            sample = dataset[0]
            self.assertEqual(tuple(sample["target_pixel_values"].shape), (3, 32, 32))
            self.assertEqual(tuple(sample["style_pixel_values"].shape), (3, 32, 32))
            self.assertEqual(tuple(sample["control_image"].shape), (3, 32, 32))
            self.assertEqual(tuple(sample["content_clip_pixel_values"].shape), (3, 224, 224))
            self.assertEqual(tuple(sample["style_clip_pixel_values"].shape), (3, 224, 224))
            self.assertGreaterEqual(sample["control_image"].min().item(), 0.0)
            self.assertLessEqual(sample["control_image"].max().item(), 1.0)
            self.assertGreaterEqual(sample["target_pixel_values"].min().item(), -1.0)
            self.assertLessEqual(sample["target_pixel_values"].max().item(), 1.0)
            self.assertGreaterEqual(sample["style_pixel_values"].min().item(), -1.0)
            self.assertLessEqual(sample["style_pixel_values"].max().item(), 1.0)
            self.assertTrue(
                torch.allclose(
                    sample["target_pixel_values"],
                    sample["control_image"] * 2.0 - 1.0,
                    atol=0.02,
                )
            )
            self.assertEqual(sample["caption"], "a color block")


if __name__ == "__main__":
    unittest.main()
