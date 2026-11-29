import tempfile
import unittest
from pathlib import Path

from training.data_tools.prepare_style_transfer_dataset import collect_samples, split_samples


class PrepareStyleTransferDatasetTest(unittest.TestCase):
    def test_collect_and_leak_free_split(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            root = Path(temp)
            contents = root / "contents"
            styles = root / "styles"
            targets = root / "stylizations"
            for directory in (contents, styles, targets):
                directory.mkdir()

            for content_id in range(4):
                (contents / f"content_{content_id}.jpg").touch()
            for style_id in range(4):
                (styles / f"style_{style_id}.jpg").touch()
            for content_id in range(4):
                for style_id in range(4):
                    (targets / f"content_{content_id}___style_{style_id}___500.jpg").touch()
                    (targets / f"content_{content_id}___style_{style_id}___150.jpg").touch()

            samples = collect_samples(contents, styles, targets, 500)
            self.assertEqual(len(samples), 16)
            splits = split_samples(samples, 42, 1, 1, 0.2)
            self.assertEqual(sum(map(len, splits.values())), 16)

            train_contents = {x["content_id"] for x in splits["train"]}
            train_styles = {x["style_id"] for x in splits["train"]}
            both = splits["test_unseen_both"]
            self.assertEqual(len(both), 1)
            self.assertNotIn(both[0]["content_id"], train_contents)
            self.assertNotIn(both[0]["style_id"], train_styles)


if __name__ == "__main__":
    unittest.main()
