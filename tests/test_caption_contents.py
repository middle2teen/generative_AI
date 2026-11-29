import json
import tempfile
import unittest
from pathlib import Path

from training.data_tools.caption_contents import discover_content_images, load_captions, save_captions


class CaptionContentsTest(unittest.TestCase):
    def test_discovery_and_resumable_json(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            root = Path(temp)
            (root / "nested").mkdir()
            (root / "content_2.png").touch()
            (root / "nested" / "content_1.jpg").touch()
            (root / "ignore.jpg").touch()

            images = discover_content_images(root)
            self.assertEqual([key for key, _ in images], ["content_1", "content_2"])

            output = root / "captions.json"
            save_captions(output, {"content_2": "second", "content_1": "first"})
            self.assertEqual(
                load_captions(output), {"content_1": "first", "content_2": "second"}
            )
            self.assertEqual(list(json.loads(output.read_text()).keys()), ["content_1", "content_2"])


if __name__ == "__main__":
    unittest.main()
