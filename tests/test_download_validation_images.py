import hashlib
import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/download_validation_images.py"
spec = importlib.util.spec_from_file_location("download_validation_images", SCRIPT)
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


class ValidationImageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / 'dataset_raw'
        self.cache = self.base / 'cache'
        self.cache.mkdir()
        self.key = "scene/uuid/frontcamera/000003.png"
        self.other = "scene/uuid/downcamera/000003.png"
        self.png = b"\x89PNG\r\n\x1a\nexample"
        self.z = self.cache / "scene-val-01.zip"
        with zipfile.ZipFile(self.z, "w") as handle:
            handle.writestr(self.key, self.png)
            handle.writestr(self.other, self.png)
        self.item = dict(name=self.z.name, sha256=hashlib.sha256(self.z.read_bytes()).hexdigest(), size=self.z.stat().st_size, images=2)
        self.expected = {self.key, self.other}

    def test_cached(self):
        with patch.object(dl, 'fetch', side_effect=AssertionError("network")):
            self.assertEqual(dl.get_archive(self.item, self.cache), self.z)

    def test_extract_twice(self):
        for _ in range(2):
            dl.install_archive(self.z, self.root, self.expected.copy())
        self.assertEqual((self.root / self.key).read_bytes(), self.png)

    def test_preserve_different_file(self):
        old = self.root / self.key
        old.parent.mkdir(parents=True)
        old.write_bytes(b"local")
        with self.assertRaises(ValueError):
            dl.install_archive(self.z, self.root, self.expected.copy())
        self.assertEqual(old.read_bytes(), b"local")

    def test_missing_downcamera(self):
        dl.install_archive(self.z, self.root, self.expected.copy())
        (self.root / self.other).unlink()
        with self.assertRaisesRegex(ValueError,"downcamera"):
            dl.verify(self.root,self.expected)

    def test_bad_paths(self):
        with zipfile.ZipFile(self.z, "w") as handle:
            handle.writestr("../escape.png", self.png)
        with self.assertRaises(ValueError):
            dl.install_archive(self.z, self.root, self.expected.copy())
        self.assertFalse((self.base / "escape.png").exists())

    def test_hash_mismatch(self):
        with patch.object(dl,'fetch', side_effect=AssertionError("network")):
            with self.assertRaises(ValueError):
                dl.get_archive(dict(self.item, sha256="0" * 64),self.cache)


if __name__ == "__main__":
    unittest.main()
