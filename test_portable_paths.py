"""Check import paths without loading the web UI or model dependencies."""

import tempfile
import unittest
from pathlib import Path

from tools.portable_runtime import write_user_paths


class PortablePathTests(unittest.TestCase):
    paths = ("", "GPT_SoVITS/BigVGAN", "tools", "tools/asr", "GPT_SoVITS", "tools/uvr5")

    def test_moving_the_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "original"
            relative_site = Path("runtime/Lib/site-packages")
            site = root / relative_site
            site.mkdir(parents=True)
            write_user_paths(site, root)

            moved = root.rename(root.parent / "new location")
            site = moved / relative_site
            entries = (site / "users.pth").read_text().splitlines()
            self.assertEqual([(site / entry).resolve() for entry in entries], [moved / path for path in self.paths])

    def test_external_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            site = Path(tmp) / "other" / "site-packages"
            site.mkdir(parents=True)
            write_user_paths(site, root)

            entries = (site / "users.pth").read_text().splitlines()
            self.assertEqual([Path(entry) for entry in entries], [root / path for path in self.paths])
