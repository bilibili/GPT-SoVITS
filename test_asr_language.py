import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tools.asr.config import asr_dict


class ASRLanguageTests(unittest.TestCase):
    def test_auto_is_only_offered_for_detected_language_labels(self):
        for config in asr_dict.values():
            with self.subTest(config=config):
                if config["path"] == "funasr_asr.py":
                    self.assertNotIn("auto", config["lang"])
                elif config["path"] == "fasterwhisper_asr.py":
                    self.assertIn("auto", config["lang"])

    def test_funasr_rejects_auto_before_loading_and_exports_explicit_language(self):
        with patch.dict(sys.modules, {"funasr": Mock(), "modelscope": Mock()}):
            from tools.asr import funasr_asr

        with tempfile.TemporaryDirectory() as folder, patch.object(funasr_asr, "create_model") as load:
            audio = Path(folder) / "speaker"
            audio.mkdir()
            sample = audio / "one.wav"
            sample.touch()
            load.return_value.generate.return_value = [{"text": "hello"}]
            with self.assertRaisesRegex(ValueError, "auto"):
                funasr_asr.execute_asr(str(audio), folder, "large", "auto")
            load.assert_not_called()

            result = funasr_asr.execute_asr(str(audio), folder, "large", "en")
            self.assertEqual(Path(result).read_text(encoding="utf-8"), f"{sample}|speaker|EN|hello")
