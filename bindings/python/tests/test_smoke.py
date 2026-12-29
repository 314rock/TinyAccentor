"""Exercise the installed wheel and both published models, not the source tree."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import requires
import os

from tinyaccent import Accentuator

MODELS = Path(__file__).resolve().parents[3] / "models"
FILES = ("tinyaccent-extended-v5.tacc", "tinyaccent-standard-v5.tacc")
FORMATS = ("acute", "plus-after", "plus-before", "ipa")
MOUNTAINS = "Високі гори вкриті білим снігом."
SUMMIT = "З вершини гори видно все місто."
LONG = "слово " * 70 + SUMMIT


class WheelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engines = [Accentuator(MODELS / name) for name in FILES]

    def test_extended_and_standard_context(self):
        for engine in self.engines:
            self.assertEqual(engine.accentuate(MOUNTAINS), "Висо́кі го́ри вкри́ті бі́лим сні́гом.")
            self.assertEqual(engine.accentuate(SUMMIT), "З верши́ни гори́ ви́дно все мі́сто.")

    def test_formats(self):
        expected = ("го́ри", "го+ри", "г+ори", "гˈори")
        for fmt, word in zip(FORMATS, expected):
            with self.subTest(format=fmt):
                self.assertIn(word, self.engines[0].accentuate(MOUNTAINS, format=fmt).split())
        with self.assertRaises(ValueError):
            self.engines[0].accentuate(MOUNTAINS, format="invalid")

    def test_passthrough(self):
        self.assertEqual(self.engines[0].accentuate(""), "")
        self.assertEqual(self.engines[0].accentuate(LONG).count(" "), LONG.count(" "))
        self.assertIn("’", self.engines[0].accentuate("У сім’ї добре."))
        self.assertIn("'", self.engines[0].accentuate("У сім’ї добре.", normalize_apostrophes=True))

    def test_errors(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.tacc"
            with self.assertRaises(FileNotFoundError):
                Accentuator(path)
            path.touch()
            with self.assertRaises(ValueError):
                Accentuator(str(path))

    def test_no_python_runtime_dependencies(self):
        self.assertFalse(requires("tinyaccent"))

    def test_reuse_across_threads(self):
        texts = (MOUNTAINS, SUMMIT, LONG, "Старий за́мок.")
        engine = self.engines[0]
        with ThreadPoolExecutor(4) as executor:
            actual = list(executor.map(engine.accentuate, texts))
        self.assertEqual(actual, [engine.accentuate(text) for text in texts])

    @unittest.skipUnless(os.environ.get("TINYACCENT_CLI"), "CLI path not supplied")
    def test_cli_parity(self):
        for name, engine in zip(FILES, self.engines):
            for text in (MOUNTAINS, SUMMIT, LONG, "У сім’ї добре.", "Старий за́мок."):
                for fmt in FORMATS:
                    for normalize in (False, True):
                        command = [os.environ["TINYACCENT_CLI"], "-m", str(MODELS / name),
                                   "--format", fmt]
                        if normalize:
                            command.append("--normalize-apostrophes")
                        want = subprocess.check_output(
                            [*command, text], encoding="utf-8"
                        ).rstrip("\r\n")
                        with self.subTest(model=name, text=text, format=fmt, normalize=normalize):
                            self.assertEqual(engine.accentuate(
                                text, format=fmt, normalize_apostrophes=normalize
                            ), want)


if __name__ == "__main__":
    unittest.main()
