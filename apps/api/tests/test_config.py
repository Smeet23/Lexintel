import unittest
from pathlib import Path

from lexintel import config
from lexintel.config import Settings, get_settings


class SettingsTests(unittest.TestCase):
    def test_defaults_without_environment(self):
        settings = Settings.from_env({})
        self.assertEqual(settings, Settings())
        self.assertTrue(settings.metadata_model)

    def test_reads_environment(self):
        settings = Settings.from_env(
            {
                "DATABASE_URL": "postgresql://x/y",
                "LEXINTEL_STORAGE": "/tmp/files",
                "LEXINTEL_ANSWER_TIMEOUT": "5",
                "LEXINTEL_METADATA_MODEL": "0",
                "LEXINTEL_CODEX_CONCURRENCY": "4",
            }
        )
        self.assertEqual(settings.database_url, "postgresql://x/y")
        self.assertEqual(settings.storage, Path("/tmp/files"))
        self.assertEqual(settings.answer_timeout, 5.0)
        self.assertFalse(settings.metadata_model)
        self.assertEqual(settings.codex_concurrency, 4)

    def test_cors_origins_are_a_comma_separated_list(self):
        settings = Settings.from_env({"LEXINTEL_CORS_ORIGINS": "http://a.test, http://b.test,"})
        self.assertEqual(settings.cors_origins, ("http://a.test", "http://b.test"))

    def test_override_is_scoped(self):
        before = get_settings()
        with config.override(answer_url="http://model") as settings:
            self.assertEqual(get_settings().answer_url, "http://model")
            self.assertIs(get_settings(), settings)
        self.assertIs(get_settings(), before)
