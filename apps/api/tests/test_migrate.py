import os
import unittest
from uuid import uuid4

import psycopg
from psycopg import sql

from lexintel.config import get_settings
from lexintel.db.migrate import migrate, migration_files


class MigrationFileTests(unittest.TestCase):
    def test_files_are_numbered_and_ordered(self):
        names = [path.stem for path in migration_files()]
        self.assertEqual(names[0], "0001_baseline")
        self.assertEqual(names, sorted(names))
        self.assertTrue(all(name[:4].isdigit() and name[4] == "_" for name in names))


@unittest.skipUnless(os.getenv("LEXINTEL_INTEGRATION_TESTS") == "1", "requires a dedicated PostgreSQL database")
class MigrateTests(unittest.TestCase):
    def setUp(self):
        self.schema = f"migrate_{uuid4().hex[:12]}"

    def tearDown(self):
        with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self.schema)))

    def test_applies_each_migration_once(self):
        expected = [path.stem for path in migration_files()]
        self.assertEqual(migrate(schema=self.schema), expected)
        self.assertEqual(migrate(schema=self.schema), [])

    def test_baseline_is_a_no_op_on_an_existing_schema(self):
        # The integration database was created from the same SQL; applying it again must succeed.
        migrate(schema=self.schema)
        with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
            conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(self.schema)))
            conn.execute("DELETE FROM schema_migrations")
        self.assertEqual(migrate(schema=self.schema), [path.stem for path in migration_files()])
