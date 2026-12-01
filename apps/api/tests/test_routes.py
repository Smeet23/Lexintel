"""Fail when an HTTP route is added, removed or renamed without updating routes.txt.

Regenerate the snapshot with: python -m tests.test_routes
"""

import unittest
from pathlib import Path

from lexintel_ingest.api import app

SNAPSHOT = Path(__file__).with_name("routes.txt")


def current_routes() -> list[str]:
    # The OpenAPI schema lists routes from included routers too, which app.routes nests.
    paths = app.openapi()["paths"]
    return sorted(f"{method.upper()} {path}" for path, operations in paths.items() for method in operations)


class RouteSnapshotTest(unittest.TestCase):
    def test_routes_match_snapshot(self):
        self.assertEqual(SNAPSHOT.read_text().splitlines(), current_routes())


if __name__ == "__main__":
    SNAPSHOT.write_text("\n".join(current_routes()) + "\n")
