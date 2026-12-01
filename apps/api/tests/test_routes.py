"""Fail when an HTTP route is added, removed or renamed without updating routes.txt.

Regenerate the snapshot with: python -m tests.test_routes
"""

import unittest
from pathlib import Path

from lexintel.http.app import app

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


class ResponseModelTest(unittest.TestCase):
    # Streams and file downloads have no JSON body to describe.
    UNTYPED = {
        "GET /matters/{matter_id}/progress",
        "GET /matters/{matter_id}/documents/{document_id}/download",
        "GET /matters/{matter_id}/documents/{document_id}/preview",
    }

    def test_every_json_route_declares_its_response(self):
        missing = []
        for path, operations in app.openapi()["paths"].items():
            for method, operation in operations.items():
                route = f"{method.upper()} {path}"
                success = next(code for code in operation["responses"] if code.startswith("2"))
                schema = operation["responses"][success].get("content", {}).get("application/json", {}).get("schema")
                if route not in self.UNTYPED and not schema:
                    missing.append(route)
        self.assertEqual(missing, [])
