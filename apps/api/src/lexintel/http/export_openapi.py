"""Write the API's OpenAPI schema as JSON, for the frontend type generator (pnpm gen:api)."""

import json
import sys

from lexintel.http.app import app


def main() -> None:
    json.dump(app.openapi(), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
