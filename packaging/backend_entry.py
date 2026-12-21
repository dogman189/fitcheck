"""Frozen backend entry: the same uvicorn server electron/main.js expects.

uvicorn.run logs its ready line to stderr ("Uvicorn running on
http://127.0.0.1:<port>"), the contract electron/backend_stream.js watches —
the packaged app needs no separate readiness machinery.
"""

import uvicorn


def main() -> None:
    uvicorn.run("backend.main:app", host="127.0.0.1", port=0)


if __name__ == "__main__":
    main()
