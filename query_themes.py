#!/usr/bin/env python3
"""
Client helper to send new conspiracy / fiction theme swap suites to the warm
Plato's Key probe server (`http://127.0.0.1:8765`) on the Runpod GPU pod.
"""

from __future__ import annotations

import json
import sys
import urllib.request


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 query_themes.py <themes.json> [port=8765]", file=sys.stderr)
        sys.exit(1)

    themes_path = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
    with open(themes_path, "r") as f:
        suites = json.load(f)

    payload = json.dumps({"suites": suites, "max_new_tokens": 14}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/probe",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        out = json.loads(resp.read().decode("utf-8"))

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
