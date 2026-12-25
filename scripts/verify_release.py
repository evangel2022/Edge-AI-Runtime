#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify SHA256SUMS.txt for an Edge AI Runtime release directory.

Usage: python verify_release.py <dir-containing-SHA256SUMS.txt>
Exits 0 only if every listed file exists and matches; prints missing/mismatch summary.
"""
from __future__ import annotations
import hashlib
import sys
from pathlib import Path


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    base = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    sums = base / "SHA256SUMS.txt"
    if not sums.is_file():
        print("missing SHA256SUMS.txt in", base)
        return 2
    bad = []
    n = 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        h, rel = line.split("  ", 1)
        n += 1
        p = base / rel
        if not p.is_file() or sha(p) != h:
            bad.append(rel)
    print(f"checked={n} bad={len(bad)}")
    for b in bad[:20]:
        print("BAD", b)
    return 0 if not bad and n else 1


if __name__ == "__main__":
    raise SystemExit(main())
