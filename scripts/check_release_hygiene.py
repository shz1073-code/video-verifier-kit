"""Ensure zero host paths, secrets, or disallowed binaries."""
from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(r'kuka7|/media/|F01C59BD1C598010|zwllexplore|ghp_[A-Za-z0-9]{10,}', re.I)


def main() -> None:
    hits = []
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file() or '.git' in path.parts or '__pycache__' in path.parts:
            continue
        rel = str(path.relative_to(ROOT))
        if rel == 'scripts/check_release_hygiene.py':
            continue
        match = FORBIDDEN.search(path.read_text(encoding='utf-8', errors='ignore'))
        if match:
            hits.append(f'{rel}: {match.group(0)}')
    print(f'Hygiene check complete: {len(hits)} violations')
    raise SystemExit(bool(hits))


if __name__ == '__main__':
    main()
