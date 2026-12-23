"""Enforce clean Python style (<=100 cols, 0 semicolons, full type annotations)."""
from __future__ import annotations

import ast
import io
from pathlib import Path
import tokenize

ROOT = Path(__file__).resolve().parents[1]


def source_errors(text: str, name: str) -> list[str]:
    errors = []
    tree = ast.parse(text, filename=name)
    tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    comments = {t.start[0]: t.start[1] for t in tokens if t.type == tokenize.COMMENT}
    for num, line in enumerate(text.splitlines(), 1):
        c_only = num in comments and len(line[:comments[num]].rstrip()) <= 100
        if len(line) > 100 and not (c_only or 'http://' in line or 'https://' in line):
            errors.append(f'{name}:{num}: >100 chars')
    for tok in tokens:
        if tok.type == tokenize.OP and tok.string == ';':
            errors.append(f'{name}:{tok.start[0]}: semicolon')
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        args += [a for a in (node.args.vararg, node.args.kwarg) if a is not None]
        missing = [a.arg for a in args if a.arg not in ('self', 'cls') and a.annotation is None]
        if missing or node.returns is None:
            errors.append(f'{name}:{node.lineno}: missing annotations {missing}')
    return errors


def main() -> None:
    paths = [p for sub in ('video_verifier_kit', 'tests', 'scripts')
             if (ROOT / sub).exists()
             for p in sorted((ROOT / sub).rglob('*.py'))]
    errors = [e for p in paths for e in source_errors(p.read_text(encoding='utf-8'), str(p))]
    for err in errors:
        print(err)
    print(f'Checked {len(paths)} Python files, {len(errors)} violations')
    raise SystemExit(bool(errors))


if __name__ == '__main__':
    main()
