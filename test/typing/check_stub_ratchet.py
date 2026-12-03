"""Fail when the generated stub gets less precise than the recorded baseline.

Counts three kinds of imprecision in a generated stub:
  any        annotations that mention typing.Any
  varargs    non-overload functions that take *args (collapsed SWIG overloads)
  swigtype   annotations that name an opaque SWIGTYPE_* handle

A count above the baseline fails. A count below it also fails until the baseline is lowered
with --update, so improvements are locked in.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

METRICS = ("any", "varargs", "swigtype")


def is_overload(func: ast.FunctionDef) -> bool:
    return any(
        (isinstance(d, ast.Name) and d.id == "overload")
        or (isinstance(d, ast.Attribute) and d.attr == "overload")
        for d in func.decorator_list
    )


def annotation_names(node: ast.expr | None) -> list[str]:
    """Return every name used in an annotation, parsing quoted annotations."""
    if node is None:
        return []
    names: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.append(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.append(sub.attr)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            try:
                names += annotation_names(ast.parse(sub.value, mode="eval").body)
            except SyntaxError:
                names += re.findall(r"[A-Za-z_]\w*", sub.value)
    return names


def annotations(tree: ast.Module) -> list[ast.expr | None]:
    result: list[ast.expr | None] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            result.append(node.annotation)
        elif isinstance(node, ast.FunctionDef):
            result.append(node.returns)
        elif isinstance(node, ast.AnnAssign):
            result.append(node.annotation)
        elif isinstance(node, ast.Assign):
            result.append(node.value)
    return result


def measure(stub: Path) -> dict[str, int]:
    tree = ast.parse(stub.read_text(encoding="utf-8"))
    names = [name for node in annotations(tree) for name in annotation_names(node)]
    return {
        "any": names.count("Any"),
        "varargs": sum(
            isinstance(n, ast.FunctionDef)
            and n.args.vararg is not None
            and not is_overload(n)
            for n in ast.walk(tree)
        ),
        "swigtype": sum(name.startswith("SWIGTYPE_") for name in names),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stub", type=Path, help="generated roadrunner.pyi")
    parser.add_argument("baseline", type=Path, help="JSON file with the allowed counts")
    parser.add_argument(
        "--update", action="store_true", help="write the current counts"
    )
    args = parser.parse_args()

    current = measure(args.stub)
    if args.update:
        args.baseline.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.baseline}: {current}")
        return 0

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    status = 0
    for metric in METRICS:
        now, allowed = current[metric], baseline[metric]
        if now > allowed:
            print(f"{metric}: {now} is above the baseline of {allowed}")
            status = 1
        elif now < allowed:
            print(
                f"{metric}: {now} is below the baseline of {allowed}; rerun with --update"
            )
            status = 1
        else:
            print(f"{metric}: {now} (baseline {allowed})")
    return status


if __name__ == "__main__":
    sys.exit(main())
