"""Add to a SWIG-generated stub the members that SWIG writes to roadrunner.py only.

SWIG's -pyi output omits the ``thisown`` property, the values of enums nested in a
class (``Config.MAX_OUTPUT_ROWS``), and everything defined in ``%pythoncode``. The
generated proxy module defines all of them, so they are read from it and declared in
the stub when it does not already do so. Signatures are copied as the proxy writes
them. It also drops a SWIG-written method that a later declaration of the same name
in the class replaces, such as the ``*args`` form that precedes ``%pythonstubcode``
overloads. Usage is ``complete_stub.py roadrunner.py roadrunner.pyi``.
"""

import ast
import copy
import sys
from pathlib import Path

COPIED_DECORATORS = {"property", "staticmethod", "classmethod"}


def is_public(name: str) -> bool:
    if name.startswith("__") and name.endswith("__"):
        return name != "__init__"
    return not name.startswith("_")


def is_copied_decorator(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id in COPIED_DECORATORS
    return isinstance(node, ast.Attribute) and node.attr in {"setter", "deleter"}


def stub_function(fn: ast.FunctionDef) -> list[str]:
    """Return the stub lines for a proxy function, without its body or defaults."""
    args = copy.deepcopy(fn.args)
    args.defaults = [ast.Constant(value=...) for _ in args.defaults]
    args.kw_defaults = [
        None if d is None else ast.Constant(value=...) for d in args.kw_defaults
    ]
    returns = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    lines = [f"@{ast.unparse(d)}" for d in fn.decorator_list if is_copied_decorator(d)]
    lines.append(f"def {fn.name}({ast.unparse(args)}){returns}: ...")
    return lines


def is_property_call(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "property"
    )


def class_members(cls: ast.ClassDef) -> dict[str, list[str]]:
    """Map each member name the proxy class defines to the stub lines declaring it."""
    members: dict[str, list[str]] = {}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and is_public(node.name):
            members.setdefault(node.name, []).extend(stub_function(node))
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
            if not isinstance(target, ast.Name):
                continue
            if target.id == "thisown":
                members[target.id] = [f"{target.id}: bool"]
            elif (
                isinstance(value, ast.Attribute)
                and isinstance(value.value, ast.Name)
                and value.value.id == "_roadrunner"
                and value.attr == f"{cls.name}_{target.id}"
            ):
                members[target.id] = [f"{target.id}: int"]
            elif is_property_call(value) and is_public(target.id):
                members[target.id] = [f"{target.id}: typing.Any"]
    return members


def declared_names(body: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for node in body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def insertion_line(cls: ast.ClassDef) -> int:
    """Return the line index after which new members go: after the class docstring."""
    first = cls.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
        return first.end_lineno or first.lineno
    return (
        min([first.lineno] + [d.lineno for d in getattr(first, "decorator_list", [])])
        - 1
    )


def is_overload(fn: ast.FunctionDef) -> bool:
    return any(
        ast.unparse(d) in {"overload", "typing.overload"} for d in fn.decorator_list
    )


def is_accessor(fn: ast.FunctionDef) -> bool:
    return any(
        ast.unparse(d) == "property" or ast.unparse(d).endswith((".setter", ".deleter"))
        for d in fn.decorator_list
    )


def written_by_swig(fn: ast.FunctionDef) -> bool:
    """Tell SWIG's declarations from hand-written ones: SWIG quotes every annotation."""
    args = fn.args
    annotated = [
        *(a.annotation for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]),
        fn.returns,
    ]
    return any(
        isinstance(a, ast.Constant) and isinstance(a.value, str) for a in annotated
    )


def imprecision(fn: ast.FunctionDef) -> tuple[bool, bool, bool]:
    """Rank a declaration: a hand-written one beats SWIG's, then *args and typing.Any lose."""
    return written_by_swig(fn), fn.args.vararg is not None, "Any" in ast.unparse(fn)


def superseded(body: list[ast.stmt]) -> list[ast.stmt]:
    """Return the functions of a class or module that another declaration replaces."""
    by_name: dict[str, list[ast.FunctionDef]] = {}
    for node in body:
        if isinstance(node, ast.FunctionDef):
            by_name.setdefault(node.name, []).append(node)
    dropped: list[ast.stmt] = []
    for defs in by_name.values():
        if len(defs) < 2 or any(is_accessor(d) for d in defs):
            continue
        if any(is_overload(d) for d in defs):
            dropped.extend(d for d in defs if not is_overload(d))
        else:
            keep = min(reversed(defs), key=imprecision)
            dropped.extend(d for d in defs if d is not keep)
    properties = {
        name for name, defs in by_name.items() if any(is_accessor(d) for d in defs)
    }
    dropped.extend(
        node
        for node in body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id in properties
    )
    return dropped


def scopes(tree: ast.Module) -> list[list[ast.stmt]]:
    """Return the module body and the body of each class."""
    return [tree.body, *(n.body for n in tree.body if isinstance(n, ast.ClassDef))]


def remove_superseded(text: str) -> tuple[str, int]:
    lines = text.split("\n")
    spans = sorted(
        (
            min([fn.lineno, *(d.lineno for d in getattr(fn, "decorator_list", []))])
            - 1,
            fn.end_lineno or fn.lineno,
        )
        for scope in scopes(ast.parse(text))
        for fn in superseded(scope)
    )
    for start, end in reversed(spans):
        del lines[start:end]
    return "\n".join(lines), len(spans)


def abstract_classes(proxy: ast.Module) -> set[str]:
    """Return the classes that SWIG gives no public constructor."""
    return {
        cls.name
        for cls in proxy.body
        if isinstance(cls, ast.ClassDef)
        for fn in cls.body
        if isinstance(fn, ast.FunctionDef)
        and fn.name == "__init__"
        and any(
            isinstance(n, ast.Raise) and "No constructor defined" in ast.unparse(n)
            for n in fn.body
        )
    }


def make_iterator_generic(text: str) -> str:
    """Make SwigPyIterator generic over the type _T that the typemaps annotate with."""
    return text.replace(
        "class SwigPyIterator(object):", "class SwigPyIterator(Generic[_T]):", 1
    )


def complete(proxy_path: Path, stub_path: Path) -> tuple[int, int]:
    """Return the number of declarations added to the stub and removed from it."""
    proxy = ast.parse(proxy_path.read_text(encoding="utf-8"))
    text, removed = remove_superseded(stub_path.read_text(encoding="utf-8"))
    stub = ast.parse(text)
    lines = text.split("\n")
    wanted = {
        c.name: class_members(c) for c in proxy.body if isinstance(c, ast.ClassDef)
    }
    abstract = abstract_classes(proxy)
    inserts: list[tuple[int, list[str]]] = []
    count = 0
    for cls in (n for n in stub.body if isinstance(n, ast.ClassDef)):
        have = declared_names(cls.body)
        new: list[str] = []
        for name, member in wanted.get(cls.name, {}).items():
            if name not in have:
                new.extend(f"    {line}" for line in member)
                count += 1
        if cls.name in abstract and "__init__" not in have:
            new.extend(["    @abstractmethod", "    def __init__(self) -> None: ..."])
            count += 1
        if new:
            inserts.append((insertion_line(cls), new))
    for at, new in sorted(inserts, reverse=True):
        lines[at:at] = new
    have = declared_names(stub.body)
    module_level = [
        stub_function(n)
        for n in proxy.body
        if isinstance(n, ast.FunctionDef) and is_public(n.name) and n.name not in have
    ]
    for member in module_level:
        lines.extend(["", *member])
        count += 1
    stub_path.write_text(make_iterator_generic("\n".join(lines)), encoding="utf-8")
    return count, removed


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    added, removed = complete(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"added {added} and removed {removed} stub declarations")
