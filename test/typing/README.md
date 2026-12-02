# Checking the Python bindings

SWIG writes `roadrunner.pyi`, the type stub for the Python API, whenever it
generates the bindings (`-pyi`). The wheel ships it alongside `py.typed` so type
checkers can discover it after installation. The types come from the C++
signatures. Where a binding converts a type, `roadrunner_typing.i` gives the
Python type with a `pytyping` typemap, and it declares the members that exist
only in the Python proxy (`simulate`, `load`, the `selections` properties) with
`%pythonstubcode`. `complete_stub.py` adds what SWIG's stub writer leaves out,
the `thisown` property, the values of enums nested in a class, such as
`Config.MAX_OUTPUT_ROWS`, and any public function or property that `%pythoncode`
defines and the stub lacks, by reading them from the generated `roadrunner.py`.
The last are declared with the proxy's own signature, untyped unless it is annotated.
It also drops a method SWIG wrote that a later declaration of the same name in the
class replaces, such as the `*args` form ahead of the `%pythonstubcode` overloads.
When changing a SWIG binding, check its typemap in `roadrunner.i` for the Python
argument and result types, and keep the `pytyping` typemap in
`roadrunner_typing.i` in step. For example, `simulate` returns a `NamedArray`
with column names, and model-specific attributes such as `runner.S1` resolve to
scalar values. Editing the typing file changes type checking and editor
completions without changing how the binding runs.

Native APIs without container conversions expose opaque SWIG handles, which
the stubs distinguish from Python lists and NumPy arrays. Matrix methods use
the default named-array configuration; disabling named matrices or enabling
structured simulation output changes the runtime array representation. A
nonempty `simulate(output_file=...)` returns a status string instead of an array.
SWIG gives every overload of a method one signature, so the overloaded methods of
`IntVector` and `DictionaryVector` are declared in `roadrunner_typing.i`.

Run the following from the repository root. SWIG only needs the version
header's declarations to generate the stub. The coverage check confirms that
every public name in the generated proxy is declared in the stub, and the
fixtures check the types inferred for valid calls and the diagnostics produced
for invalid calls.

```bash
uv venv .venv
source .venv/bin/activate
uv pip install numpy typing-extensions ty ruff pytest 'swig>=4.5.1'

bindings=wrappers/Python/roadrunner
generated=$(mktemp -d)
cp source/rrVersionInfo.h.in "$generated/rrVersionInfo.h"
swig -c++ -python -threads -doxygen -keyword -w511 -pyi \
    -I"$generated" -Isource -Iwrappers/Python/include -I"$bindings" \
    -o "$generated/roadrunner_wrap.cxx" "$bindings/roadrunner.i"
python "$bindings/complete_stub.py" "$generated/roadrunner.py" "$generated/roadrunner.pyi"
python test/typing/check_swig_coverage.py "$generated/roadrunner.py" \
    "$generated/roadrunner.pyi" --names-only --package-stub "$bindings/__init__.pyi"

package=$(mktemp -d)/roadrunner
mkdir -p "$package/stochastic"
cp "$generated/roadrunner.pyi" "$bindings"/{__init__.pyi,named_array.py,py.typed} "$package"
cp "$bindings"/stochastic/*.pyi "$package/stochastic"
ty check --python .venv --extra-search-path "$(dirname "$package")" test/typing \
    "$package/__init__.pyi" "$package/named_array.py" "$package/stochastic"
ruff check
ruff format --check
python -m pytest -q test/python/test_named_array_module.py
```
