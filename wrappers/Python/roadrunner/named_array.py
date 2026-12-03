"""NamedArray: a numpy ndarray that carries row and column names.

Also holds the factory that turns matrix memory handed over by the
compiled extension into numpy arrays without using the numpy C API.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from types import EllipsisType
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    SupportsIndex,
    TypeAlias,
    TypedDict,
    overload,
)

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    # NumPy's integer index type includes nested lists and array-like objects.
    from numpy._typing import _ArrayLikeInt_co

    _IndexArray: TypeAlias = npt.NDArray[np.integer[Any] | np.bool_]
    _Index: TypeAlias = SupportsIndex | slice | EllipsisType | _ArrayLikeInt_co | None

PICKLE_VERSION = 5
PICKLE_VERSION_KEY: Final = "_pickle_version"


class _PickleState(TypedDict):
    array: bytes
    nDims: int
    dim1: int
    dim2: int
    rownames: list[str]
    colnames: list[str]
    _pickle_version: int


def _format_table(
    rows_of_values: Iterable[Iterable[float]],
    rownames: Iterable[str],
    colnames: Iterable[str],
) -> str:
    """Render a 2D list of floats as a table with optional row and column names."""
    rnames = [str(s) for s in rownames]
    cnames = [str(s) for s in colnames]
    cells = [[format(v, "g") for v in row] for row in rows_of_values]
    nrows = len(cells)
    ncols = len(cells[0])

    row_name_width = max((len(s) for s in rnames), default=0) + 1

    col_widths = []
    for j in range(ncols):
        width = len(cnames[j]) + 1 if j < len(cnames) else 0
        for i in range(nrows):
            width = max(width, len(cells[i][j]) + 1)
        col_widths.append(width)

    lines = []
    if cnames:
        parts = []
        for j in range(ncols):
            name = cnames[j] if j < len(cnames) else ""
            width = (row_name_width + 2 if j == 0 else 0) + col_widths[j]
            parts.append(name.rjust(width) + ("," if j < ncols - 1 else ""))
        lines.append("".join(parts))

    for i in range(nrows):
        name = rnames[i] if i < len(rnames) else ""
        opener = " [" if i > 0 else "[["
        body = ",".join(cells[i][j].rjust(col_widths[j]) for j in range(ncols))
        closer = "]," if i < nrows - 1 else "]]"
        lines.append(name.ljust(row_name_width) + opener + body + closer)

    return "".join(line + "\n" for line in lines)


class NamedArray(np.ndarray):
    """An ndarray with ``rownames`` and ``colnames`` lists.

    A 2D NamedArray can be indexed by a row or column name, which returns a
    1D copy: ``arr["time"]``.
    """

    # Pickles refer to the class by this module path.
    __module__ = "roadrunner._roadrunner"

    def __array_finalize__(self, obj: npt.NDArray[Any] | None) -> None:
        self.rownames: list[str] = []
        self.colnames: list[str] = []

    @overload
    def __getitem__(self, key: _IndexArray | tuple[_IndexArray, ...]) -> NamedArray: ...
    @overload
    def __getitem__(self, key: SupportsIndex | tuple[SupportsIndex, ...]) -> Any: ...
    @overload
    def __getitem__(self, key: _Index | tuple[_Index, ...]) -> NamedArray: ...
    @overload
    def __getitem__(self, key: str) -> npt.NDArray[Any]: ...
    @overload
    def __getitem__(self, key: list[str]) -> npt.NDArray[np.void]: ...
    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str) and self.ndim == 2:
            plain = self.view(np.ndarray)
            if key in self.colnames:
                return plain[:, self.colnames.index(key)].copy()
            if key in self.rownames:
                return plain[self.rownames.index(key), :].copy()
        result = super().__getitem__(key)
        if isinstance(result, NamedArray) and result.ndim == 2 == self.ndim:
            keys = key if isinstance(key, tuple) else (key,)
            if len(keys) <= 2 and not any(k is None or k is Ellipsis for k in keys):
                row_key, col_key = (*keys, slice(None))[:2]
                result.rownames = self._names_after_indexing(self.rownames, 0, row_key)
                result.colnames = self._names_after_indexing(self.colnames, 1, col_key)
        return result

    def _names_after_indexing(self, names: list[str], axis: int, key: Any) -> list[str]:
        """Names that remain along ``axis`` after indexing it with ``key``."""
        if len(names) != self.shape[axis]:
            return []
        kept = np.arange(self.shape[axis])[key]
        return [names[i] for i in kept]

    def __array_function__(
        self,
        func: Callable[..., Any],
        types: Iterable[type],
        args: Iterable[Any],
        kwargs: Mapping[str, Any],
    ) -> Any:
        args = tuple(args)
        result = super().__array_function__(func, types, args, kwargs)
        if func is np.vstack:
            axis: Any = 0
        elif func is np.hstack:
            axis = 1
        elif func is np.concatenate:
            axis = kwargs.get("axis", args[1] if len(args) > 1 else 0)
        else:
            return result
        if (
            axis not in (0, 1, -1, -2)
            or not isinstance(result, np.ndarray)
            or result.ndim != 2
        ):
            return result

        arrays = args[0] if args else kwargs.get("tup", kwargs.get("arrays"))
        stacked_axis = axis % 2
        other_axis = 1 - stacked_axis

        stacked_names = [_axis_names(a, stacked_axis) for a in arrays]
        other_names = {
            tuple(names) for a in arrays if (names := _axis_names(a, other_axis))
        }
        if len(other_names) > 1:
            kind = "column" if other_axis == 1 else "row"
            raise ValueError(
                f"Cannot stack arrays with conflicting {kind} names: {sorted(other_names)}"
            )

        named = result.view(NamedArray)
        names: list[list[str]] = [[], []]
        if all(stacked_names):
            names[stacked_axis] = [name for part in stacked_names for name in part]
        if other_names:
            names[other_axis] = list(next(iter(other_names)))
        named.rownames, named.colnames = names
        return named

    def __str__(self) -> str:
        plain = self.view(np.ndarray)
        if plain.ndim != 2 or 0 in plain.shape or plain.dtype.kind != "f":
            return str(plain)
        return _format_table(plain.tolist(), self.rownames, self.colnames)

    __repr__ = __str__

    def __getstate__(self) -> _PickleState:
        if self.ndim not in (1, 2):
            raise ValueError(f"Unexpected number of dimensions {self.ndim}")
        return {
            "array": np.ascontiguousarray(self, dtype=np.float64).tobytes(),
            "nDims": self.ndim,
            "dim1": int(self.shape[0]),
            "dim2": int(self.shape[1]) if self.ndim == 2 else 0,
            "rownames": list(self.rownames),
            "colnames": list(self.colnames),
            PICKLE_VERSION_KEY: PICKLE_VERSION,
        }

    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[type[NamedArray], tuple[tuple[int, ...]], _PickleState, None, None]:
        state = self.__getstate__()
        return (type(self), (self.shape,), state, None, None)

    def __setstate__(self, state: object) -> None:
        if not isinstance(state, dict):
            raise ValueError("__setstate__ input object is not a dict")
        if PICKLE_VERSION_KEY not in state:
            raise KeyError(f"No '{PICKLE_VERSION_KEY}' in pickled data")
        if state[PICKLE_VERSION_KEY] != PICKLE_VERSION:
            raise ValueError(
                f"Pickle version mismatch. Got version {state[PICKLE_VERSION_KEY]} "
                f"but expected version {PICKLE_VERSION}."
            )

        data = state["array"]
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError(
                f"Cannot accept object of type {type(data).__name__}, expected a bytes object"
            )

        n_dims = state["nDims"]
        shape: tuple[int, ...]
        if n_dims == 1:
            shape = (state["dim1"],)
        elif n_dims == 2:
            shape = (state["dim1"], state["dim2"])
        else:
            raise ValueError(f"Unexpected number of dimensions {n_dims}")

        values = np.frombuffer(data, dtype=np.float64)
        if tuple(self.shape) != shape or values.size != int(np.prod(shape)):
            raise ValueError(
                f"State of shape {shape} does not fit an array of shape {self.shape}"
            )
        self[...] = values.reshape(shape)

        self.rownames = list(state["rownames"] or [])
        self.colnames = list(state["colnames"] or [])


def _axis_names(array: Any, axis: int) -> list[str]:
    """The names along ``axis`` of a 2D NamedArray, or an empty list if it has none.

    Raises ValueError if the names are neither empty nor one per row/column.
    """
    if not isinstance(array, NamedArray) or array.ndim != 2:
        return []
    names = list(array.rownames if axis == 0 else array.colnames)
    if names and len(names) != array.shape[axis]:
        kind = "row" if axis == 0 else "column"
        raise ValueError(
            f"Cannot stack an array with {len(names)} {kind} names but {array.shape[axis]} {kind}s"
        )
    return names


class _Buffer:
    """Exposes raw double memory to numpy and keeps its owner alive."""

    def __init__(self, address: int, shape: tuple[int, ...], owner: object) -> None:
        self.__array_interface__ = {
            "data": (address, False),
            "shape": tuple(shape),
            "typestr": np.dtype(np.float64).str,
            "version": 3,
        }
        self._owner = owner


def _wrap(
    address: int, shape: tuple[int, ...], owner: object, copy: bool
) -> npt.NDArray[np.float64]:
    if 0 in shape:
        return np.empty(shape, dtype=np.float64)
    buffer = _Buffer(address, shape, owner)
    if copy:
        return np.array(buffer, dtype=np.float64, copy=True)
    return np.asarray(buffer)


def matrix_to_array(
    address: int,
    rows: int,
    cols: int,
    rownames: Iterable[str],
    colnames: Sequence[str],
    copy: bool,
    named: bool,
    structured: bool = False,
    owner: object = None,
) -> NamedArray | npt.NDArray[np.float64] | npt.NDArray[np.void] | None:
    """Build a numpy array from a row-major block of doubles at ``address``.

    With ``copy`` false the array shares the memory and holds a reference to
    ``owner``. A single-column matrix without column names becomes a 1D
    ndarray. Otherwise the result is a NamedArray when ``named`` is true and
    a 2D ndarray when it is false. ``structured`` returns a 1D structured
    array with one float field per column name (always a copy).
    """
    if structured:
        if cols == 0:
            return None
        if cols != len(colnames):
            raise ValueError("column names size does not match matrix columns size")
        dtype = np.dtype([(str(name), "f8") for name in colnames])
        if rows == 0:
            return np.empty(0, dtype=dtype)
        values = _wrap(address, (rows, cols), owner, True)
        return values.view(dtype).reshape(rows)

    if cols == 1 and len(colnames) == 0:
        return _wrap(address, (rows,), owner, copy)

    array = _wrap(address, (rows, cols), owner, copy)
    if not named:
        return array

    result = array.view(NamedArray)
    result.rownames = list(rownames)
    result.colnames = list(colnames)
    return result
