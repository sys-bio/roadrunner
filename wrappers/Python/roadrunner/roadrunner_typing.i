// Python type hints.
//
// roadrunner.pyi is written by SWIG (-pyi) from the C++ signatures. This file supplies
// what SWIG cannot work out itself: the Python types produced by the custom typemaps in
// roadrunner.i, and the declarations for members that are not part of the C++ API.

%feature("python:annotations", "typing");

%pythonstubbegin %{
from abc import abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Generic, Literal, NoReturn, Protocol, TypeAlias, TypeVar, overload

import numpy as np
from numpy.typing import NDArray

from .named_array import NamedArray as NamedArray

_T = TypeVar("_T")


class _VectorLike(Protocol):
    """A sized, indexable, iterable object of numbers, such as a list, tuple, ndarray or pandas.Series."""

    def __len__(self) -> int: ...
    def __getitem__(self, key: int, /) -> float: ...
    def __iter__(self) -> Iterator[float]: ...


# What a setting reads back as, and what it can be set from: the conversion accepts any numeric
# sequence or array, and NumPy scalars.
_Setting: TypeAlias = str | bool | int | float | list[float] | None
_SettingInput: TypeAlias = (
    str
    | bool
    | int
    | float
    | np.bool_
    | np.integer
    | np.floating
    | _VectorLike
    | NDArray[np.floating | np.integer | np.bool_]
    | None
)
_DictionaryLike: TypeAlias = Dictionary | Mapping[str, _SettingInput]
_FloatArray: TypeAlias = NDArray[np.float64]
_ComplexArray: TypeAlias = NDArray[np.complex128]
_FloatArrayLike: TypeAlias = Sequence[float] | NDArray[np.floating | np.integer | np.bool_]
_IntArrayLike: TypeAlias = Sequence[int] | NDArray[np.integer] | IntVector
_SensitivityResult: TypeAlias = tuple[_FloatArray, _FloatArray, list[str], list[str]]
_EventCallback: TypeAlias = Callable[[ExecutableModel, int, str], int | None]
_IntegratorCallback: TypeAlias = Callable[[Integrator, ExecutableModel, float], int | None]

# SWIG pointer handle for native APIs without a Python container conversion.
class _SwigPointer(Protocol):
    def own(self, flag: bool = ..., /) -> bool: ...
%}

// Any wrapped pointer or reference is typed as its proxy class.
%typemap(pytyping) SWIGTYPE *, SWIGTYPE & "$pytypename"
%typemap(pytyping) SWIGTYPE "$pytypename"
%typemap(pytyping) PyObject * "typing.Any"

// Results that SWIG converts to numpy arrays, dictionaries and lists.
%typemap(pytyping) ls::DoubleMatrix, const ls::DoubleMatrix*, ls::DoubleMatrix*, DoubleMatrix*, const DoubleMatrix*, rr::Matrix<double> "NamedArray"
%typemap(pytyping) rr::Matrix3D<double, double> "_SensitivityResult"
%typemap(pytyping) std::vector<double> "_FloatArray"
%typemap(pytyping) std::vector<std::complex<double>> "_ComplexArray"
%typemap(pytyping, out="_Setting") rr::Setting, const rr::Setting& "_SettingInput"
%typemap(pytyping, out="dict[str, _Setting]") std::unordered_map< std::string, rr::Setting>, std::unordered_map< std::string, rr::Setting>& "Mapping[str, _SettingInput]"
%typemap(pytyping) std::unordered_map< std::string, double> "dict[str, float]"
%typemap(pytyping, out="Dictionary") const rr::Dictionary*, const Dictionary* "_DictionaryLike | None"
%typemap(pytyping, out="tuple[str, ...]") std::vector<std::string> "Sequence[str]"
%typemap(pytyping) std::list<std::string> "list[str]"
// Result types declared in roadrunner.i for getters that build the Python object directly.
%typemap(pytyping) rr_FloatArray "_FloatArray"
%typemap(pytyping) rr_StrList "list[str]"
%typemap(pytyping) const std::vector<std::string>&, std::vector<std::string> const & "Sequence[str]"
%typemap(pytyping) std::unique_ptr<rr::RoadRunner> "RoadRunner"
%typemap(pytyping) std::vector<rr::RoadRunner*> "list[RoadRunner]"
%typemap(pytyping) std::vector<std::pair<std::string, rr::RoadRunner*>> "list[tuple[str, RoadRunner]]"
// Results and parameters whose Python type is narrower than their C++ type.
%typemap(pytyping) rr::Integrator* makeIntegrator, Integrator* makeIntegrator "Integrator | None"
%typemap(pytyping) rr::SteadyStateSolver* makeSteadyStateSolver, SteadyStateSolver* makeSteadyStateSolver "SteadyStateSolver | None"
%typemap(pytyping) rr::SensitivitySolver* makeSensitivitySolver, SensitivitySolver* makeSensitivitySolver "SensitivitySolver | None"
%typemap(pytyping) const ls::DoubleMatrix* getSimulationData, const DoubleMatrix* getSimulationData "NamedArray | None"
%typemap(pytyping) rr::Setting hasValue, Setting hasValue "bool"
// Opaque native handles that have no Python container conversion.
%typemap(pytyping) N_Vector, SUNNonlinearSolver, Setting::TypeId, rr::Solver::DisplayNameMap, rr::Solver::HintMap, rr::Solver::DescriptionMap, std::vector<rr::LoadSBMLOptions::LLVM_BACKEND_VALUES>, std::vector<rr::LoadSBMLOptions::LLJIT_OPTIMIZATION_LEVELS> "_SwigPointer"
// Raw pointers and references to native types that have no Python class.
%typemap(pytyping) double *, const double *, unsigned char *, std::list<std::string> &, std::vector<unsigned char> &, std::ostream *, std::ostream &, N_Vector *, Registrable *, rr::EventListenerPtr, rr::IntegratorListenerPtr "_SwigPointer"
%typemap(pytyping) void * "_SwigPointer | None"
// roadrunner.i converts std::stringstream* to and from Python bytes.
%typemap(pytyping) std::stringstream *, const std::stringstream *, std::stringstream *&, const std::stringstream *& "bytes"
// libsbml objects come from the separate libsbml module.
%typemap(pytyping) libsbml::SBMLDocument *, const libsbml::SBMLDocument * "object"
%typemap(pytyping) const rr::PyIntegratorListenerPtr & "PyIntegratorListener | None"
%typemap(pytyping) rr::PyIntegratorListenerPtr "PyIntegratorListener | None"
// Iterators and allocators of the wrapped vectors.
%typemap(pytyping) std::vector<int>::iterator, std::vector<int>::reverse_iterator "SwigPyIterator[int]"
%typemap(pytyping) std::vector<const rr::Dictionary*>::iterator, std::vector<const rr::Dictionary*>::reverse_iterator "SwigPyIterator[Dictionary | None]"
// The elements are plain pointers: a dict is not converted to one, and one can be null.
%typemap(pytyping) std::vector<const rr::Dictionary*>::value_type "Dictionary | None"
%typemap(pytyping) std::vector<int>::allocator_type, std::vector<const rr::Dictionary*>::allocator_type "_SwigPointer"
%typemap(pytyping) swig::SwigPyIterator *, swig::SwigPyIterator &, const swig::SwigPyIterator & "SwigPyIterator[_T]"
%typemap(pytyping) swig::SwigPyIterator * std::vector<int>::iterator "SwigPyIterator[int]"
%typemap(pytyping) swig::SwigPyIterator * std::vector<const rr::Dictionary*>::iterator "SwigPyIterator[Dictionary | None]"
// Raw Python objects built by the %extend methods in roadrunner.i.
%typemap(pytyping) PyObject* copy "SimulateOptions"
%typemap(pytyping) PyObject* _simulate "NamedArray"
%typemap(pytyping) PyObject* _getIds, PyObject* _getSelections, PyObject* _getSteadyStateSelections "list[str]"
%typemap(pytyping) PyObject* _getTimes, PyObject* list "list[float]"
%typemap(pytyping) PyObject* getOnTrigger, PyObject* getOnAssignment "_EventCallback | None"
%typemap(pytyping) PyObject* getOnTimeStep, PyObject* getOnEvent "_IntegratorCallback | None"

%typemap(pytyping) std::vector<double>&, const std::vector<double>& "_SwigPointer"
%typemap(pytyping) const char* key "str"
%typemap(pytyping) PyObject* __contains__ "bool"
%typemap(pytyping) PyObject* __getitem__ "_Setting"
%typemap(pytyping) PyObject* __setitem__ "None"
%typemap(pytyping, out="_Setting") PyObject* value "_SettingInput"
%typemap(pytyping) PyObject* swig::SwigPyIterator::value, PyObject* swig::SwigPyIterator::next, PyObject* swig::SwigPyIterator::previous, PyObject* swig::SwigPyIterator::__next__ "_T"
%typemap(pytyping) PyObject* keys "list[str]"
%typemap(pytyping) PyObject* values "list[_Setting]"
%typemap(pytyping) PyObject* items "list[tuple[str, _Setting]]"
%typemap(pytyping) (size_t len, int const *indx), (size_t leni, int const *indx) "_IntArrayLike"
%typemap(pytyping) (size_t len, double const *values), (size_t lenv, const double *values) "_FloatArrayLike"

// The container proxies are overloaded; SWIG gives one signature to all overloads, so
// their annotations are written out below.
%feature("python:annotations", "0") std::vector< int >::__getitem__;
%feature("python:annotations", "0") std::vector< int >::__setitem__;
%feature("python:annotations", "0") std::vector< int >::__delitem__;
%feature("python:annotations", "0") std::vector< int >::__init__;
%feature("python:annotations", "0") std::vector< int >::swap;
%feature("python:annotations", "0") std::vector< int >::pop;
%feature("python:annotations", "0") std::vector< int >::append;
%feature("python:annotations", "0") std::vector< rr::Dictionary const * >::__getitem__;
%feature("python:annotations", "0") std::vector< rr::Dictionary const * >::__setitem__;
%feature("python:annotations", "0") std::vector< rr::Dictionary const * >::__delitem__;
%feature("python:annotations", "0") std::vector< rr::Dictionary const * >::__init__;
%feature("python:annotations", "0") std::vector< rr::Dictionary const * >::swap;
%feature("python:annotations", "0") std::vector< rr::Dictionary const * >::pop;
%feature("python:annotations", "0") std::vector< rr::Dictionary const * >::append;

// Members that exist only in the Python proxy (%pythoncode), so SWIG cannot see them.
%extend rr::SimulateOptions {
%pythonstubcode %{
    @property
    def times(self) -> list[float]: ...
    @times.setter
    def times(self, value: Iterable[float]) -> None: ...
    def getListener(self) -> NoReturn: ...
    def setListener(self, listener: PyIntegratorListener | None) -> NoReturn: ...
%}
}

%extend rr::ExecutableModel {
%pythonstubcode %{
    def getAllTimeCourseComponentIds(self) -> list[str]: ...
    def keys(self, types: int = ...) -> list[str]: ...
    def values(self, types: int = ...) -> list[float]: ...
    def items(self, types: int = ...) -> list[tuple[str, float]]: ...
    def __len__(self) -> int: ...
    def iteritems(self, types: int = ...) -> Iterator[tuple[str, float]]: ...
    def iterkeys(self, types: int = ...) -> Iterator[str]: ...
    def itervalues(self, types: int = ...) -> Iterator[float]: ...
%}
}

%extend rr::RoadRunner {
%pythonstubcode %{
    @property
    def selections(self) -> list[str]: ...
    @selections.setter
    def selections(self, value: Sequence[str]) -> None: ...
    @property
    def timeCourseSelections(self) -> list[str]: ...
    @timeCourseSelections.setter
    def timeCourseSelections(self, value: Sequence[str]) -> None: ...
    @property
    def steadyStateSelections(self) -> list[str]: ...
    @steadyStateSelections.setter
    def steadyStateSelections(self, value: Sequence[str]) -> None: ...
    conservedMoietyAnalysis: bool
    @property
    def model(self) -> ExecutableModel | None: ...
    @property
    def integrator(self) -> Integrator: ...
    @integrator.setter
    def integrator(self, value: str) -> None: ...
    diffstep: float
    steadyStateThresh: float
    def __getattr__(self, name: str) -> float: ...
    def __setattr__(self, name: str, value: object) -> None: ...
    def __dir__(self) -> list[str]: ...
    def getValue(self, sel: str, /) -> float | complex: ...
    @overload
    def setValues(self, keysOrDict: dict[str, float], values: None = ...) -> None: ...
    @overload
    def setValues(self, keysOrDict: Iterable[str], values: Iterable[float]) -> None: ...
    def getModel(self) -> ExecutableModel | None: ...
    def __getstate__(self) -> bytes: ...
    def __setstate__(self, state: bytes) -> None: ...
    def load(
        self, uriOrSBML: str, options: _DictionaryLike | None = ..., /
    ) -> None: ...
    def loadState(self, filename: str) -> None: ...
    def loadStateS(self, state: bytes) -> None: ...
    def keys(self, types: int = ...) -> list[str]: ...
    def getIds(self, types: int = ...) -> list[str]: ...
    def values(self, types: int = ...) -> list[float | complex]: ...
    def items(self, types: int = ...) -> list[tuple[str, float | complex]]: ...
    def __len__(self) -> int: ...
    def iteritems(self, types: int = ...) -> Iterator[tuple[str, float | complex]]: ...
    def iterkeys(self, types: int = ...) -> Iterator[str]: ...
    def itervalues(self, types: int = ...) -> Iterator[float | complex]: ...
    @overload
    def simulate(
        self,
        start: float | None = ...,
        end: float | None = ...,
        points: int | list[str] | None = ...,
        selections: Sequence[str] | None = ...,
        output_file: Literal[""] | None = ...,
        steps: int | None = ...,
        times: Iterable[float] | None = ...,
    ) -> NamedArray: ...
    @overload
    def simulate(
        self,
        start: float | None = ...,
        end: float | None = ...,
        points: int | list[str] | None = ...,
        selections: Sequence[str] | None = ...,
        output_file: str | None = ...,
        steps: int | None = ...,
        times: Iterable[float] | None = ...,
    ) -> NamedArray | str: ...
    def resetToOrigin(self) -> None: ...
    def resetAll(self) -> None: ...
    def resetParameter(self) -> None: ...
    def getAvailableIntegrators(self) -> tuple[str, ...]: ...
    def plot(
        self, result: NamedArray | None = ..., loc: str = ..., show: bool = ...
    ) -> list[list[object]]: ...
    def plotLegend(self) -> None: ...
    def showPlot(self) -> None: ...
    def getIndependentFloatingSpeciesIds(self) -> list[str]: ...
    def getDependentFloatingSpeciesIds(self) -> list[str]: ...
    def getReactionRates(self) -> _FloatArray: ...
    def setIntegratorSetting(
        self, integratorName: str, settingName: str, value: _SettingInput
    ) -> None: ...
    @property
    def steadyStateSolver(self) -> SteadyStateSolver: ...
    @steadyStateSolver.setter
    def steadyStateSolver(self, v: str) -> None: ...
    def addParameter(
        self, pid: str, value: float, forceRegenerate: bool = ..., /
    ) -> None: ...
    def addSpecies(
        self,
        sid: str,
        compartment: str,
        initAmount: float = ...,
        initConcentration: float = ...,
        hasOnlySubstanceUnits: bool = ...,
        boundaryCondition: bool = ...,
        substanceUnits: str = ...,
        forceRegenerate: bool = ...,
    ) -> None: ...
    def addSpeciesAmount(
        self,
        sid: str,
        compartment: str,
        initAmount: float = ...,
        hasOnlySubstanceUnits: bool = ...,
        boundaryCondition: bool = ...,
        substanceUnits: str = ...,
        forceRegenerate: bool = ...,
    ) -> None: ...
    def addSpeciesConcentration(
        self,
        sid: str,
        compartment: str,
        initConcentration: float = ...,
        hasOnlySubstanceUnits: bool = ...,
        boundaryCondition: bool = ...,
        substanceUnits: str = ...,
        forceRegenerate: bool = ...,
    ) -> None: ...
    def addCompartment(
        self, cid: str, initVolume: float, forceRegenerate: bool = ..., /
    ) -> None: ...
    def getNumIndFloatingSpecies(self) -> int: ...
    def getNumDepFloatingSpecies(self) -> int: ...
    @overload
    def addReaction(
        self,
        rid: str,
        reactants: Sequence[str],
        products: Sequence[str],
        kineticLaw: str,
        forceRegenerate: bool = ...,
        /,
    ) -> None: ...
    @overload
    def addReaction(self, sbmlRep: str, forceRegenerate: bool = ..., /) -> None: ...
%}
}

%extend rr::RoadRunnerMap {
%pythonstubcode %{
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def __contains__(self, key: str) -> bool: ...
    def __setitem__(self, key: str, rr: str) -> None: ...
    def __iter__(self) -> RoadRunnerMap: ...
    def __next__(self) -> str: ...
%}
}

%extend rr::Solver {
%pythonstubcode %{
    def __dir__(self) -> list[str]: ...
    def __getattr__(self, name: str) -> _Setting: ...
    def __setattr__(self, name: str, value: object) -> None: ...
    def getSetting(self, k: str) -> _Setting: ...
    def setSetting(self, k: str, v: _SettingInput) -> None: ...
    def setValues(self, keys: Iterable[str], values: Iterable[_SettingInput]) -> None: ...
%}
}

%extend rr::Integrator {
%pythonstubcode %{
    listener: _SwigPointer | None
    def getListener(self) -> _SwigPointer: ...
    def __dir__(self) -> list[str]: ...
    def __getattr__(self, name: str) -> _Setting: ...
    def __setattr__(self, name: str, value: object) -> None: ...
    def __repr__(self) -> str: ...
    def getSetting(self, k: str) -> _Setting: ...
    def setSetting(self, k: str, v: _SettingInput) -> None: ...
%}
}

%extend rr::SteadyStateSolver {
%pythonstubcode %{
    def __dir__(self) -> list[str]: ...
    def __getattr__(self, name: str) -> _Setting: ...
    def __setattr__(self, name: str, value: object) -> None: ...
    def __repr__(self) -> str: ...
    def getSetting(self, k: str) -> _Setting: ...
    def setSetting(self, k: str, v: _SettingInput) -> None: ...
%}
}

%extend rr::PyEventListener {
%pythonstubcode %{
    onTrigger: _EventCallback | None
    onAssignment: _EventCallback | None
    def setOnTrigger(self, py: _EventCallback | None) -> None: ...
    def setOnAssignment(self, py: _EventCallback | None) -> None: ...
%}
}

%extend rr::PyIntegratorListener {
%pythonstubcode %{
    onTimeStep: _IntegratorCallback | None
    onEvent: _IntegratorCallback | None
    def setOnTimeStep(self, py: _IntegratorCallback | None) -> None: ...
    def setOnEvent(self, py: _IntegratorCallback | None) -> None: ...
%}
}

%extend std::vector<int> {
%pythonstubcode %{
    def __iter__(self) -> Iterator[int]: ...
    def __nonzero__(self) -> bool: ...
    def __getslice__(self, i: int, j: int) -> IntVector: ...
    @overload
    def __setslice__(self, i: int, j: int, /) -> None: ...
    @overload
    def __setslice__(self, i: int, j: int, v: Sequence[int] | IntVector, /) -> None: ...
    def __delslice__(self, i: int, j: int) -> None: ...
%}
}

%extend std::vector<const rr::Dictionary*> {
%pythonstubcode %{
    def __iter__(self) -> Iterator[Dictionary | None]: ...
    def __nonzero__(self) -> bool: ...
    def __getslice__(self, i: int, j: int) -> DictionaryVector: ...
    @overload
    def __setslice__(self, i: int, j: int, /) -> None: ...
    @overload
    def __setslice__(
        self, i: int, j: int, v: Sequence[Dictionary | None] | DictionaryVector, /
    ) -> None: ...
    def __delslice__(self, i: int, j: int) -> None: ...
%}
}

%extend std::vector<int> {
%pythonstubcode %{
    @overload
    def __delitem__(self, i: int, /) -> None: ...
    @overload
    def __delitem__(self, index: slice, /) -> None: ...
    @overload
    def __getitem__(self, index: slice, /) -> IntVector: ...
    @overload
    def __getitem__(self, i: int, /) -> int: ...
    @overload
    def __setitem__(self, index: slice, v: Sequence[int] | IntVector, /) -> None: ...
    @overload
    def __setitem__(self, index: slice, /) -> None: ...
    @overload
    def __setitem__(self, i: int, x: int, /) -> None: ...
    def pop(self) -> int: ...
    def append(self, x: int) -> None: ...
    def swap(self, v: IntVector) -> None: ...
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(self, other: Sequence[int] | IntVector, /) -> None: ...
    @overload
    def __init__(self, size: int, /) -> None: ...
    @overload
    def __init__(self, size: int, value: int, /) -> None: ...
%}
}

%extend std::vector<rr::Dictionary const *> {
%pythonstubcode %{
    @overload
    def __delitem__(self, i: int, /) -> None: ...
    @overload
    def __delitem__(self, index: slice, /) -> None: ...
    @overload
    def __getitem__(self, index: slice, /) -> DictionaryVector: ...
    @overload
    def __getitem__(self, i: int, /) -> Dictionary | None: ...
    @overload
    def __setitem__(
        self, index: slice, v: Sequence[Dictionary | None] | DictionaryVector, /
    ) -> None: ...
    @overload
    def __setitem__(self, index: slice, /) -> None: ...
    @overload
    def __setitem__(self, i: int, x: Dictionary | None, /) -> None: ...
    def pop(self) -> Dictionary | None: ...
    def append(self, x: Dictionary | None) -> None: ...
    def swap(self, v: DictionaryVector) -> None: ...
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(
        self, other: Sequence[Dictionary | None] | DictionaryVector, /
    ) -> None: ...
    @overload
    def __init__(self, size: int, /) -> None: ...
    @overload
    def __init__(self, size: int, value: Dictionary | None, /) -> None: ...
%}
}

// Module-level names defined in the Python proxy.
%pythonstubcode %{
integrators: list[str]
steadyStateSolvers: list[str]
solvers: list[str]

def plotTimeSeriesSens(
    time: _FloatArray,
    sens: _FloatArray,
    rownames: Sequence[str],
    colnames: Sequence[str],
    ncol: int = ...,
    fname: str | None = ...,
) -> None: ...
%}

// These members read differently from how they are written: plist and whichParameters
// read as tuples but accept any sequence, and p, pbar and globalParameterMap read as opaque
// native pointers but are set from a sequence or a dict, or from that same pointer.
%feature("python:annotations", "0") rr::ForwardSensitivitySolver::plist;
%feature("python:annotations", "0") rr::ForwardSensitivitySolver::whichParameters;
%feature("python:annotations", "0") rr::ForwardSensitivitySolver::p;
%feature("python:annotations", "0") rr::ForwardSensitivitySolver::pbar;
%feature("python:annotations", "0") rr::ForwardSensitivitySolver::globalParameterMap;
%extend rr::ForwardSensitivitySolver {
%pythonstubcode %{
    @property
    def plist(self) -> tuple[int, ...]: ...
    @plist.setter
    def plist(self, value: Sequence[int] | IntVector) -> None: ...
    @property
    def whichParameters(self) -> tuple[str, ...]: ...
    @whichParameters.setter
    def whichParameters(self, value: Sequence[str]) -> None: ...
    @property
    def p(self) -> _SwigPointer: ...
    @p.setter
    def p(self, value: Sequence[float] | _SwigPointer) -> None: ...
    @property
    def pbar(self) -> _SwigPointer: ...
    @pbar.setter
    def pbar(self, value: Sequence[float] | _SwigPointer) -> None: ...
    @property
    def globalParameterMap(self) -> _SwigPointer: ...
    @globalParameterMap.setter
    def globalParameterMap(self, value: dict[str, float] | _SwigPointer) -> None: ...
%}
}

// These members also read as tuples (and, for Solver.settings, a dict) but are written from any
// sequence, so a single attribute annotation would let callers mutate what they read.
%feature("python:annotations", "0") rr::SimulateOptions::variables;
%feature("python:annotations", "0") rr::SimulateOptions::amounts;
%feature("python:annotations", "0") rr::SimulateOptions::concentrations;
%feature("python:annotations", "0") rr::Solver::settings;
%feature("python:annotations", "0") rr::Solver::sorted_settings;
%extend rr::SimulateOptions {
%pythonstubcode %{
    @property
    def variables(self) -> tuple[str, ...]: ...
    @variables.setter
    def variables(self, value: Sequence[str]) -> None: ...
    @property
    def amounts(self) -> tuple[str, ...]: ...
    @amounts.setter
    def amounts(self, value: Sequence[str]) -> None: ...
    @property
    def concentrations(self) -> tuple[str, ...]: ...
    @concentrations.setter
    def concentrations(self, value: Sequence[str]) -> None: ...
%}
}
%extend rr::Solver {
%pythonstubcode %{
    @property
    def settings(self) -> dict[str, _Setting]: ...
    @settings.setter
    def settings(self, value: Mapping[str, _SettingInput]) -> None: ...
    @property
    def sorted_settings(self) -> tuple[str, ...]: ...
    @sorted_settings.setter
    def sorted_settings(self, value: Sequence[str]) -> None: ...
%}
}

%extend swig::SwigPyIterator {
%pythonstubcode %{
    def next(self) -> _T: ...
    def __eq__(self, x: object) -> bool: ...
    def __ne__(self, x: object) -> bool: ...
    def __iter__(self) -> SwigPyIterator[_T]: ...
%}
}

// Overload declarations written by hand until SWIG generates them.
%include "roadrunner_typing_overloads.i"
