// Hand-written overload declarations.
//
// TEMPORARY. SWIG 4.5 writes an overloaded function, or one with default arguments, as a
// single "def f(*args)" stub with no parameter types. The declarations below replace those
// stubs with one @overload per C++ signature. complete_stub.py removes the SWIG stub that
// each of them supersedes.
//
// DROP THIS FILE once SWIG generates @typing.overload declarations itself (swig/swig#3470,
// pull requests #3529 and #3574). When that happens:
//   - delete this file, and the %include of it at the end of roadrunner_typing.i
//   - remove it from SWIG_MODULE_roadrunner_python_EXTRA_DEPS in CMakeLists.txt
//   - raise the minimum SWIG version, then run test/typing/check_stub_ratchet.py --update
//
// Each declaration mirrors a C++ signature and is NOT checked against it automatically.
// Update it by hand when the C++ signature changes.

%extend swig::SwigPyIterator {
%pythonstubcode %{
    @overload
    def __sub__(self, x: SwigPyIterator[_T]) -> int: ...
    @overload
    def __sub__(self, x: int) -> SwigPyIterator[_T]: ...
%}
}

%extend std::vector<int> {
%pythonstubcode %{
    @overload
    def erase(self, pos: SwigPyIterator[int], /) -> SwigPyIterator[int]: ...
    @overload
    def erase(
        self, first: SwigPyIterator[int], last: SwigPyIterator[int], /
    ) -> SwigPyIterator[int]: ...
    @overload
    def resize(self, new_size: int, /) -> None: ...
    @overload
    def resize(self, new_size: int, x: int, /) -> None: ...
    @overload
    def insert(self, pos: SwigPyIterator[int], x: int, /) -> SwigPyIterator[int]: ...
    @overload
    def insert(self, pos: SwigPyIterator[int], n: int, x: int, /) -> None: ...
%}
}

%extend std::vector<const rr::Dictionary*> {
%pythonstubcode %{
    @overload
    def erase(
        self, pos: SwigPyIterator[Dictionary | None], /
    ) -> SwigPyIterator[Dictionary | None]: ...
    @overload
    def erase(
        self,
        first: SwigPyIterator[Dictionary | None],
        last: SwigPyIterator[Dictionary | None],
        /,
    ) -> SwigPyIterator[Dictionary | None]: ...
    @overload
    def resize(self, new_size: int, /) -> None: ...
    @overload
    def resize(self, new_size: int, x: Dictionary | None, /) -> None: ...
    @overload
    def insert(
        self, pos: SwigPyIterator[Dictionary | None], x: Dictionary | None, /
    ) -> SwigPyIterator[Dictionary | None]: ...
    @overload
    def insert(
        self, pos: SwigPyIterator[Dictionary | None], n: int, x: Dictionary | None, /
    ) -> None: ...
%}
}

%extend rr::BasicDictionary {
%pythonstubcode %{
    def __init__(self) -> None: ...
%}
}

%extend rr::LoadSBMLOptions {
%pythonstubcode %{
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(self, dict: _DictionaryLike | None, /) -> None: ...
%}
}

%extend rr::ExecutableModel {
%pythonstubcode %{
    @overload
    def setBoundarySpeciesAmounts(
        self, indx: _IntArrayLike, values: _SwigPointer, /
    ) -> int: ...
    @overload
    def setBoundarySpeciesAmounts(
        self, indx: _IntArrayLike, values: _SwigPointer, strict: bool, /
    ) -> int: ...
    @overload
    def setStoichiometry(self, index: int, value: float, /) -> int: ...
    @overload
    def setStoichiometry(
        self, speciesIndex: int, reactionIndex: int, value: float, /
    ) -> int: ...
    @overload
    def getStoichiometry(self, index: int, /) -> float: ...
    @overload
    def getStoichiometry(self, speciesIndex: int, reactionIndex: int, /) -> float: ...
    @overload
    def getInitStoichiometry(self, index: int, /) -> float: ...
    @overload
    def getInitStoichiometry(
        self, speciesIndex: int, reactionIndex: int, /
    ) -> float: ...
    @overload
    def getStoichiometryIndex(self, arg1: str, /) -> int: ...
    @overload
    def getStoichiometryIndex(self, arg1: str, arg2: str, /) -> int: ...
    @overload
    def reset(self) -> None: ...
    @overload
    def reset(self, options: int, /) -> None: ...
    @overload
    def getEventIds(self, arg1: _SwigPointer, /) -> None: ...
    @overload
    def getEventIds(self) -> list[str]: ...
    @overload
    def getFloatingSpeciesAmounts(self, indx: _IntArrayLike, /) -> _FloatArray: ...
    @overload
    def getFloatingSpeciesAmounts(self) -> _FloatArray: ...
    @overload
    def getFloatingSpeciesConcentrationRates(
        self, indx: _IntArrayLike, /
    ) -> _FloatArray: ...
    @overload
    def getFloatingSpeciesConcentrationRates(self) -> _FloatArray: ...
    @overload
    def getFloatingSpeciesConcentrations(
        self, indx: _IntArrayLike, /
    ) -> _FloatArray: ...
    @overload
    def getFloatingSpeciesConcentrations(self) -> _FloatArray: ...
    @overload
    def getBoundarySpeciesAmounts(self, indx: _IntArrayLike, /) -> _FloatArray: ...
    @overload
    def getBoundarySpeciesAmounts(self) -> _FloatArray: ...
    @overload
    def getBoundarySpeciesConcentrations(
        self, indx: _IntArrayLike, /
    ) -> _FloatArray: ...
    @overload
    def getBoundarySpeciesConcentrations(self) -> _FloatArray: ...
    @overload
    def getGlobalParameterValues(self, indx: _IntArrayLike, /) -> _FloatArray: ...
    @overload
    def getGlobalParameterValues(self) -> _FloatArray: ...
    @overload
    def getCompartmentVolumes(self, indx: _IntArrayLike, /) -> _FloatArray: ...
    @overload
    def getCompartmentVolumes(self) -> _FloatArray: ...
    @overload
    def getConservedMoietyValues(self, indx: _IntArrayLike, /) -> _FloatArray: ...
    @overload
    def getConservedMoietyValues(self) -> _FloatArray: ...
    @overload
    def getReactionRates(self, indx: _IntArrayLike, /) -> _FloatArray: ...
    @overload
    def getReactionRates(self) -> _FloatArray: ...
    @overload
    def setFloatingSpeciesAmounts(
        self, indx: _IntArrayLike, values: _SwigPointer, strict: bool, /
    ) -> int: ...
    @overload
    def setFloatingSpeciesAmounts(self, values: _FloatArrayLike, /) -> int: ...
    @overload
    def setFloatingSpeciesAmounts(
        self, indx: _IntArrayLike, values: _FloatArrayLike, /
    ) -> int: ...
    @overload
    def setFloatingSpeciesConcentrations(self, values: _FloatArrayLike, /) -> int: ...
    @overload
    def setFloatingSpeciesConcentrations(
        self, indx: _IntArrayLike, values: _FloatArrayLike, /
    ) -> int: ...
    @overload
    def setBoundarySpeciesConcentrations(self, values: _FloatArrayLike, /) -> int: ...
    @overload
    def setBoundarySpeciesConcentrations(
        self, indx: _IntArrayLike, values: _FloatArrayLike, /
    ) -> int: ...
    @overload
    def setGlobalParameterValues(
        self, indx: _IntArrayLike, values: _SwigPointer, strict: bool, /
    ) -> int: ...
    @overload
    def setGlobalParameterValues(self, values: _FloatArrayLike, /) -> int: ...
    @overload
    def setGlobalParameterValues(
        self, indx: _IntArrayLike, values: _FloatArrayLike, /
    ) -> int: ...
    @overload
    def setCompartmentVolumes(
        self, indx: _IntArrayLike, values: _SwigPointer, strict: bool, /
    ) -> int: ...
    @overload
    def setCompartmentVolumes(self, values: _FloatArrayLike, /) -> int: ...
    @overload
    def setCompartmentVolumes(
        self, indx: _IntArrayLike, values: _FloatArrayLike, /
    ) -> int: ...
    @overload
    def setConservedMoietyValues(self, values: _FloatArrayLike, /) -> int: ...
    @overload
    def setConservedMoietyValues(
        self, indx: _IntArrayLike, values: _FloatArrayLike, /
    ) -> int: ...
    @overload
    def setFloatingSpeciesInitConcentrations(
        self, values: _FloatArrayLike, /
    ) -> int: ...
    @overload
    def setFloatingSpeciesInitConcentrations(
        self, indx: _IntArrayLike, values: _FloatArrayLike, /
    ) -> int: ...
    @overload
    def setFloatingSpeciesInitAmounts(self, values: _FloatArrayLike, /) -> int: ...
    @overload
    def setFloatingSpeciesInitAmounts(
        self, indx: _IntArrayLike, values: _FloatArrayLike, /
    ) -> int: ...
    @overload
    def setCompartmentInitVolumes(self, values: _FloatArrayLike, /) -> int: ...
    @overload
    def setCompartmentInitVolumes(
        self, indx: _IntArrayLike, values: _FloatArrayLike, /
    ) -> int: ...
    @overload
    def getEvent(self, index: int, /) -> PyEventListener: ...
    @overload
    def getEvent(self, eventId: str, /) -> PyEventListener: ...
%}
}

%extend rr::ExecutableModelFactory {
%pythonstubcode %{
    @overload
    @staticmethod
    def createModel(
        sbml: object, md5: str, dict: _DictionaryLike | None = ..., /
    ) -> ExecutableModel: ...
    @overload
    @staticmethod
    def createModel(
        in_: _SwigPointer, modelGeneratorOpt: int, /
    ) -> ExecutableModel: ...
%}
}

%extend rr::Logger {
%pythonstubcode %{
    @staticmethod
    def setLevel(level: int = ...) -> None: ...
    @staticmethod
    def enableConsoleLogging(level: int = ...) -> None: ...
    @staticmethod
    def enableFileLogging(fileName: str = ..., level: int = ...) -> None: ...
%}
}

%extend rr::RoadRunner {
%pythonstubcode %{
    @overload
    def __init__(self, level: int = ..., version: int = ..., /) -> None: ...
    @overload
    def __init__(
        self, uriOrSBML: str, options: _DictionaryLike | None = ..., /
    ) -> None: ...
    @overload
    def __init__(self, rr: RoadRunner, /) -> None: ...
    def timeSeriesSensitivities(
        self,
        start: float,
        stop: float,
        num: int,
        params: Sequence[str] = ...,
        species: Sequence[str] = ...,
        k: int = ...,
    ) -> _SensitivityResult: ...
    def saveState(self, filename: str, opt: str = ...) -> None: ...
    def saveStateS(self, opt: str = ...) -> bytes: ...
    @overload
    def reset(self) -> None: ...
    @overload
    def reset(self, options: int, /) -> None: ...
    @overload
    def getuEE(self, reactionName: str, parameterName: str, /) -> float: ...
    @overload
    def getuEE(
        self, reactionName: str, parameterName: str, computeSteadystate: bool, /
    ) -> float: ...
    @overload
    def getEE(self, reactionName: str, parameterName: str, /) -> float: ...
    @overload
    def getEE(
        self, reactionName: str, parameterName: str, computeSteadyState: bool, /
    ) -> float: ...
    def getSeed(self, integratorName: str = ...) -> int: ...
    @overload
    def _getValue(self, sel: str, /) -> float: ...
    @overload
    def _getValue(self, pRecord: SelectionRecord, /) -> float: ...
    def _addSpeciesAmount(
        self,
        sid: str,
        compartment: str,
        initAmount: float,
        hasOnlySubstanceUnits: bool,
        boundaryCondition: bool,
        substanceUnits: str,
        forceRegenerate: bool,
        /,
    ) -> None: ...
    def _addSpeciesConcentration(
        self,
        sid: str,
        compartment: str,
        initConcentration: float,
        hasOnlySubstanceUnits: bool,
        boundaryCondition: bool,
        substanceUnits: str,
        forceRegenerate: bool,
        /,
    ) -> None: ...
%}
}

%extend rr::RoadRunnerMap {
%pythonstubcode %{
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(
        self, sbmlStringsOrFiles: Sequence[str], numThreads: int, /
    ) -> None: ...
    @overload
    def insert(self, sbmlOrFile: str, /) -> None: ...
    @overload
    def insert(self, key: str, sbmlOrFile: str, /) -> None: ...
    @overload
    def insert(self, sbmlStringsOrFiles: Sequence[str], /) -> None: ...
    def __getitem__(self, key: str) -> RoadRunner: ...
%}
}

%extend rr::SelectionRecord {
%pythonstubcode %{
    @overload
    def __init__(
        self, index: int = ..., type: int = ..., p1: str = ..., p2: str = ..., /
    ) -> None: ...
    @overload
    def __init__(self, str: str, /) -> None: ...
%}
}

%extend rr::Solver {
%pythonstubcode %{
    @overload
    def getHint(self) -> str: ...
    @overload
    def getHint(self, key: str, /) -> str: ...
    @overload
    def getDescription(self) -> str: ...
    @overload
    def getDescription(self, key: str, /) -> str: ...
%}
}

%extend rr::IntegratorException {
%pythonstubcode %{
    @overload
    def __init__(self, what: str, /) -> None: ...
    @overload
    def __init__(self, what: str, where: str, /) -> None: ...
%}
}

%extend rr::SteadyStateSensitivitySolver {
%pythonstubcode %{
    def solveSensitivities(
        self, params: Sequence[str] = ..., k: int = ...
    ) -> NamedArray: ...
%}
}

%extend rr::KinsolSteadyStateSolver {
%pythonstubcode %{
    @overload
    def setFScale(self, value: float, /) -> None: ...
    @overload
    def setFScale(self, value: _SwigPointer, /) -> None: ...
    @overload
    def setUScale(self, value: float, /) -> None: ...
    @overload
    def setUScale(self, value: _SwigPointer, /) -> None: ...
%}
}

%extend rr::BasicNewtonIteration {
%pythonstubcode %{
    def __init__(self, executableModel: ExecutableModel | None) -> None: ...
%}
}

%extend rr::LinesearchNewtonIteration {
%pythonstubcode %{
    def __init__(self, executableModel: ExecutableModel | None) -> None: ...
%}
}

%extend rr::NLEQ1Solver {
%pythonstubcode %{
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(self, _model: ExecutableModel | None) -> None: ...
%}
}

%extend rr::NLEQ2Solver {
%pythonstubcode %{
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(self, model: ExecutableModel | None) -> None: ...
%}
}

%extend rr::ForwardSensitivitySolver {
%pythonstubcode %{
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(self, executableModel: ExecutableModel | None, /) -> None: ...
    @overload
    def __init__(
        self, executableModel: ExecutableModel | None, whichParameters: Sequence[str], /
    ) -> None: ...
    def solveSensitivities(
        self,
        start: float,
        stop: float,
        num: int,
        params: Sequence[str] = ...,
        species: Sequence[str] = ...,
        k: int = ...,
    ) -> _SensitivityResult: ...
%}
}

%extend rr::CVODEIntegrator {
%pythonstubcode %{
    @overload
    def __init__(self, oModel: ExecutableModel | None) -> None: ...
    @overload
    def __init__(self) -> None: ...
%}
}

%extend rr::GillespieIntegrator {
%pythonstubcode %{
    @overload
    def __init__(self, model: ExecutableModel | None) -> None: ...
    @overload
    def __init__(self) -> None: ...
%}
}

%extend rr::RK4Integrator {
%pythonstubcode %{
    @overload
    def __init__(self, m: ExecutableModel | None) -> None: ...
    @overload
    def __init__(self) -> None: ...
%}
}

%extend rr::RK45Integrator {
%pythonstubcode %{
    @overload
    def __init__(self, m: ExecutableModel | None) -> None: ...
    @overload
    def __init__(self) -> None: ...
%}
}

%extend rr::EulerIntegrator {
%pythonstubcode %{
    @overload
    def __init__(self, m: ExecutableModel | None) -> None: ...
    @overload
    def __init__(self) -> None: ...
%}
}

%pythonstubbegin %{
def getVersionStr(options: int = ..., /) -> str: ...
def validateSBML(sbml: str, opt: int = ..., /) -> str: ...
%}
