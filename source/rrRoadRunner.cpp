#pragma hdrstop
// in Windows, this needs to go first to get M_PI
#define _USE_MATH_DEFINES

#include "rrOSSpecifics.h"

#include "ApproxSteadyStateDecorator.h"
#include "ExecutableModelFactory.h"
#include "ForwardSensitivitySolver.h"
#include "GillespieIntegrator.h"
#include "Integrator.h"
#include "IntegratorFactory.h"
#include "PresimulationDecorator.h"
#include "PresimulationProgramDecorator.h"
#include "SBMLValidator.h"
#include "SVD.h"
#include "SensitivitySolver.h"
#include "SensitivitySolverFactory.h"
#include "SteadyStateSolver.h"
#include "SteadyStateSolverFactory.h"
#include "rr-libstruct/lsLA.h"
#include "rr-libstruct/lsLibla.h"
#include "rrCompiler.h"
#include "rrConfig.h"
#include "rrConstants.h"
#include "rrException.h"
#include "rrExecutableModel.h"
#include "rrLogger.h"
#include "rrRoadRunner.h"
#include "rrSBMLReader.h"
#include "rrUtils.h"
#include "rrVersionInfo.h"
#include "sbml/ListOf.h"
#include "sbml/SyntaxChecker.h"
#include "sbml/Model.h"
#include "sbml/common/operationReturnValues.h"
#include "sbml/math/FormulaParser.h"
#include "sbml/packages/fbc/extension/FbcSBMLDocumentPlugin.h"

//Have to include these last because of something to do with min and max in Random.h
#include <rr-libstruct/lsLibStructural.h>
#include <sbml/UnitKind.h>
#include <sbml/conversion/SBMLLevelVersionConverter.h>
#include <sbml/conversion/SBMLLocalParameterConverter.h>
#include <Poco/File.h>
#include <assert.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iostream>
#include <list>
#include <list>
#include <math.h>
#include <cmath>
#include <memory>
#include <thread>
#include <thread_pool.hpp>
#include <unordered_map>
#include <unordered_set>
#include <utility>
//Shouldn't need the warning-disabling #pragmas here, since these are all links to *our* llvm, not the offical LLVM source.
#include "llvm/LLVMExecutableModel.h"
#include "llvm/LLVMException.h"
#include "llvm/ModelResources.h"
#include "llvm/IR/IRBuilder.h"


#ifdef _MSC_VER
#define isfinite(x) _finite(x)
#endif


namespace rr {

    using ls::ComplexMatrix;
    using ls::DoubleMatrix;
    using ls::LibStructural;

    typedef std::vector<std::string> string_vector;

    class ConfigValueGuard {
    public:
        explicit ConfigValueGuard(Config::Keys key)
            : key_(key), value_(Config::getValue(key)) {}

        ~ConfigValueGuard() {
            Config::setValue(key_, value_);
        }

        ConfigValueGuard(const ConfigValueGuard&) = delete;
        ConfigValueGuard& operator=(const ConfigValueGuard&) = delete;

    private:
        Config::Keys key_;
        Setting value_;
    };

    /**
     * @brief step for the central finite differences of the metabolic control analysis
     *
     * Rates are differentiated with a 4th order central stencil, evaluated at
     * `value +/- h` and `value +/- 2h`. The step is `diffStepSize * value`, so
     * that it stays in the scale of the value. Where that is below 1e-12, as at
     * a value of zero, the step is the absolute
     * Config::METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE.
     *
     * The sign of the step does not matter: the stencil is symmetric in `h`.
     */
    static double differentiationStepSize(double value, double diffStepSize) {
        const double hstep = diffStepSize * value;
        if (std::fabs(hstep) < 1e-12) {
            return Config::getDouble(Config::METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE);
        }
        return hstep;
    }


// we can write a single function to pick the std::string lists out
// of the model instead of duplicating it 6 times with
// fun ptrs.
    typedef std::string (ExecutableModel::*GetNameFuncPtr)(size_t);

    typedef int (ExecutableModel::*GetNumFuncPtr)();

// make this static here, hide our implementation...
    static std::vector<std::string> createModelStringList(ExecutableModel *model,
                                                          GetNumFuncPtr numFunc, GetNameFuncPtr nameFunc) {
        if (!model) {
            return std::vector<std::string>(0);
        }

        const int num = (model->*numFunc)();
        std::vector<std::string> strings(num);

        for (int i = 0; i < num; i++) {
            strings[i] = (model->*nameFunc)(i);
        }

        return strings;
    }

/**
 * convert the names from the sbml settings file into the
 * RoadRunner selection syntax.
 */
    static std::vector<std::string> createSelectionList(const SimulateOptions &o);

/**
 * Some functions needed for the freq. analysis code
 * From Frank Bergmann code, ported to C++ by Totte Karlson
 * Generate log spaced array, algorithm from matlab, note operator precedence
 * y = (10).^ [d1+(0:n-2)*(d2-d1)/(floor(n)-1), d2];
 *
 * d1 = starting value (10^d1)
 * d2 = ending value (10^d2)
 * n = number of values in the generated series
 */
    static std::vector<double> logspace(const double &startW, const double &d2, const int &n);

    static double phase(std::complex<double> &val);

    static double getAdjustment(std::complex<double> &z);

/**
 * variable time step integration data struct
 */
    typedef std::list<std::vector<double> > DoubleVectorList;


/**
 * check if metabolic control analysis is valid for the model.
 *
 * In effect, this checks that the model is a pure
 * reaction-kinetics model with no rate rules, no events.
 *
 * Throws an invaid arg exception if not valid.
 */
    static void metabolicControlCheck(ExecutableModel *model);

/*
* used to write simulation result to out stream. This is likely one batch out of many
* for variable time step stochastic simulation
*/
    static void writeDoubleVectorListToStream(std::ostream &out, const DoubleVectorList &results);

    static void writeDoubleMatrixToStream(std::ostream &out, const ls::DoubleMatrix &results, int nrows);

    static double stepLengthToEnd(double start, double end);

//The instance count increases/decreases as instances are created/destroyed.
    static int mInstanceCount = 0;

/**
 * The type of sbml element that the RoadRunner::setParameterValue
 * and RoadRunner::getParameterValue method operate on.
 */
    enum ParameterType {
        ptGlobalParameter = 0,
        ptLocalParameter,
        ptBoundaryParameter,
        ptConservationParameter,
        ptFloatingSpecies
    };


/**
 * nicer way to look at the impl object.
 */
#define get_self() RoadRunnerImpl& self = *(this->impl);

/**
 * check if a model is loaded.
 */
#define check_model() { if (!impl->model) { throw std::logic_error(gEmptyModelMessage); } }

/**
 * assert that numbers are similar.
 */
#ifdef abs
#define assert_similar(a, b) assert(a==b || (b != 0 && abs(a/b - 1) < 1e-6))
#else
#define assert_similar(a, b) assert(a==b || (b != 0 && std::abs(a/b - 1) < 1e-6))
#endif

/**
 * The values shared by the selections of one output row. The model can only
 * calculate each of them for all of its elements at once, see
 * RoadRunner::evaluateSelectedRates.
 */
    struct SelectedRates {
        std::vector<double> reactionRates;
        std::vector<double> amountRates;
        std::vector<double> rateRuleRates;

        // position of each rate rule variable in rateRuleRates
        std::unordered_map<std::string, int> rateRuleIndices;
        std::unordered_set<std::string> assignmentRuleIds;

        bool hasReactionRates = false;
        bool hasAmountRates = false;
        bool hasRateRuleRates = false;
    };

/**
 * implemention class, hide all details here.
 */
    class RoadRunnerImpl {
    public:

        int mInstanceID;

        ls::DoubleMatrix simulationResult;

        /**
         * Points to the current integrator. This is a pointer into the
         * integrators array.
         */
        Integrator *integrator = nullptr;
        std::vector<Integrator *> integrators;

        /**
         * Points to the current steady state solver
         */
        SteadyStateSolver *steady_state_solver = nullptr;
        std::vector<SteadyStateSolver *> steady_state_solvers;

        /**
         * Points to the current sensitivities solver
         */
        SensitivitySolver *sensitivity_solver = nullptr;
        std::vector<SensitivitySolver *> sensitivity_solvers;


        std::vector<SelectionRecord> mSelectionList;

        /**
         * the rates of an output row, see RoadRunner::evaluateSelectedRates
         */
        SelectedRates selectedRates;

        /**
         * ModelGenerator obtained from the factory
         */
        LoadSBMLOptions loadOpt;

        std::vector<SelectionRecord> mSteadyStateSelection;

        /**
         * here for compatiblity, will go.
         */
        Compiler *compiler;


        /**
         * structural analysis library.
         */
        ls::LibStructural *mLS;

        /**
         * options that are specific to the simulation
         */
        SimulateOptions simulateOpt;

        /**
         * various general options that can be modified by external callers.
         */
        RoadRunnerOptions roadRunnerOptions;

        /**
         * the xml std::string that is given in setConfigurationXML.
         *
         * Needed because the NLEQ is only created in the steadyState method.
         */
        std::string configurationXML;

        /*
        * Has this roadrunner instance been simulated since the last time reset was called?
        */
        bool simulatedSinceReset = false;

        /**
         * A rule removed without regenerating leaves its value adjustment until
         * the model is next regenerated; these are the ones still waiting.
         */
        struct PendingRuleRemoval {
            std::string vid;
            bool assignment;
            bool useInitialValueAsCurrent;
        };
        std::vector<PendingRuleRemoval> pendingRuleRemovals;

        RoadRunnerImpl(const std::string &uriOrSBML, const Dictionary *dict) :
                simulationResult(),
                integrator(0),
                mSelectionList(),
                mSteadyStateSelection(),
                mLS(0),
                simulateOpt(),
                mInstanceID(0),
                loadOpt(dict),
                compiler(Compiler::New()),
                model(nullptr),
                document(nullptr)
        {
            // have to init integrators the hard way in c++98
            //memset((void*)integrators, 0, sizeof(integrators)/sizeof(char));
        }

        RoadRunnerImpl(const std::string &_compiler, const std::string &_tempDir,
                       const std::string &_supportCodeDir) :
                simulationResult(),
                integrator(NULL),
                integrators(),
                steady_state_solver(NULL),
                steady_state_solvers(),
                mSelectionList(),
                mSteadyStateSelection(),
                mLS(0),
                simulateOpt(),
                mInstanceID(0),
                compiler(Compiler::New()),
                model(nullptr),
                document(nullptr)
        {
            loadOpt.setItem("compiler", Setting(_compiler));
            loadOpt.setItem("tempDir", Setting(_tempDir));
            loadOpt.setItem("supportCodeDir", Setting(_supportCodeDir));

            // have to init integrators the hard way in c++98
            //memset((void*)integrators, 0, sizeof(integrators)/sizeof(char));
        }

        RoadRunnerImpl(const RoadRunnerImpl &rri) :
                mInstanceID(0),
                simulationResult(rri.simulationResult),
                integrator(NULL),
                integrators(),
                steady_state_solver(NULL),
                steady_state_solvers(),
                mSelectionList(rri.mSelectionList),
                loadOpt(rri.loadOpt),
                mSteadyStateSelection(rri.mSteadyStateSelection),
                compiler(Compiler::New()),
                mLS(NULL), //Create only if asked.
                simulateOpt(rri.simulateOpt),
                roadRunnerOptions(rri.roadRunnerOptions),
                configurationXML(rri.configurationXML),
                simulatedSinceReset(false),
                model(nullptr),
                document(rri.document->clone()) {
            //There may be an easier way to save and load the model state, but this
            // is at least straightforward.  We call 'saveState', convert it to an
            // input stream, and use that to create a new model.  -LS
            if (rri.model) {
                std::stringstream ss;
                rri.model->saveState(ss);

                std::istringstream istr(ss.str());

                model.reset(ExecutableModelFactory::createModel(istr, loadOpt.modelGeneratorOpt));
                syncAllSolversWithModel(model.get());
            }
            //Set up integrators.
            // We loop through all the integrators in the source, setting the current one to
            //  each in turn, and setting the values of that current one based on the one in
            //  the std::vector of the original rr.
            for (size_t in = 0; in < rri.integrators.size(); in++) {
                string name = rri.integrators[in]->getName();
                Integrator* newint = dynamic_cast<Integrator*>(
                    IntegratorFactory::getInstance().New(name, model.get())
                    );
                integrators.push_back(newint);
                for (const std::string& k : rri.integrators[in]->getSettings()) {
                    auto x = rri.integrators[in]->getValue(k);
                    newint->setValue(k, x);
                }
                if (newint->getName() == name) {
                    integrator = newint;
                    if (model) {
                        integrator->restart(model->getTime());
                    }
                }
            }

            //Set up steady state solvers as we did the integrators.
            for (size_t in = 0; in < rri.steady_state_solvers.size(); in++) {
                string name = rri.steady_state_solvers[in]->getName();
                SteadyStateSolver* newsolver = dynamic_cast<SteadyStateSolver*>(
                    SteadyStateSolverFactory::getInstance().New(name, model.get()));
                steady_state_solvers.push_back(newsolver);
                for (const std::string& k : rri.steady_state_solvers[in]->getSettings()) {
                    auto x = rri.steady_state_solvers[in]->getValue(k);
                    newsolver->setValue(k, x);
                }
                if (newsolver->getName() == name) {
                    steady_state_solver = newsolver;
                }
            }

            //Set up sensitivity solvers as we did the integrators.
            for (size_t in = 0; in < rri.sensitivity_solvers.size(); in++) {
                string name = rri.sensitivity_solvers[in]->getName();
                SensitivitySolver* newsolver = dynamic_cast<SensitivitySolver*>(
                    SensitivitySolverFactory::getInstance().New(name, model.get()));
                sensitivity_solvers.push_back(newsolver);
                for (const std::string& k : rri.sensitivity_solvers[in]->getSettings()) {
                    auto x = rri.sensitivity_solvers[in]->getValue(k);
                    newsolver->setValue(k, x);
                }
                if (newsolver->getName() == name) {
                    sensitivity_solver = newsolver;
                }
            }

        }

        ~RoadRunnerImpl() {
            rrMtx.lock();
            rrLog(Logger::LOG_DEBUG) << __FUNC__ << ", global instance count: " << mInstanceCount;
            rrMtx.unlock();

            delete compiler;
            delete mLS;

            deleteAllSolvers();
            rrMtx.lock();
            mInstanceCount--; // static, so one thread at a time
            rrMtx.unlock();
        }

        void deleteAllSolvers() {
            // remove integrators
            for (auto &integrator: integrators) {
                delete integrator;
                integrator = nullptr;
            }
            integrators.clear();

            // remove steady state solvers
            for (auto &steady_state_solver: steady_state_solvers) {
                delete steady_state_solver;
                steady_state_solver = nullptr;
            }
            steady_state_solvers.clear();

            // remove sensitivity solvers
            for (auto &sensitivity_solver: sensitivity_solvers) {
                delete sensitivity_solver;
                sensitivity_solver = nullptr;
            }
            sensitivity_solvers.clear();
        }

        void syncAllSolversWithModel(ExecutableModel *m) {
            for (auto &integrator: integrators) {
                integrator->syncWithModel(m);
            }
            for (auto &steady_state_solver: steady_state_solvers) {
                steady_state_solver->syncWithModel(m);
            }
            for (auto &sensitivity_solver: sensitivity_solvers) {
                sensitivity_solver->syncWithModel(m);
            }
        }

        void setParameterValue(const ParameterType parameterType,
                               const int parameterIndex, const double value) {
            switch (parameterType) {
                case ptBoundaryParameter:
                    model->setBoundarySpeciesConcentrations(1, &parameterIndex, &value);
                    break;

                case ptGlobalParameter:
                    model->setGlobalParameterValues(1, &parameterIndex, &value);
                    break;

                case ptFloatingSpecies:
                    model->setFloatingSpeciesConcentrations(1, &parameterIndex, &value);
                    break;

                case ptConservationParameter:
                    model->setConservedMoietyValues(1, &parameterIndex, &value);
                    break;

                case ptLocalParameter:
                    throw Exception("Local parameters not permitted in setParameterValue (getCC, getEE)");
            }
        }

        double getParameterValue(const ParameterType parameterType,
                                 const int parameterIndex) {
            switch (parameterType) {
                case ptBoundaryParameter: {
                    double result = 0;
                    model->getBoundarySpeciesConcentrations(1, &parameterIndex, &result);
                    return result;
                }
                    break;
                case ptGlobalParameter: {
                    double result = 0;
                    model->getGlobalParameterValues(1, &parameterIndex, &result);
                    return result;
                }
                    break;

                    // Used when calculating elasticities
                case ptFloatingSpecies: {
                    double result = 0;
                    model->getFloatingSpeciesConcentrations(1, &parameterIndex, &result);
                    return result;
                }
                    break;

                case ptConservationParameter: {
                    double result = 0;
                    model->getConservedMoietyValues(1, &parameterIndex, &result);
                    return result;
                }
                    break;

                case ptLocalParameter:
                    throw Exception("Local parameters not permitted in getParameterValue (getCC?)");
                    break;

                default:
                    return 0.0;
                    break;
            }
            return 0;
        }

        // Changes a given parameter type by the given increment
        void changeParameter(ParameterType parameterType, int reactionIndex, int parameterIndex,
                             double originalValue, double increment) {
            setParameterValue(parameterType, parameterIndex, originalValue + increment);
        }

        //If a kinetic law or two is actually set, even in an FBC model, that means roadrunner can simulate it.  It's possible that someone has loaded an FBC model into rr and has set the kinetic laws for simulation.
        bool isCompleteFBC() {
            libsbml::FbcSBMLDocumentPlugin* fdp = static_cast<libsbml::FbcSBMLDocumentPlugin*>(document->getPlugin("fbc"));
            if (fdp == NULL)
            {
                return false;
            }
            if (fdp->isSetRequired()) {
                libsbml::Model* model = document->getModel();
                for (unsigned int r = 0; r < model->getNumReactions(); r++) {
                    libsbml::Reaction* rxn = model->getReaction(r);
                    if (!rxn->isSetKineticLaw()) {
                        continue;
                    }
                    if (rxn->getKineticLaw()->isSetMath()) {
                        return false;
                    }
                }
                return true;
            }
            return false;
        }

        friend RoadRunner;

    protected:
        std::unique_ptr<ExecutableModel> model;
        std::unique_ptr<libsbml::SBMLDocument> document;

    };


    int RoadRunner::getInstanceCount() {
        std::lock_guard<std::mutex> lock(rrMtx);
        return mInstanceCount;
    }

    int RoadRunner::getInstanceID() {
        return impl->mInstanceID;
    }

    RoadRunner::RoadRunner(unsigned int level, unsigned int version)
        : impl(new RoadRunnerImpl("", NULL))
        , dataVersionNumber(RR_VERSION_MAJOR * 100 + RR_VERSION_MINOR)
    {

        initLLVM();

        // Register integrators, steady state and sensitivity solvers on instantiation
        registerSolvers();

        //Increase instance count..
        rrMtx.lock();
        mInstanceCount++; // static, so one thread at a time
        impl->mInstanceID = mInstanceCount;
        rrMtx.unlock();


        // make CVODE the default integrator
        setIntegrator("cvode");
        // make NLEQ2 the default steady state solver
        setSteadyStateSolver("nleq2");
        // make forward the default sensitivity state solver
        setSensitivitySolver("forward");

        // enable building the model using editing methods
        // and allow simultion without loading SBML files
        impl->document = std::make_unique<libsbml::SBMLDocument>(level, version);
        impl->document->createModel();

    }


    RoadRunner::RoadRunner(const std::string &uriOrSBML, const Dictionary *options)
        : impl(new RoadRunnerImpl(uriOrSBML, options))
        , dataVersionNumber(RR_VERSION_MAJOR * 100 + RR_VERSION_MINOR)
    {
        initLLVM();

        /**
         * Register solvers
         */
        registerSolvers();

        // make CVODE the default integrator
        setIntegrator("cvode");
        // make NLEQ2 the default steady state solver
        setSteadyStateSolver("nleq2");
        // make forward the default steady state solver
        setSensitivitySolver("forward");

        //Increase instance count..
        rrMtx.lock();
        mInstanceCount++; // static, so one thread at a time
        impl->mInstanceID = mInstanceCount;
        rrMtx.unlock();

        // the destructor does not run if the constructor throws
        try {
            load(uriOrSBML, options);
        } catch (...) {
            delete impl;
            throw;
        }
    }


    RoadRunner::RoadRunner(const std::string &_compiler, const std::string &_tempDir,
                           const std::string &supportCodeDir)
        : impl(new RoadRunnerImpl(_compiler, _tempDir, supportCodeDir))
        , dataVersionNumber(RR_VERSION_MAJOR * 100 + RR_VERSION_MINOR)
    {
        initLLVM();
        // must be run to register solvers
        registerSolvers();

        std::string tempDir = _tempDir.empty() ? getTempDir() : _tempDir;

        setTempDir(tempDir);

        //Increase instance count..
        rrMtx.lock();
        mInstanceCount++; // static, so one thread at a time
        impl->mInstanceID = mInstanceCount;
        rrMtx.unlock();


        // make CVODE the default integrator
        setIntegrator("cvode");
        // make NLEQ2 the default steady state solver
        setSteadyStateSolver("nleq2");
        // make forward the default steady state solver
        setSensitivitySolver("forward");
        impl->document = std::make_unique<libsbml::SBMLDocument>(3, 2);
        impl->document->createModel();

    }

    RoadRunner::RoadRunner(const RoadRunner &rr)
        : impl(new RoadRunnerImpl(*rr.impl))
        , dataVersionNumber(RR_VERSION_MAJOR * 100 + RR_VERSION_MINOR)
    {
        reset(SelectionRecord::TIME);

        //Increase instance count..
        rrMtx.lock();
        mInstanceCount++; // static, so one thread at a time
        impl->mInstanceID = mInstanceCount;
        rrMtx.unlock();
    }

    void RoadRunner::operator=(const RoadRunner& rr)
    {
        delete impl;
        impl = new RoadRunnerImpl(*rr.impl);
        reset(SelectionRecord::TIME);

        //Increase instance count..
        rrMtx.lock();
        mInstanceCount++; // static, so one thread at a time
        impl->mInstanceID = mInstanceCount;
        rrMtx.unlock();
    }

    RoadRunner::~RoadRunner() {
        delete impl;
    }

    ExecutableModel *RoadRunner::getModel() {
        return impl->model.get();
    }

    void RoadRunner::setOptions(const RoadRunnerOptions &opt) {
        impl->roadRunnerOptions = opt;
    }

    std::vector<SelectionRecord> RoadRunner::getSelectionList() {
        return impl->mSelectionList;
    }

    std::string RoadRunner::getInfo() {
        applySimulateOptions();

        std::stringstream ss;
        ss << "<roadrunner.RoadRunner() { " << std::endl;
        ss << "'this' : " << (void *) (this) << std::endl;
        ss << "'modelLoaded' : " << (impl->model == NULL ? "false" : "true") << std::endl;

        if (impl->model) {
            ss << "'modelName' : " << impl->model->getModelName() << std::endl;
        }

        ss << "'libSBMLVersion' : " << getVersionStr(VERSIONSTR_LIBSBML) << std::endl;
        ss << "'jacobianStepSize' : " << impl->roadRunnerOptions.jacobianStepSize << std::endl;
        ss << "'steadyStateThreshold' : " << impl->roadRunnerOptions.steadyStateThreshold << std::endl;
        ss << "'fluxThreshold' : " << impl->roadRunnerOptions.fluxThreshold << std::endl;
        ss << "'conservedMoietyAnalysis' : " << rr::toString(impl->loadOpt.getConservedMoietyConversion()) << std::endl;

#if defined(BUILD_LEGACY_C)
                                                                                                                                ss<<"Temporary folder: "        <<    getTempDir()<<std::endl;
    ss<<"Compiler location: "       <<    getCompiler()->getCompilerLocation() << std::endl;
    ss<<"Support Code Folder: "     <<    getCompiler()->getSupportCodeFolder() << std::endl;
    ss<<"Working Directory: "       <<    getCWD() << std::endl;
#endif

        ss << "'simulateOptions' : " << std::endl;
        ss << impl->simulateOpt.toString();
        ss << ", " << std::endl;

        ss << "'integrator' : " << std::endl;
        if (impl->integrator) {
            ss << impl->integrator->toString();
            ss << std::endl;
        } else {
            ss << "Null" << std::endl;
        }

        ss << "}>";

        return ss.str();
    }

    double RoadRunner::getCurrentTime() {
        return getModel()->getTime();
    }

    std::string RoadRunner::getExtendedVersionInfo() {
        std::stringstream info;
        info << getVersionStr(VERSIONSTR_BASIC | VERSIONSTR_COMPILER | VERSIONSTR_DATE | VERSIONSTR_LIBSBML | VERSIONSTR_OPENBLAS)
             << std::endl;
        info << "Working Directory: " << getCWD() << std::endl;
        return info.str();
    }


    ls::LibStructural *RoadRunner::getLibStruct() {
        std::lock_guard<std::mutex> lock(rrMtx);

        if (impl->mLS) {
            return impl->mLS;
        } else if (impl->document) {
            impl->mLS = new ls::LibStructural(getSBML());
            rrLog(Logger::LOG_INFORMATION) << "created structural analysis, messages: "
                                           << impl->mLS->getAnalysisMsg();
            return impl->mLS;
        } else {
            throw std::invalid_argument("could not create structural analysis with no loaded sbml");
        }
    }

    Compiler *RoadRunner::getCompiler() {
        return impl->compiler;
    }


    void RoadRunner::setCompiler(const std::string &compiler) {
        impl->loadOpt.setItem("compiler", Setting(compiler));
    }

    Integrator *RoadRunner::getIntegrator() {
        //applySimulateOptions();
        return impl->integrator;
    }

    SteadyStateSolver *RoadRunner::getSteadyStateSolver() {
        return impl->steady_state_solver;
    }

    SensitivitySolver *RoadRunner::getSensitivitySolver() {
        //applySimulateOptions();
        return impl->sensitivity_solver;
    }


    Integrator *RoadRunner::getIntegratorByName(const std::string &name) {
        // ensure it exists
        makeIntegrator(name);
        // find it and return
        for (auto integrator: impl->integrators) {
            if (integrator->getName() == name) {
                return integrator;
            }
        }
        throw std::runtime_error("No integrator implemented for \"" + name + "\"");
    }

    SteadyStateSolver *RoadRunner::getSteadyStateSolverByName(const std::string &name) {
        // ensure it exists
        makeSteadyStateSolver(name);
        // find it and return
        for (auto ssSolver: impl->steady_state_solvers) {
            if (ssSolver->getName() == name) {
                return ssSolver;
            }
        }
        throw std::runtime_error("No integrator implemented for \"" + name + "\"");
    }

    SensitivitySolver *RoadRunner::getSensitivitySolverByName(const std::string &name) {
        // ensure it exists
        makeSensitivitySolver(name);
        // find it and return
        for (auto sensitivitySolver: impl->sensitivity_solvers) {
            if (sensitivitySolver->getName() == name) {
                return sensitivitySolver;
            }
        }
        throw std::runtime_error("No integrator implemented for \"" + name + "\"");
    }


    Integrator *RoadRunner::makeIntegrator(const std::string &name) {
        if (integratorExists(name)) {
            rrLog(Logger::LOG_DEBUG) << "Integrator \"" << name << "\" already exists";
            return NULL;
        }
        rrLog(Logger::LOG_DEBUG) << "Creating new integrator for " << name;
        Integrator *result = dynamic_cast<Integrator *>(
                IntegratorFactory::getInstance().New(name, impl->model.get())
        );
        impl->integrators.push_back(result);
        return result;
    }


    SteadyStateSolver *RoadRunner::makeSteadyStateSolver(const std::string &name) {
        if (steadyStateSolverExists(name)) {
            rrLog(Logger::LOG_DEBUG) << "SteadyStateSolver \"" << name << "\" already exists";
            return NULL;
        }
        rrLog(Logger::LOG_DEBUG) << "Creating new SteadyStateSolver for " << name;
        SteadyStateSolver *result = dynamic_cast<SteadyStateSolver *>(
                SteadyStateSolverFactory::getInstance().New(name, impl->model.get())
        );
        impl->steady_state_solvers.push_back(result);
        return result;
    }

    SensitivitySolver *RoadRunner::makeSensitivitySolver(const std::string &name) {
        if (sensitivitySolverExists(name)) {
            rrLog(Logger::LOG_DEBUG) << "SensitivitySolver \"" << name << "\" already exists";
            return NULL;
        }
        rrLog(Logger::LOG_DEBUG) << "Creating new SensitivitySolver for " << name;
        SensitivitySolver *result = dynamic_cast<SensitivitySolver *>(
                SensitivitySolverFactory::getInstance().New(name, impl->model.get())
        );
        impl->sensitivity_solvers.push_back(result);
        return result;
    }

    std::vector<std::string> RoadRunner::getExistingIntegratorNames() {
        std::vector<std::string> result;
        for (auto integrator: impl->integrators) {
            result.push_back(integrator->getName());
        }
        return result;
    }

    std::vector<std::string> RoadRunner::getExistingSteadyStateSolverNames() {
        std::vector<std::string> result;
        for (auto solver: impl->steady_state_solvers) {
            result.push_back(solver->getName());
        }
        return result;
    }

    std::vector<std::string> RoadRunner::getExistingSensitivitySolverNames() {
        std::vector<std::string> result;
        for (auto sensSolver: impl->sensitivity_solvers) {
            result.push_back(sensSolver->getName());
        }
        return result;
    }

    std::vector<std::string> RoadRunner::getRegisteredIntegratorNames() {
        std::vector<std::string> result;
        for (int n = 0; n < IntegratorFactory::getInstance().size(); ++n) {
            result.push_back(IntegratorFactory::getInstance().name(n));
        }
        return result;
    }

    std::vector<std::string> RoadRunner::getRegisteredSteadyStateSolverNames() {
        std::vector<std::string> result;
        for (int n = 0; n < SteadyStateSolverFactory::getInstance().size(); ++n) {
            result.push_back(SteadyStateSolverFactory::getInstance().name(n));
        }
        return result;
    }

    std::vector<std::string> RoadRunner::getRegisteredSensitivitySolverNames() {
        std::vector<std::string> result;
        for (int n = 0; n < SensitivitySolverFactory::getInstance().size(); ++n) {
            result.push_back(SensitivitySolverFactory::getInstance().name(n));
        }
        return result;
    }


    void RoadRunner::setIntegrator(const std::string &name) {
        rrLog(Logger::LOG_DEBUG) << "Setting integrator to " << name;
        // Try to set integrator from an existing reference.
        if (integratorExists(name)) {
            for (auto integrator: impl->integrators) {
                if (integrator->getName() == name) {
                    rrLog(Logger::LOG_DEBUG) << "Using pre-existing integrator for " << name;
                    impl->integrator = integrator;
                }
            }
        }
            // Otherwise, create a new integrator.
        else {
            impl->integrator = makeIntegrator(name);
        }
    }

    void RoadRunner::setSteadyStateSolver(const std::string &name) {
        rrLog(Logger::LOG_DEBUG) << "Setting steady state solver to " << name;
        // Try to set steady_state_solver from an existing reference.
        if (steadyStateSolverExists(name)) {
            for (auto solver: impl->steady_state_solvers) {
                if (solver->getName() == name) {
                    rrLog(Logger::LOG_DEBUG) << "Using pre-existing steady state solver for " << name;
                    impl->steady_state_solver = solver;
                }
            }
        }
            // Otherwise, create a new steady state solver.
        else {
            rrLog(Logger::LOG_DEBUG) << "Creating new steady state solver for " << name;
            impl->steady_state_solver = dynamic_cast<SteadyStateSolver *>(
                    SteadyStateSolverFactory::getInstance().New(name, impl->model.get())
            );
            impl->steady_state_solvers.push_back(impl->steady_state_solver);
        }
    }

    void RoadRunner::setSensitivitySolver(const std::string &name) {
        rrLog(Logger::LOG_DEBUG) << "Setting Sensitivity solver to " << name;
        // Try to set steady_state_solver from an existing reference.
        if (sensitivitySolverExists(name)) {
            for (auto solver: impl->sensitivity_solvers) {
                if (solver->getName() == name) {
                    rrLog(Logger::LOG_DEBUG) << "Using pre-existing sensitivity solver for " << name;
                    impl->sensitivity_solver = solver;
                }
            }
        }
            // Otherwise, create a new sensitivity solver.
        else {
            rrLog(Logger::LOG_DEBUG) << "Creating new sensitivity solver for " << name;
            impl->sensitivity_solver = dynamic_cast<SensitivitySolver *>(
                    SensitivitySolverFactory::getInstance().New(name, impl->model.get())
            );
            impl->sensitivity_solvers.push_back(impl->sensitivity_solver);
        }
    };

    bool RoadRunner::integratorExists(const std::string &name) {
        for (auto it: impl->integrators) {
            if (it->getName() == name) {
                return true;
            }
        }
        return false;
    }

    bool RoadRunner::steadyStateSolverExists(const std::string &name) {
        for (auto it: impl->steady_state_solvers) {
            if (it->getName() == name) {
                return true;
            }
        }
        return false;
    }

    bool RoadRunner::sensitivitySolverExists(const std::string &name) {
        for (auto it: impl->sensitivity_solvers) {
            if (it->getName() == name) {
                return true;
            }
        }
        return false;
    }

    bool RoadRunner::solversRegistered = false;

    void RoadRunner::registerSolvers() {
        // must be run to register solvers at startup
        std::lock_guard<std::mutex> lock(rrMtx);
        if (!solversRegistered) {
            IntegratorFactory::Register();
            SteadyStateSolverFactory::Register();
            SensitivitySolverFactory::Register();
            solversRegistered = true;
        }
    }

    bool RoadRunner::isModelLoaded() {
        return impl->model ? true : false;
    }

    void RoadRunner::setSimulateOptions(const SimulateOptions &settings) {
        impl->simulateOpt = settings;
    }

    SimulateOptions &RoadRunner::getSimulateOptions() {
        return impl->simulateOpt;
    }

    bool RoadRunner::getConservedMoietyAnalysis() {
        return impl->loadOpt.getConservedMoietyConversion();
    }

    /** @cond PRIVATE */
    void RoadRunner::setTempDir(const std::string &folder) {
        impl->loadOpt.setItem("tempDir", Setting(folder));
    }

    std::string RoadRunner::getTempDir() {
        return impl->loadOpt.getItem("tempDir");
    }

    const libsbml::SBase* RoadRunner::getElementWithMathematicalMeaning(const libsbml::Model* model, const std::string& id)
    {
        const libsbml::SBase* element = model->getSpecies(id);
        if (!element) {
            element = model->getParameter(id);
            if (!element) {
                element = model->getCompartment(id);
                if (!element) {
                    libsbml::ListOfReactions* lor = const_cast<libsbml::ListOfReactions*>(model->getListOfReactions());
                    element = lor->getElementBySId(id);
                }
            }
        }
        return element;
    }
    /** @endcond PRIVATE */

    size_t RoadRunner::createDefaultTimeCourseSelectionList() {
        std::vector<std::string> selections;
        std::vector<std::string> oFloating = getFloatingSpeciesIds();
        size_t numFloatingSpecies = oFloating.size();
        //int numIndSpecies = getNumberOfIndependentSpecies();

        // add floating species to the default selection

        selections.push_back("time");
        //for(int i = 0; i < numIndSpecies; i++)
        for (int i = 0; i < numFloatingSpecies; i++) {
            selections.push_back("[" + oFloating[i] + "]");
        }

        // add parameters defined by rate rules to the default selection

        std::vector<std::string> selections_with_ratelaws(selections);
        try {
            std::vector<std::string> raterule_symbols = impl->model->getRateRuleSymbols();
            for (std::vector<std::string>::iterator i = raterule_symbols.begin(); i != raterule_symbols.end(); ++i)
                if (impl->model->getFloatingSpeciesIndex(*i) == -1)
                    // not push the species again
                    selections_with_ratelaws.push_back(*i);
        } catch (NotImplementedException) {
            rrLog(Logger::LOG_WARNING) << "Querying rate rule symbols not supported with this executable model";
        }

        // try to apply selections including rate laws,
        // fall back if unable to use rate laws
        // see https://github.com/sys-bio/roadrunner/issues/88
        try {
            setSelections(selections_with_ratelaws);
        } catch (...) {
            rrLog(Logger::LOG_WARNING) << "Rate laws exist but cannot be added to default selections";
            setSelections(selections);
        }

        rrLog(lDebug) << "The following is selected:";
        for (int i = 0; i < impl->mSelectionList.size(); i++) {
            rrLog(lDebug) << impl->mSelectionList[i];
        }
        return impl->mSelectionList.size();
    }

    size_t RoadRunner::createTimeCourseSelectionList() {
        // make a list out of the values in the settings,
        // will always have at least a "time" at the first item.
        std::vector<std::string> settingsList = createSelectionList(impl->simulateOpt);

        assert(settingsList.size() >= 1 && "selection list from SimulateOptions does does not have time");

        // if settings has any selections, this overrides the selection list.
        if (settingsList.size() > 1) {
            rrLog(Logger::LOG_INFORMATION) << "overriding selection list with values from SimulateOptions.";
            setSelections(settingsList);
        }

        for (int i = 0; i < impl->mSelectionList.size(); i++) {
            rrLog(Logger::LOG_DEBUG) << "Selection Value [" << i << "]: " << impl->mSelectionList[i].to_repr();
        }

        return impl->mSelectionList.size();
    }

    std::string RoadRunner::getParamPromotedSBML(const std::string &sbml) {
        if (SBMLReader::is_sbml(sbml)) {
            libsbml::SBMLDocument *doc = libsbml::readSBMLFromString(sbml.c_str());
            // converts in-place
            libsbml::SBMLLocalParameterConverter converter;

            converter.setDocument(doc);

            converter.convert();

            libsbml::SBMLWriter writer;

            string ret = writer.writeSBMLToStdString(doc);

            delete doc;

            return ret;
        } else {
            libsbml::SBMLDocument *doc = libsbml::readSBMLFromFile(sbml.c_str());
            // converts in-place
            libsbml::SBMLLocalParameterConverter converter;

            converter.setDocument(doc);

            converter.convert();

            libsbml::SBMLWriter writer;

            string ret = writer.writeSBMLToStdString(doc);

            delete doc;

            return ret;
        }
    }

    static std::string assignedVolumeMessage(const std::string &id) {
        std::stringstream err;
        err << "No rate available for compartment " << id
            << " because the volume is defined by an assignment rule.";
        return err.str();
    }

    double RoadRunner::getValue(const SelectionRecord &record) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        return getValue(record, nullptr);
    }

    double RoadRunner::getFloatingAmountRate(const SelectionRecord &record, const SelectedRates *rates) {
        double rate = 0;
        try {
            if (rates && rates->hasAmountRates) {
                rate = rates->amountRates.at(record.index);
            }
            else {
                impl->model->getFloatingSpeciesAmountRates(1, &record.index, &rate);
            }
        }
        catch (const std::out_of_range &) {
            std::stringstream err;
            err << "No rate available for floating species " << record.p1
                << ": if conserved moieties are enabled, this species may be defined by an implied assignment rule instead, and its rate cannot be determined.";
            throw std::invalid_argument(err.str());
        }
        return rate;
    }

    double RoadRunner::getValue(const SelectionRecord &record, const SelectedRates *rates) {
        double dResult;

        switch (record.selectionType) {
            case SelectionRecord::FLOATING_CONCENTRATION:

                dResult = 0;
                impl->model->getFloatingSpeciesConcentrations(1, &record.index, &dResult);
                break;

            case SelectionRecord::BOUNDARY_CONCENTRATION:
                impl->model->getBoundarySpeciesConcentrations(1, &record.index, &dResult);
                break;

            case SelectionRecord::REACTION_RATE:
                if (rates && rates->hasReactionRates) {
                    dResult = rates->reactionRates[record.index];
                } 
                else {
                    dResult = 0;
                    impl->model->getReactionRates(1, &record.index, &dResult);
                }
                break;

            case SelectionRecord::FLOATING_AMOUNT_RATE:
                dResult = getFloatingAmountRate(record, rates);
                break;

            case SelectionRecord::FLOATING_CONCENTRATION_RATE: {
                dResult = getFloatingAmountRate(record, rates);
                std::stringstream err;
                try {
                    int compidx = impl->model->getCompartmentIndexForFloatingSpecies(record.index);
                    string compid = impl->model->getCompartmentId(compidx);
                    double comprate = getValue(compid + "'");
                    double compvol = getValue(compid);
                    double species_conc = getValue("[" + record.p1 + "]");
                    dResult = (dResult - (comprate * species_conc)) / compvol;
                }
                catch (std::invalid_argument) {
                    err << "No rate available for the concentration of floating species " << record.p1
                        << ": its compartment is defined by an assignment rule, and its rate of change cannot be calculated.";
                    throw std::invalid_argument(err.str());
                }
                break;
            }
            case SelectionRecord::BOUNDARY_CONCENTRATION_RATE: {
                dResult = 0;
                std::stringstream err;
                try {
                    dResult = getValue(record.p1 + "'");
                }
                catch (std::out_of_range) {
                    err << "No rate available for boundary species " << record.p1
                        << ": if it is defined by an assignment rule, its rate cannot be determined.";
                    throw std::invalid_argument(err.str());
                }
                try {
                    int compidx = impl->model->getCompartmentIndexForBoundarySpecies(record.index);
                    string compid = impl->model->getCompartmentId(compidx);
                    double comprate = getValue(compid + "'");
                    double compvol = getValue(compid);
                    double species_conc = getValue("[" + record.p1 + "]");
                    dResult = (dResult - (comprate * species_conc)) / compvol;
                }
                catch (std::invalid_argument) {
                    err << "No rate available for the concentration of boundary species " << record.p1
                        << ": its compartment is defined by an assignment rule, and its rate of change cannot be calculated.";
                    throw std::invalid_argument(err.str());
                }
                break;
            }
            case SelectionRecord::COMPARTMENT_RATE:
            case SelectionRecord::GLOBAL_PARAMETER_RATE:
            case SelectionRecord::BOUNDARY_AMOUNT_RATE: {
                dResult = 0;
                if (rates && rates->hasRateRuleRates) {
                    if (rates->assignmentRuleIds.count(record.p1) > 0) {
                        throw std::invalid_argument(assignedVolumeMessage(record.p1));
                    }
                    std::unordered_map<std::string, int>::const_iterator it = rates->rateRuleIndices.find(record.p1);
                    if (it != rates->rateRuleIndices.end()) {
                        dResult = rates->rateRuleRates[it->second];
                    }
                    break;
                }
                list<string> rrs, ars;
                impl->model->getRateRuleIds(rrs);
                impl->model->getAssignmentRuleIds(ars);
                for (list<string>::iterator ar = ars.begin(); ar != ars.end(); ar++) {
                    if (*ar == record.p1) {
                        throw std::invalid_argument(assignedVolumeMessage(record.p1));
                    }
                }
                int index = 0;
                for (list<string>::iterator rr = rrs.begin(); rr != rrs.end(); rr++) {
                    if (*rr == record.p1) {
                        impl->model->getRateRuleRates(1, &index, &dResult);
                        break;
                    }
                    index++;
                }
                break;
            }
            case SelectionRecord::COMPARTMENT:
                impl->model->getCompartmentVolumes(1, &record.index, &dResult);
                break;

            case SelectionRecord::GLOBAL_PARAMETER: {
                if (record.index > ((impl->model->getNumGlobalParameters()) - 1)) {
                    int index = record.index - impl->model->getNumGlobalParameters();
                    impl->model->getConservedMoietyValues(1, &index, &dResult);
                } else {
                    impl->model->getGlobalParameterValues(1, &record.index, &dResult);
                }
            }
                break;

            case SelectionRecord::FLOATING_AMOUNT:
                impl->model->getFloatingSpeciesAmounts(1, &record.index, &dResult);
                break;

            case SelectionRecord::BOUNDARY_AMOUNT:
                impl->model->getBoundarySpeciesAmounts(1, &record.index, &dResult);
                break;

            case SelectionRecord::ELASTICITY:
                dResult = getEE(record.p1, record.p2, false);
                break;

            case SelectionRecord::UNSCALED_ELASTICITY:
                dResult = getuEE(record.p1, record.p2, false);
                break;

            case SelectionRecord::CONTROL:
                dResult = getCC(record.p1, record.p2);
                break;

            case SelectionRecord::UNSCALED_CONTROL:
                dResult = getuCC(record.p1, record.p2);
                break;
            case SelectionRecord::EIGENVALUE_REAL: {
                std::string species = record.p1;
                int index = impl->model->getFloatingSpeciesIndex(species);

                if (index < 0) {
                    throw std::logic_error("Invalid species id" + record.p1 + " for eigenvalue");
                }

                std::vector<std::complex<double>> eig = getEigenValues(JACOBIAN_FULL);

                if (eig.size() <= index) {
                    // this should NEVER happen
                    throw std::runtime_error("Eigenvalues std::vector length less than species id");
                }

                return std::real(eig[index]);
            }
                break;
            case SelectionRecord::EIGENVALUE_IMAG: {
                std::string species = record.p1;
                int index = impl->model->getFloatingSpeciesIndex(species);

                if (index < 0) {
                    throw std::logic_error("Invalid species id" + record.p1 + " for eigenvalue");
                }

                std::vector<std::complex<double>> eig = getEigenValues(JACOBIAN_FULL);

                if (eig.size() <= index) {
                    // this should NEVER happen
                    throw std::runtime_error("Eigenvalues std::vector length less than species id");
                }

                return std::imag(eig[index]);
            }
                break;
            case SelectionRecord::EIGENVALUE_COMPLEX: {
                double real = getValue("eigenReal(" + record.p1 + ")");
                double imag = getValue("eigenImag(" + record.p1 + ")");
                if (imag == 0) {
                    return real;
                }
                std::stringstream err;
                err << "Eigenvalue is complex (" << real << "+" << imag
                    << "j):  unable to return value as a double.  Request the real and imaginary parts separately with 'eigenReal("
                    << record.p1 << ") and 'eigenImag(" << record.p1 << ").";
                throw std::invalid_argument(err.str());
            }
                break;
            case SelectionRecord::INITIAL_FLOATING_CONCENTRATION:
                impl->model->getFloatingSpeciesInitConcentrations(1, &record.index, &dResult);
                break;
            case SelectionRecord::INITIAL_FLOATING_AMOUNT:
                impl->model->getFloatingSpeciesInitAmounts(1, &record.index, &dResult);
                break;
            case SelectionRecord::INITIAL_BOUNDARY_CONCENTRATION:
                impl->model->getBoundarySpeciesInitConcentrations(1, &record.index, &dResult);
                break;
            case SelectionRecord::INITIAL_BOUNDARY_AMOUNT:
                impl->model->getBoundarySpeciesInitAmounts(1, &record.index, &dResult);
                break;
            case SelectionRecord::INITIAL_GLOBAL_PARAMETER:
                impl->model->getGlobalParameterInitValues(1, &record.index, &dResult);
                break;
            case SelectionRecord::INITIAL_COMPARTMENT:
                impl->model->getCompartmentInitVolumes(1, &record.index, &dResult);
                break;
            case SelectionRecord::STOICHIOMETRY:
                if (record.p2.empty()) {
                    // named form ("n"): the reference's own literal value,
                    // with no sign correction for reactant/product.
                    dResult = impl->model->getStoichiometry(record.index);
                }
                else {
                    // stoich(species, reaction) form: the raw
                    // stoichiometry-matrix cell, with no sign correction.
                    dResult = impl->model->getStoichiometry(
                        impl->model->getFloatingSpeciesIndex(record.p1),
                        impl->model->getReactionIndex(record.p2));
                }
                break;
            case SelectionRecord::INITIAL_STOICHIOMETRY:
                if (record.p2.empty()) {
                    dResult = impl->model->getInitStoichiometry(record.index);
                }
                else {
                    dResult = impl->model->getInitStoichiometry(
                        impl->model->getFloatingSpeciesIndex(record.p1),
                        impl->model->getReactionIndex(record.p2));
                }
                break;
            case SelectionRecord::MULTI_SPECIES_REFERENCE:
                dResult = impl->model->getMultiSpeciesReferenceValue(record.index);
                break;
            case SelectionRecord::INITIAL_MULTI_SPECIES_REFERENCE:
                dResult = impl->model->getInitMultiSpeciesReferenceValue(record.index);
                break;
            case SelectionRecord::TIME:
                dResult = getCurrentTime();
                break;
            default:
                dResult = 0.0;
                break;
        }
        return dResult;
    }

    double RoadRunner::getNthSelectedOutput(size_t index, double currentTime,
                                            const SelectedRates *rates) {
        const SelectionRecord &record = impl->mSelectionList[index];

        if (record.selectionType == SelectionRecord::TIME) {
            return currentTime;
        } else {
            return getValue(record, rates);
        }
    }

    const SelectedRates *RoadRunner::evaluateSelectedRates(const std::vector<SelectionRecord> &selections) {
        SelectedRates &rates = impl->selectedRates;
        rates.hasReactionRates = false;
        rates.hasAmountRates = false;
        rates.hasRateRuleRates = false;

        for (const SelectionRecord &record: selections) {
            switch (record.selectionType) {
                case SelectionRecord::REACTION_RATE:
                    rates.hasReactionRates = true;
                    break;
                case SelectionRecord::FLOATING_AMOUNT_RATE:
                case SelectionRecord::FLOATING_CONCENTRATION_RATE:
                    rates.hasAmountRates = true;
                    break;
                case SelectionRecord::COMPARTMENT_RATE:
                case SelectionRecord::GLOBAL_PARAMETER_RATE:
                case SelectionRecord::BOUNDARY_AMOUNT_RATE:
                    rates.hasRateRuleRates = true;
                    break;
                default:
                    break;
            }
        }

        if (!rates.hasReactionRates && !rates.hasAmountRates && !rates.hasRateRuleRates) {
            return nullptr;
        }

        if (rates.hasReactionRates) {
            rates.reactionRates.resize(impl->model->getNumReactions());
            impl->model->getReactionRates(rates.reactionRates.size(), nullptr, rates.reactionRates.data());
        }

        if (rates.hasAmountRates) {
            rates.amountRates.resize(impl->model->getNumIndFloatingSpecies());
            impl->model->getFloatingSpeciesAmountRates(rates.amountRates.size(), nullptr, rates.amountRates.data());
        }

        if (rates.hasRateRuleRates) {
            rates.rateRuleRates.resize(impl->model->getNumRateRules());
            if (!rates.rateRuleRates.empty()) {
                impl->model->getRateRuleRates(rates.rateRuleRates.size(), nullptr, rates.rateRuleRates.data());
            }

            std::list<std::string> ids;
            impl->model->getRateRuleIds(ids);
            rates.rateRuleIndices.clear();
            int index = 0;
            for (const std::string &id: ids) {
                rates.rateRuleIndices.emplace(id, index++);
            }

            ids.clear();
            impl->model->getAssignmentRuleIds(ids);
            rates.assignmentRuleIds.clear();
            rates.assignmentRuleIds.insert(ids.begin(), ids.end());
        }
        return &rates;
    }

    int RoadRunner::getTimeRowIndex() {
        for (u_int j = 0; j < impl->mSelectionList.size(); j++) {
            const SelectionRecord &record = impl->mSelectionList[j];
            if (record.selectionType == SelectionRecord::TIME) {
                return (int) j;
            }
        }
        // -1 for failure
        return -1;
    }

    void RoadRunner::getSelectedValues(ls::DoubleMatrix &results, int nRow, double currentTime) {
        const SelectedRates *rates = evaluateSelectedRates(impl->mSelectionList);
        for (u_int j = 0; j < impl->mSelectionList.size(); j++) {
            double out = getNthSelectedOutput(j, currentTime, rates);
            results(nRow, j) = out;
        }
    }

    void RoadRunner::getSelectedValues(std::vector<double> &results,
                                       double currentTime) {
        assert(results.size() == impl->mSelectionList.size()
               && "given std::vector and selection list different size");

        const SelectedRates *rates = evaluateSelectedRates(impl->mSelectionList);
        size_t size = results.size();
        for (size_t i = 0; i < size; ++i) {
            results[i] = getNthSelectedOutput(i, currentTime, rates);
        }
    }


    std::vector<double> RoadRunner::getConservedMoietyValues() {
        return getLibStruct()->getConservedSums();
    }

    namespace {
        void nameAlgebraicRules(libsbml::SBMLDocument* doc);
    }

    // A document with no model gets an empty one, as a new RoadRunner has, unless libSBML
    // reported errors reading it. Then the document is freed and rejected with those errors.
    static void ensureModelInDocument(libsbml::SBMLDocument *doc) {
        if (doc == nullptr) {
            throw std::runtime_error("Fatal SBML error, the SBML could not be read");
        }
        if (doc->getModel() != nullptr) {
            return;
        }
        if (doc->getNumErrors(libsbml::LIBSBML_SEV_ERROR) + doc->getNumErrors(libsbml::LIBSBML_SEV_FATAL) > 0) {
            std::string errors = doc->getErrorLog()->toString();
            delete doc;
            throw std::runtime_error("Fatal SBML error, errors in sbml document: " + errors);
        }
        doc->createModel();
    }

    void RoadRunner::load(const std::string &uriOrSbml, const Dictionary *dict) {
        std::string currentSBML = SBMLReader::read(uriOrSbml);

        // chomp any leading or trailing whitespace
        currentSBML = trim(currentSBML);

        impl->model.reset(nullptr);
        impl->pendingRuleRemovals.clear();

        delete impl->mLS;
        impl->mLS = NULL;

        if (dict) {
            impl->loadOpt = LoadSBMLOptions(dict);
        }

        // A read-only model has no setters, which resetting mutable initial conditions needs.
        if (impl->loadOpt.modelGeneratorOpt & LoadSBMLOptions::READ_ONLY) {
            impl->loadOpt.modelGeneratorOpt &= ~LoadSBMLOptions::MUTABLE_INITIAL_CONDITIONS;
        }

        // TODO: add documentation for validations
        if ((impl->loadOpt.loadFlags & LoadSBMLOptions::TURN_ON_VALIDATION) != 0) {
            std::string errors = validateSBML(currentSBML, VALIDATE_GENERAL | VALIDATE_IDENTIFIER | VALIDATE_MATHML |
                                                           VALIDATE_OVERDETERMINED);
            if (!errors.empty()) {
                throw std::runtime_error(errors.c_str());
            }
        }
        try {

            // the following lines load and compile the model. If anything fails here,
            // we validate the model to provide explicit details about where it
            // failed. Its *VERY* expensive to pre-validate the model.
            libsbml::SBMLReader reader;
            rrMtx.lock();
            libsbml::SBMLDocument* doc = reader.readSBMLFromString(currentSBML);
            rrMtx.unlock();
            ensureModelInDocument(doc);
            impl->document.reset(doc);
            std::string md5 = rr::getSBMLMD5(currentSBML, (int)impl->loadOpt.modelGeneratorOpt);

            // Fix various problems that might occur in incomplete SBML models.  This makes it out of sync with the md5 hash, but the hash still maps to a unique document.
            fixMissingStoichAndMath(impl->document.get());
            nameAlgebraicRules(impl->document.get());

            impl->model.reset(ExecutableModelFactory::createModel(impl->document.get(), md5, &impl->loadOpt));
        } catch (const rr::UninitializedValueException &e) {
            // catch specifically for UninitializedValueException, otherwise for some
            // reason the message is erased, and an 'unknown error' is displayed to the user.
            throw;
        } catch (const rrllvm::LLVMException &e) {
            // catch specifically for LLVMException, otherwise the exception type is removed,
            // and an 'unknown error' is displayed to the user.
            throw;
        }
        catch (const std::runtime_error &e) {
            throw;
        }
        catch (const std::domain_error& e) {
            throw;
        }
        catch (const std::exception &e) {
            std::string errors = validateSBML(impl->document.get());

            if (!errors.empty()) {
                rrLog(Logger::LOG_ERROR) << "Invalid SBML: " << std::endl << errors;
            }

            // re-throw the exception
            throw;
        }

        impl->syncAllSolversWithModel(impl->model.get());

        reset();
        if ((impl->loadOpt.loadFlags & LoadSBMLOptions::NO_DEFAULT_SELECTIONS) == 0) {
            createDefaultSelectionLists();
        }
    }

    bool RoadRunner::createDefaultSelectionLists() {
        bool result = true;

        //Create a default timecourse selectionlist
        if (!createDefaultTimeCourseSelectionList()) {
            rrLog(lDebug) << "Failed creating default timecourse selectionList.";
            result = false;
        } else {
            rrLog(lDebug) << "Created default TimeCourse selection list.";
        }

        //Create a defualt steady state selectionlist
        if ((impl->loadOpt.loadFlags & LoadSBMLOptions::NO_DEFAULT_STEADY_STATE_SELECTIONS) == 0 && !createDefaultSteadyStateSelectionList()) {
            rrLog(lDebug) << "Failed creating default steady state selectionList.";
            result = false;
        } else {
            rrLog(lDebug) << "Created default SteadyState selection list.";
        }
        return result;
    }

    bool RoadRunner::clearModel() {
        // The model owns the shared library (if it exists), when the model is deleted,
        // its dtor unloads the shared lib.
        impl->document.reset(new libsbml::SBMLDocument(3, 2));
        impl->document->createModel();
        if (impl->model) {
            impl->model = nullptr;

            delete impl->mLS;
            impl->mLS = NULL;
            return true;
        }
        return false;
    }

    void RoadRunner::reset() {
        uint opt1 = rr::Config::getInt(rr::Config::MODEL_RESET);

        reset(opt1);
        //With other fixes, this doesn't work:  it resets all global parameters when it shouldn't.
        //uint opt2 = rr::SelectionRecord::DEPENDENT_INITIAL_GLOBAL_PARAMETER;
        //reset((int) opt2 | opt1);
    }

    void RoadRunner::reset(int options) {
        impl->simulatedSinceReset = false;
        if (impl->model) {
            // model gets set to before time = 0
            impl->model->reset(options);

            if (!impl->integrator)
                throw std::runtime_error("No integrator set");

            // the restart tests the events at the start time of a simulation from time 0
            impl->integrator->setIntegrationStartTime(0.0);
            impl->model->setIntegrationStartTime(0.0);
            impl->integrator->restart(0.0);

            try {
                impl->model->testConstraints();
            }
            catch (const Exception &e) {
                rrLog(lWarning) << "Constraint Violated at time = 0\n" << e.Message();
            }
        }
    }

    void RoadRunner::resetSelectionLists() {
        createDefaultSelectionLists();
    }

    bool RoadRunner::populateResult() {
        std::vector<std::string> list(impl->mSelectionList.size());

        for (int i = 0; i < impl->mSelectionList.size(); ++i) {
            list[i] = impl->mSelectionList[i].to_string();
        }

        return true;
    }


    std::vector<rr::SelectionRecord> &RoadRunner::getSelections() {
        return impl->mSelectionList;
    }


    // Turns conserved moiety analysis on if the model has conserved moieties.
    // The structural analysis is much cheaper than regenerating the model, so
    // the model is only regenerated when there is something to convert.
    // `sbml` must hold the model's current stoichiometries.
    static void enableConservedMoietyAnalysisIfNeeded(RoadRunner &rr, const libsbml::Model *sbml) {
        try {
            if (ls::LibStructural(sbml).getDependentSpecies().empty()) {
                return;
            }
            rr.setConservedMoietyAnalysis(true);
            int numConservedMoieties = rr.getModel()->getNumConservedMoieties();
            if (numConservedMoieties == 0) {
                rr.setConservedMoietyAnalysis(false);
            } else {
                rrLog(Logger::LOG_WARNING) << "Turning on moiety conservation analysis because this model has "
                                           << numConservedMoieties << " conserved moieties";
            }
        } catch (const std::exception &e) {
            rrLog(Logger::LOG_WARNING) << "Skipping automatic conserved moiety analysis: " << e.what();
            rr.setConservedMoietyAnalysis(false);
        }
    }

    double RoadRunner::mcaSteadyState() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        SimulateOptions savedOpt = impl->simulateOpt;
        impl->simulateOpt.setStartTime(0);
        impl->simulateOpt.setDuration(10.0);
        impl->simulateOpt.setSteps(100);
        simulate();
        impl->simulateOpt = savedOpt;

        return steadyState();
    }

    double RoadRunner::steadyState(Dictionary *dict) {
        rrLog (Logger::LOG_DEBUG) << "RoadRunner::steadyState...";
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        // store the name of the solver for later use.
        const std::string &solverName = impl->steady_state_solver->getName();

        // automatic detection of requirement for conserved moiety analysis
        bool currentConservedMoietyAnalysisStatus = getConservedMoietyAnalysis();
        if (getSteadyStateSolver()->getValue("auto_moiety_analysis")) {
            rrLog(Logger::LOG_DEBUG) << "Checking whether moiety conservation analysis is needed" << std::endl;
            if (!impl->loadOpt.getConservedMoietyConversion()) {
                updateStoichiometriesWith(impl->document.get(), impl->model.get(), getReactionIds());
                enableConservedMoietyAnalysisIfNeeded(*this, impl->document->getModel());
            }
            getSteadyStateSolver()->setValue("auto_moiety_analysis", true);
        }

        metabolicControlCheck(impl->model.get());

        if (!impl->steady_state_solver) {
            rrLog(Logger::LOG_ERROR) << "No steady state solver";
            throw std::runtime_error("No steady state solver");
        }

        // apply user settings
        impl->steady_state_solver->updateSettings(dict);

        // initialize pointer to decorator
        // Decorators wrap the solve method and modifies its behaviour.
        // The first solve() method attempted is always the undecorated version
        // The first decorator applied is the first attempted to be executed.
        //  i.e. we try Presimulation then approximation.
        PresimulationProgramDecorator *presimDec = nullptr;
        ApproxSteadyStateDecorator *approxDec = nullptr;

        // copy of steady state solver pointer to put back after
        // were done with modifications
//    SteadyStateSolver* copyOfSSSolverPtr;

        // apply presimulation decorator if requested by user
        if (impl->steady_state_solver->getValue("allow_presimulation") &&
          !impl->steady_state_solver->hasPresimSetup()) {
            presimDec = new PresimulationProgramDecorator(impl->steady_state_solver);
            impl->steady_state_solver = presimDec;
        }

        // apply approximation decorator if requested by user
        if (impl->steady_state_solver->getValue("allow_approx") &&
          !impl->steady_state_solver->hasApproxSetup()) {
            approxDec = new ApproxSteadyStateDecorator(impl->steady_state_solver);
            impl->steady_state_solver = approxDec;
        }

        double ss = 0;
        try {
          ss = impl->steady_state_solver->solve();
        }
        catch (exception& e) {
          if (presimDec) {
            delete presimDec;
            presimDec = nullptr;
          }

          if (approxDec) {
            delete approxDec;
            approxDec = nullptr;
          }

          // put back to original type before return
          // so the next call to steadyState starts
          // without any decorators.
          setSteadyStateSolver(solverName);
          if (!currentConservedMoietyAnalysisStatus)
            setConservedMoietyAnalysis(currentConservedMoietyAnalysisStatus);
          throw;
        }

        if (presimDec) {
            delete presimDec;
            presimDec = nullptr;
        }

        if (approxDec) {
            delete approxDec;
            approxDec = nullptr;
        }

        // put back to original type before return
        // so the next call to steadyState starts
        // without any decorators.
        setSteadyStateSolver(solverName);
        if (!currentConservedMoietyAnalysisStatus)
            setConservedMoietyAnalysis(currentConservedMoietyAnalysisStatus);

        return ss;
    }


    ls::DoubleMatrix RoadRunner::steadyStateNamedArray(const Dictionary *dict) {
        steadyState();
        return getSteadyStateValuesNamedArray();
    }


    void RoadRunner::setConservedMoietyAnalysis(bool value) {
        get_self();

        bool previousValue = self.loadOpt.getConservedMoietyConversion();

        if (value == previousValue) {
            rrLog(lDebug) << "The compute and assign conservation laws flag already set to : " << toString(value);
            return;
        }

        self.loadOpt.setConservedMoietyConversion(value);

        if (self.model != NULL) {
            uint32_t savedOpt = self.loadOpt.modelGeneratorOpt;

            // have to reload
            self.loadOpt.modelGeneratorOpt |= LoadSBMLOptions::RECOMPILE;

            //We have to update the stoichiometries manually here:
            libsbml::SBMLDocument* olddoc = impl->document->clone();
            try {
                updateStoichiometriesWith(impl->document.get(), impl->model.get(), getReactionIds());
                regenerateModel(true);
            }
            catch (...) {
                // Avoid memory leak of 'olddoc' when regeneration fails, and
                // reset options.
                impl->document.reset(olddoc);
                self.loadOpt.modelGeneratorOpt = savedOpt;
                self.loadOpt.setConservedMoietyConversion(previousValue);
                throw;
            }
            //impl->document.reset(olddoc);
            delete olddoc;
            // restore original reload value
            self.loadOpt.modelGeneratorOpt = savedOpt;
        }
        getSteadyStateSolver()->setValue("auto_moiety_analysis", false);

    }


// [Help("Get scaled elasticity coefficient with respect to a global parameter or species")]
    double RoadRunner::getEE(const std::string &reactionName, const std::string &parameterName) {
        return getEE(reactionName, parameterName, true);
    }

    double
    RoadRunner::getEE(const std::string &reactionName, const std::string &parameterName, bool computeSteadyState) {
        ParameterType parameterType;
        int reactionIndex;
        int parameterIndex;

        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        // Check the reaction name
        if ((reactionIndex = impl->model->getReactionIndex(reactionName)) < 0) {
            throw CoreException(format("Unable to locate reaction name: [{0}]", reactionName));
        }

        // Find out what kind of parameter we are dealing with
        if ((parameterIndex = impl->model->getFloatingSpeciesIndex(parameterName)) >= 0) {
            parameterType = ptFloatingSpecies;
        } else if ((parameterIndex = impl->model->getBoundarySpeciesIndex(parameterName)) >= 0) {
            parameterType = ptBoundaryParameter;
        } else if ((parameterIndex = impl->model->getGlobalParameterIndex(parameterName)) >= 0) {
            parameterType = ptGlobalParameter;
        } else if ((parameterIndex = impl->model->getConservedMoietyIndex(parameterName)) >= 0) {
            throw std::invalid_argument("Cannot calculate elasticities for conserved moieties.");
        } else {
            throw CoreException(format("Unable to locate variable: [{0}]", parameterName));
        }


        double variableValue = 0;
        impl->model->getReactionRates(1, &reactionIndex, &variableValue);
        double parameterValue = impl->getParameterValue(parameterType, parameterIndex);
        if (variableValue == 0) {
            variableValue = 1e-12;
        }
        return getuEE(reactionName, parameterName, computeSteadyState) * parameterValue / variableValue;
    }

    double RoadRunner::getDiffStepSize() const {
        if (!impl)
            throw std::runtime_error("Missing impl");
        return impl->roadRunnerOptions.diffStepSize;
    }

    void RoadRunner::setDiffStepSize(double val) {
        if (!impl)
            throw std::runtime_error("Missing impl");
        impl->roadRunnerOptions.diffStepSize = val;
    }

    double RoadRunner::getSteadyStateThreshold() const {
        if (!impl)
            throw std::runtime_error("Missing impl");
        return impl->roadRunnerOptions.steadyStateThreshold;
    }

    void RoadRunner::setSteadyStateThreshold(double val) {
        if (!impl)
            throw std::runtime_error("Missing impl");
        impl->roadRunnerOptions.steadyStateThreshold = val;
    }

    double RoadRunner::getFluxThreshold() const {
        if (!impl)
            throw std::runtime_error("Missing impl");
        return impl->roadRunnerOptions.fluxThreshold;
    }

    void RoadRunner::setFluxThreshold(double val) {
        if (!impl)
            throw std::runtime_error("Missing impl");
        impl->roadRunnerOptions.fluxThreshold = val;
    }

    double RoadRunner::getuEE(const std::string &reactionName, const std::string &parameterName) {
        return getuEE(reactionName, parameterName, true);
    }

    void RoadRunner::fixDependentSpeciesValues(int except, double *ref) {
        int l = impl->model->getNumFloatingSpecies();
        double *vals = new double[l];
        impl->model->getFloatingSpeciesConcentrations(l, NULL, vals);
        for (int i = 0; i < l; ++i) {
            if (i != except && vals[i] != ref[i]) {
                impl->model->setFloatingSpeciesConcentrations(1, &i, &ref[i]);
            }
        }
        delete[] vals;
    }

    bool RoadRunner::llvmInitialized = false;

    void RoadRunner::initLLVM() {
        // only do this once
        std::lock_guard<std::mutex> lock(rrMtx);
        if (!llvmInitialized) {
            /**
             * The main program should call this function to
             * initialize the native target corresponding to the host.  This is useful
             * for JIT applications to ensure that the target gets linked in correctly.
             * It is legal for a client to make multiple calls to this function.
             */
            llvm::InitializeNativeTarget(); // looks like this has been renamed to LLVMInitializeNativeTarget: https://stackoverflow.com/a/21149010/3059024

            /**
             * The main program should call
             * this function to initialize the native target assembly (asm) printer.
             */
            llvm::InitializeNativeTargetAsmPrinter();

            /**
             * The main program should call
             *  this function to initialize the native target assembly (asm) parser.
             */
            llvm::InitializeNativeTargetAsmParser();

            rrLogInfo << getVersionStr(VERSIONSTR_OPENBLAS);

            llvmInitialized = true;
        }
    }

    double
    RoadRunner::getuEE(const std::string &reactionName, const std::string &parameterName, bool computeSteadystate) {
        try {
            if (!impl->model) {
                throw CoreException(gEmptyModelMessage);
            }

            ParameterType parameterType;
            double originalParameterValue;
            int reactionIndex;
            int parameterIndex;

            int l = impl->model->getNumFloatingSpecies();
            double* ref = new double[l];
            impl->model->getFloatingSpeciesConcentrations(l, NULL, ref);

            // Check the reaction name
            if ((reactionIndex = impl->model->getReactionIndex(reactionName)) < 0) {
                throw CoreException("Unable to locate reaction name: [" + reactionName + "]");
            }

            // Find out what kind of parameter we are dealing with
            if ((parameterIndex = impl->model->getFloatingSpeciesIndex(parameterName)) >= 0) {
                parameterType = ptFloatingSpecies;
                originalParameterValue = 0;
                impl->model->getFloatingSpeciesConcentrations(1, &parameterIndex, &originalParameterValue);
            }
            else if ((parameterIndex = impl->model->getBoundarySpeciesIndex(parameterName)) >= 0) {
                parameterType = ptBoundaryParameter;
                originalParameterValue = 0;
                impl->model->getBoundarySpeciesConcentrations(1, &parameterIndex, &originalParameterValue);
            }
            else if ((parameterIndex = impl->model->getGlobalParameterIndex(parameterName)) >= 0) {
                if (impl->model->getConservedMoietyIndex(parameterName) >= 0) {
                    throw std::invalid_argument("Cannot calculate elasticities for conserved moieties.");
                }
                parameterType = ptGlobalParameter;
                originalParameterValue = 0;
                impl->model->getGlobalParameterValues(1, &parameterIndex, &originalParameterValue);
            }
            else if ((parameterIndex = impl->model->getConservedMoietyIndex(parameterName)) >= 0) {
                parameterType = ptConservationParameter;
                originalParameterValue = 0;
                impl->model->getConservedMoietyValues(1, &parameterIndex, &originalParameterValue);
            }
            else {
                throw CoreException("Unable to locate variable: [" + parameterName + "]");
            }

            double hstep = differentiationStepSize(originalParameterValue,
                                                   impl->roadRunnerOptions.diffStepSize);

            impl->setParameterValue(parameterType, parameterIndex, originalParameterValue + hstep);
            fixDependentSpeciesValues(parameterIndex, ref);
            double fi = 0;
            impl->model->getReactionRates(1, &reactionIndex, &fi);

            impl->setParameterValue(parameterType, parameterIndex, originalParameterValue + 2 * hstep);
            fixDependentSpeciesValues(parameterIndex, ref);
            double fi2 = 0;
            impl->model->getReactionRates(1, &reactionIndex, &fi2);

            impl->setParameterValue(parameterType, parameterIndex, originalParameterValue - hstep);
            fixDependentSpeciesValues(parameterIndex, ref);
            double fd = 0;
            impl->model->getReactionRates(1, &reactionIndex, &fd);

            impl->setParameterValue(parameterType, parameterIndex, originalParameterValue - 2 * hstep);
            fixDependentSpeciesValues(parameterIndex, ref);
            double fd2 = 0;
            impl->model->getReactionRates(1, &reactionIndex, &fd2);

            // restore original value
            impl->setParameterValue(parameterType, parameterIndex, originalParameterValue);
            fixDependentSpeciesValues(-1, ref);

            // Use instead the 5th order approximation double unscaledValue = (0.5/hstep)*(fi-fd);
            // The following separated lines avoid small amounts of roundoff error
            double f1 = fd2 + 8 * fi;
            double f2 = -(8 * fd + fi2);

            delete[] ref;

            return 1 / (12 * hstep) * (f1 + f2);
        }
        catch (const Exception& e) {
            throw CoreException("Unexpected error from getuEE(): " + e.Message());
        }
    }

    // Help("Updates the model based on all recent changes")
    void RoadRunner::evalModel() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }
        impl->model->getStateVectorRate(impl->model->getTime(), 0);
    }

    bool hasTime(const libsbml::ASTNode* astn)
    {
        if (astn->getType() == libsbml::AST_NAME_TIME) {
            return true;
        }
        for (int c = 0; c < astn->getNumChildren(); c++) {
            if (hasTime(astn->getChild(c))) {
                return true;
            }
        }
        return false;
    }

    // The length of a step from start to end, for an integrator that finds the end of the step by adding
    // the length to start.  That sum can be a unit in the last place beyond end, which puts an event at
    // that time at the end of the step.  The length is adjusted so that the sum is as close to end as it
    // can be without passing it.
    static double stepLengthToEnd(double start, double end) {
        double length = end - start;
        if (length > 0) {
            for (int n = 0; n < 4 && start + length > end; n++) {
                length = std::nextafter(length, 0.0);
            }
            for (int n = 0; n < 4 && start + std::nextafter(length, HUGE_VAL) <= end; n++) {
                length = std::nextafter(length, HUGE_VAL);
            }
        }
        return length;
    }

    const ls::DoubleMatrix* RoadRunner::simulate(const SimulateOptions* opt) {
        get_self();
        check_model();

        if (opt) {
            self.simulateOpt = *opt;
        }

        if (impl->isCompleteFBC()) {
            rrLog(Logger::LOG_ERROR) << "FBC model discovered, but not simulatable.";
            throw std::domain_error("This SBML model contains information from the 'fbc' package for Flux Balance Control analysis, or constraint-based modeling.  These models can be analyzed but not simulated by roadrunner or tellurium.  The most popular software package that supports fbc (as of 2023) is COBRA (https://opencobra.github.io/), and other software packages exist as well.");

        }

        if (self.integrator->getName() == "gillespie") {
            // Throw error if model has rate rules.
            if (self.model->getNumRateRules() > 0) {
                std::stringstream err;
                err << "The gillespie integrator is unable to simulate a model with rate rules.  Either change the rate rules into reactions, or remove them from the model.  The IDs of elements with rate rules are: ";
                list<string> rrids;
                self.model->getRateRuleIds(rrids);
                for (auto rr = rrids.begin(); rr != rrids.end(); rr++) {
                    err << *rr;
                    if (rr != rrids.begin()) {
                        err << ", ";
                    }
                }
                err << ".";
                throw std::domain_error(err.str());
            }
            // Warn if event triggers have time in them.
            const libsbml::ListOfEvents* loe = self.document->getModel()->getListOfEvents();
            for (int e = 0; e < loe->size(); e++) {
                const libsbml::Event* event = loe->get(e);
                const libsbml::ASTNode* trigger = event->getTrigger()->getMath();
                if (hasTime(trigger)) {
                    rrLog(Logger::LOG_ERROR) << "An event involving 'time' is present in this model, but time is not treated continuously in a gillespie simulation.  Continuing, but the simulation will not be precise.  Consider changing the trigger to involve species levels instead.";
                }
                if (event->isSetDelay()) {
                    rrLog(Logger::LOG_ERROR) << "An event with a delay is present in this model, but time is not treated continuously in a gillespie simulation.  Continuing, but the delay will not be precise.  Consider changing the trigger to not have a delay instead.";
                }
            }
            //Tell the gillespie integrator whether or not 'time' is a factor.
            GillespieIntegrator* gi = static_cast<GillespieIntegrator*>(self.integrator);
            gi->setTimeDependentRates(false);
            const libsbml::ListOfReactions* lor = self.document->getModel()->getListOfReactions();
            for (int r = 0; r < lor->size(); r++) {
              const libsbml::Reaction* rxn = lor->get(r);
              const libsbml::ASTNode* kl = rxn->getKineticLaw()->getMath();
              if (hasTime(kl)) {
                gi->setTimeDependentRates(true);
              }
            }
            const libsbml::ListOfRules* lorules = self.document->getModel()->getListOfRules();
            for (int r = 0; r < lorules->size(); r++) {
              const libsbml::Rule* rule = lorules->get(r);
              if (rule->isAssignment()) {
                const libsbml::ASTNode* ar = rule->getMath();
                if (hasTime(ar)) {
                  gi->setTimeDependentRates(true);
                }
              }
            }
        }

        applySimulateOptions();

        const double timeStart = self.simulateOpt.start;
        self.integrator->setIntegrationStartTime(self.simulateOpt.start);
        // the statistics of the integrator are those of this simulation
        self.integrator->resetStatistics();
        self.model->setIntegrationStartTime(self.simulateOpt.start);

        const double timeEnd = self.simulateOpt.duration + self.simulateOpt.start;

        impl->simulatedSinceReset = true;

        const std::vector<SelectionRecord> &selList = getSelectionList();
        bool writeToFile = !self.simulateOpt.output_file.empty() && !selList.empty();
        std::string outfname = changeFileExtensionTo(self.simulateOpt.output_file, ".csv");
        std::ofstream outfile;
        int kRowsPerWrite = rr::Config::K_ROWS_PER_WRITE;  // only write to outfile every k rows processed
        if (kRowsPerWrite < 1) {
            // there are no checks for validity in rrConfig, so the check is done here.
            throw std::invalid_argument("Config.K_ROWS_PER_WRITE should be at least 1.");
        }
        // used only for initializing double matrices for fixed time step simulations
        // if writing to output file, this is kRowsPerWrite, i.e. the buffer matrix size
        // otherwise this is just the full matrix size
        unsigned int bufSize = writeToFile ? kRowsPerWrite : (self.simulateOpt.steps + 1);
        if (writeToFile) {
            std::string outfname = changeFileExtensionTo(self.simulateOpt.output_file, ".csv");
            rrLog(Logger::LOG_DEBUG) << "Writing simulation result to output file '" << outfname
                                     << "'...";
            outfile = std::ofstream();
            outfile.open(outfname);
            if (!outfile) {
                std::ostringstream ss;
                ss << "cannot open file '" << outfname << "' for writing.";
                throw std::invalid_argument(ss.str());
            }

            // write header
            outfile << selList[0].to_string();
            for (int i = 1; i < selList.size(); i++) {
                outfile << "," << selList[i].to_string();
            }
            outfile << "\n";
        }

        // evalute the model with its current state
        self.model->getStateVectorRate(timeStart, 0, 0);
        // Variable Time Step Integration
        if (self.integrator->hasValue("variable_step_size") && self.integrator->getValue("variable_step_size")) {
            rrLog(Logger::LOG_INFORMATION) << "Performing variable step integration";

            int max_output_rows = Config::getInt(Config::MAX_OUTPUT_ROWS);
            if (self.integrator->hasValue("max_output_rows")) {
                max_output_rows = (int) self.integrator->getValue("max_output_rows");
            }

            if (self.simulateOpt.duration <= 0 && self.simulateOpt.steps <= 0) {
                throw CoreException(
                        "For simulations with variable step sizes, you must either set a time duration, or set the total number of steps to take.  Neither were set.");
            }

            DoubleVectorList results;
            std::vector<double> row(self.mSelectionList.size());

            try {
                // add current state as first row
                getSelectedValues(row, timeStart);
                results.push_back(row);

                self.integrator->restart(timeStart);

                double tout = timeStart;
                double last_tout = tout;

                // optimiziation for certain getValue operations.
                self.model->setIntegration(true);

                int i = 1;

                // If there is an output file, do not place a constraint on max output rows
                while (((self.simulateOpt.duration && tout <= timeEnd) ||
                        (!self.simulateOpt.duration && self.simulateOpt.steps && i < self.simulateOpt.steps)) &&
                       (writeToFile || !max_output_rows || i < max_output_rows)) {
                    // "flush" results to file
                    if (writeToFile && results.size() >= kRowsPerWrite) {
                        writeDoubleVectorListToStream(outfile, results);
                        results.clear();
                    }

                    rrLog(Logger::LOG_DEBUG) << "variable step, start: " << tout
                                             << ", end: " << timeEnd;
                    tout = self.integrator->integrate(tout, stepLengthToEnd(tout, timeEnd));

                    //If tout is larger than timeEnd but not infinite, this is actually OK, because
                    // it means that we're just taking a certain number of steps and don't care
                    // about the time.
                    if (!isfinite(tout) || (tout == timeEnd)) {
                        // time step is at infinity or maximum so bail, but get the last value
                        getSelectedValues(row, timeEnd);
                        results.push_back(row);
                        break;
                    }

                    getSelectedValues(row, tout);

                    // use interpolation to ensure last time point is requested end time
                    if (tout > timeEnd) {
                        if (!getIntegrator()) {
                            // should never happen
                            throw CoreException("No integrator selected in call to simulate");
                        }

                        if (getIntegrator()->getName() == "gillespie") {
                            // stochastic simulations use flat interpolation
                            rrLog(Logger::LOG_DEBUG)
                                << "simulate: use flat interpolation for last value with timeEnd = " << timeEnd
                                << ", tout = " << tout << ", last_tout = " << last_tout;

                            for (int n = 0; n < row.size(); ++n) {
                                row.at(n) = results.back().at(n);
                            }

                            int itime = getTimeRowIndex();

                            if (itime >= 0) {
                                row.at(itime) = timeEnd;
                            }
                        } else if (getIntegrator()->interpolateToTime(timeEnd)) {
                            // ODE simulations: the integrator evaluates its own (dense output)
                            // solution at the end time, which is as accurate as the other rows.
                            // The model is now at timeEnd.
                            rrLog(Logger::LOG_DEBUG)
                                << "simulate: use the integrator's dense output for last value with timeEnd = " << timeEnd
                                << ", tout = " << tout << ", last_tout = " << last_tout;

                            getSelectedValues(row, timeEnd);
                        } else {
                            // integrators without dense output use linear interpolation
                            double alpha = (timeEnd - last_tout) / (tout - last_tout);
                            rrLog(Logger::LOG_DEBUG)
                                << "simulate: use linear interpolation for last value with timeEnd = " << timeEnd
                                << ", tout = " << tout << ", last_tout = " << last_tout;

                            for (int n = 0; n < row.size(); ++n) {
                                row.at(n) = results.back().at(n) + alpha * (row.at(n) - results.back().at(n));
                            }
                        }
                    } else {
                        last_tout = tout;
                    }

                    results.push_back(row);

                    ++i;
                }
                // flush leftover result
                if (writeToFile && results.size() > 0) {
                    writeDoubleVectorListToStream(outfile, results);
                    results.clear();
                }
            }
            catch (EventListenerException &e) {
                rrLog(Logger::LOG_NOTICE) << e.what();
            }

            // stuff list values into result matrix
            self.simulationResult.resize(static_cast<unsigned int>(results.size()),
                                         static_cast<unsigned int>(row.size()));
            uint rowi = 0;
            for (DoubleVectorList::const_iterator i = results.begin();
                 i != results.end(); ++i, ++rowi) {
                // evidently [] operator gets row, go figure...
                double *prow = self.simulationResult[rowi];
                std::copy(i->begin(), i->end(), prow);
            }
        }

            // Stochastic Fixed Step Integration
            // do fixed time step simulation, these are different for deterministic
            // and stochastic.
        else if (self.integrator->getIntegrationMethod() == Integrator::Stochastic) {
            rrLog(Logger::LOG_INFORMATION)
                << "Performing stochastic fixed step integration for "
                << self.simulateOpt.steps + 1 << " steps";

            int numPoints = self.simulateOpt.steps + 1;

            if (numPoints <= 1) {
                numPoints = 2;
            }

            unsigned int nrCols = static_cast<unsigned int>(self.mSelectionList.size());

            rrLog(Logger::LOG_DEBUG) << "starting simulation with " << nrCols << " selected columns";

            // ignored if same
            self.simulationResult.resize(bufSize, nrCols);

            try {
                // add current state as first row
                getSelectedValues(self.simulationResult, 0, timeStart);

                self.integrator->restart(timeStart);

                double tout = timeStart;           // the exact times the integrator returns

                // for writing to file; only used if output_file is specified
                // this gets reset to 0 when the buffer matrix is written to output and cleared
                int bufIndex = 1;
                // index gets bumped in do-while loop.
                for (int i = 1; i < self.simulateOpt.steps + 1;) {
                    double next = self.simulateOpt.getNext(i);
                    rrLog(Logger::LOG_DEBUG) << "step: " << i << "t0: " << tout << "hstep: " << next - tout;

                    // stochastic frequently overshoots time end
                    // may also be infinite
                    tout = self.integrator->integrate(tout, next - tout);

                    assert((tout >= next)
                           && "stochastic integrator did not integrate to end time");
                    // get the output, always get at least one output
                    do {
                        if (writeToFile && bufIndex == kRowsPerWrite) {
                            writeDoubleMatrixToStream(outfile, self.simulationResult, bufIndex);
                            // clear results
                            self.simulationResult = ls::DoubleMatrix(bufSize, nrCols);
                            bufIndex = 0;
                        }
                        getSelectedValues(self.simulationResult, i, next);
                        i++;
                        bufIndex++;
                        next = self.simulateOpt.getNext(i);
                    } while ((i < self.simulateOpt.steps + 1) && tout > next);
                }
                // write leftover stuff
                if (writeToFile) {
                    if (bufIndex >= 1) {
                        writeDoubleMatrixToStream(outfile, self.simulationResult, bufIndex);
                    }
                    self.simulationResult = ls::DoubleMatrix();
                }
            }
            catch (EventListenerException &e) {
                rrLog(Logger::LOG_NOTICE) << e.what();
            }
        }

            // Deterministic Fixed Step Integration
        else {
            rrLog(Logger::LOG_INFORMATION)
                << "Performing deterministic fixed step integration for  "
                << self.simulateOpt.steps + 1 << " steps";
            // always have 1 more number of time points than we do steps (or intervals)
            int numPoints = self.simulateOpt.steps + 1;

            if (numPoints <= 1) {
                numPoints = 2;
            }

            unsigned int nrCols = static_cast<unsigned int>(self.mSelectionList.size());

            rrLog(Logger::LOG_DEBUG) << "starting simulation with " << nrCols << " selected columns";

            // ignored if same
            self.simulationResult.resize(bufSize, nrCols);

            try {
                // add current state as first row
                getSelectedValues(self.simulationResult, 0, timeStart);

                self.integrator->restart(timeStart);

                // optimiziation for certain getValue operations.
                self.model->setIntegration(true);

                double tout = timeStart;

                // for write to file
                int bufIndex = 1;

                // integrate
                for (int i = 1; i < self.simulateOpt.steps + 1; i++, bufIndex++) {
                    if (writeToFile && bufIndex == kRowsPerWrite) {
                        writeDoubleMatrixToStream(outfile, self.simulationResult, bufIndex);
                        // clear buf
                        self.simulationResult = ls::DoubleMatrix(bufSize, nrCols);
                        bufIndex = 0;
                    }
                    rrLog(Logger::LOG_DEBUG) << "Step " << i;
                    double next = self.simulateOpt.getNext(i);
                    double itime = self.integrator->integrate(tout, stepLengthToEnd(tout, next));

                    // the test suite is extremly sensitive to time differences,
                    // so need to use the *exact* time here. occasionally the integrator
                    // will return a value just slightly off from the exact time
                    // value.
                    tout = next;
                    getSelectedValues(self.simulationResult, bufIndex, tout);
                }
                // write leftover stuff
                if (writeToFile) {
                    if (bufIndex >= 1) {
                        writeDoubleMatrixToStream(outfile, self.simulationResult, bufIndex);
                    }
                    self.simulationResult = ls::DoubleMatrix();
                }
            }
            catch (EventListenerException &e) {
                rrLog(Logger::LOG_NOTICE) << e.what();
            }
        }

        // done with integration

        self.model->setIntegration(false);

        rrLog(Logger::LOG_DEBUG) << "Simulation done.";

        return &self.simulationResult;
    }

    const ls::DoubleMatrix *RoadRunner::simulate(double start, double duration, int points) {
        // Use existing simulateOpt, so we don't lose other options in it.
        get_self();
        self.simulateOpt.setStartTime(start);
        self.simulateOpt.setDuration(duration);
        // substract 1 so that start, stop, num has the same meaning as it does in numpy functions
        // i.e. see https://numpy.org/doc/stable/reference/generated/numpy.linspace.html
        self.simulateOpt.setSteps(points - 1);
        return simulate();
    }

    const ls::DoubleMatrix *RoadRunner::simulate(const std::vector<double> &times) {
        get_self();
        self.simulateOpt.setTimes(times);
        return simulate();
    }

    Matrix3D<double, double> RoadRunner::timeSeriesSensitivities(
            double start, double stop, int num,
            std::vector<std::string> params,
            std::vector<std::string> species,
            int k) {
        auto tsSensSolver = dynamic_cast<TimeSeriesSensitivitySolver *>(getSensitivitySolver());

        return tsSensSolver->solveSensitivities(
                start, stop, num, std::move(params), std::move(species), k);
    }

    double RoadRunner::oneStep(const double currentTime, const double stepSize, const bool reset) {
        get_self();
        check_model();
        applySimulateOptions();

        try {
            if (reset) {
                self.integrator->resetStatistics();
                self.integrator->restart(currentTime);
            }
            return self.integrator->integrate(currentTime, stepSize);
        }
        catch (EventListenerException &e) {
            rrLog(Logger::LOG_NOTICE) << e.what();
            return self.model->getTime();
        }
    }


    double RoadRunner::internalOneStep(const double currentTime, const double stepSize, const bool reset) {
        get_self();
        check_model();
        applySimulateOptions();
        double endTime;

        bool temp_var = self.integrator->getValue("variable_step_size");
        self.integrator->setValue("variable_step_size", Setting(true));

        try {
            if (reset) {
                self.integrator->resetStatistics();
                self.integrator->restart(currentTime);
            }
            endTime = self.integrator->integrate(currentTime, stepSize);
            self.integrator->setValue("variable_step_size", Setting(temp_var));
            rrLog(Logger::LOG_DEBUG) << "internalOneStep: " << endTime;
            return endTime;
        }
        catch (EventListenerException &e) {
            rrLog(Logger::LOG_NOTICE) << e.what();
            endTime = self.model->getTime();
            self.integrator->setValue("variable_step_size", Setting(temp_var));
            return endTime;
        }
    }


    std::vector<std::complex<double>> RoadRunner::getFullEigenValues() {
        return getEigenValues(JACOBIAN_FULL);
    }


    std::vector<std::complex<double>> RoadRunner::getReducedEigenValues() {
        return getEigenValues(JACOBIAN_REDUCED);
    }

    std::vector<std::complex<double> > RoadRunner::getEigenValues(RoadRunner::JacobianMode mode) {
        check_model();
        ls::DoubleMatrix mat;

        if (mode == JACOBIAN_FULL) {
            mat = getFullJacobian();
        } else {
            mat = getReducedJacobian();
        }
        return ls::getEigenValues(mat);
    }


    DoubleMatrix RoadRunner::getFullEigenValuesNamedArray() {
        return getEigenValuesNamedArray(JACOBIAN_FULL);
    }

    DoubleMatrix RoadRunner::getReducedEigenValuesNamedArray() {
        return getEigenValuesNamedArray(JACOBIAN_REDUCED);
    }


    DoubleMatrix RoadRunner::getEigenValuesNamedArray(RoadRunner::JacobianMode mode) {
        check_model();
        DoubleMatrix mat;

        if (mode == JACOBIAN_FULL) {
            mat = getFullJacobian();
        } else {
            mat = getReducedJacobian();
        }
        std::vector<std::complex<double> > eigens = ls::getEigenValues(mat);
        //std::vector< std::complex<double> > eigens = getEigenValues(mode);
        DoubleMatrix v(eigens.size(), 2);
        for (unsigned int i = 0; i < eigens.size(); i++) {
            v(i, 0) = std::real(eigens[i]);
            v(i, 1) = std::imag(eigens[i]);
        }
        v.setRowNames(mat.getRowNames());
        std::vector<std::string> colnames;
        colnames.push_back("real");
        colnames.push_back("imaginary");
        v.setColNames(colnames);
        return v;
    }


    ls::DoubleMatrix RoadRunner::getFloatingSpeciesAmountsNamedArray() {
        check_model();

        int l = impl->model->getNumFloatingSpecies();

        double *vals = new double[l];
        impl->model->getFloatingSpeciesAmounts(l, NULL, vals);

        LibStructural *ls = getLibStruct();
        ls::DoubleMatrix v(1, l);

        for (int i = 0; i < l; ++i)
            v(0, i) = vals[i];

        delete[] vals;

        v.setColNames(getFloatingSpeciesIds());

        return v;
    }

    ls::DoubleMatrix RoadRunner::getFloatingSpeciesConcentrationsNamedArray() {
        check_model();

        int l = impl->model->getNumFloatingSpecies();

        double *vals = new double[l];
        impl->model->getFloatingSpeciesConcentrations(l, NULL, vals);

        LibStructural *ls = getLibStruct();
        ls::DoubleMatrix v(1, l);

        for (int i = 0; i < l; ++i)
            v(0, i) = vals[i];

        delete[] vals;

        v.setColNames(getFloatingSpeciesIds());

        return v;
    }

    std::vector<double> RoadRunner::getIndependentFloatingSpeciesAmountsV() {
        check_model();

        std::vector<double> result(getNumberOfIndependentSpecies(), 0);
        //The independent species are at the beginning of the vector
        if (result.size()) {
            impl->model->getFloatingSpeciesAmounts(result.size(), 0, &result[0]);
        }
        return result;
    }

    std::vector<double> RoadRunner::getDependentFloatingSpeciesAmountsV() {
        check_model();

        std::vector<double> result(getNumberOfDependentSpecies(), 0);
        //The dependent species are after the independent ones
        if (result.size()) {
            int indfloats = getNumberOfIndependentSpecies();
            impl->model->getFloatingSpeciesAmounts(result.size(), &indfloats, &result[0]);
        }
        return result;
    }

    std::vector<double> RoadRunner::getIndependentFloatingSpeciesConcentrationsV() {
        check_model();

        std::vector<double> result(getNumberOfIndependentSpecies(), 0);
        //The independent species are at the beginning of the vector
        if (result.size()) {
            impl->model->getFloatingSpeciesConcentrations(result.size(), 0, &result[0]);
        }
        return result;
    }

    std::vector<double> RoadRunner::getDependentFloatingSpeciesConcentrationsV() {
        check_model();

        std::vector<double> result(getNumberOfDependentSpecies(), 0);
        //The dependent species are after the independent ones
        if (result.size()) {
            int indfloats = getNumberOfIndependentSpecies();
            impl->model->getFloatingSpeciesConcentrations(result.size(), &indfloats, &result[0]);
        }
        return result;
    }

    ls::DoubleMatrix RoadRunner::getIndependentFloatingSpeciesAmountsNamedArray() {
        check_model();

        size_t num_ind = getNumberOfIndependentSpecies();
        ls::DoubleMatrix result(1, num_ind);

        std::vector<double> vals = getIndependentFloatingSpeciesAmountsV();

        for (int i = 0; i < num_ind; i++) {
            result(0, i) = vals[i];
        }

        result.setColNames(getIndependentFloatingSpeciesIds());
        return result;
    }

    ls::DoubleMatrix RoadRunner::getDependentFloatingSpeciesAmountsNamedArray() {
        check_model();

        size_t num_dep = getNumberOfDependentSpecies();
        ls::DoubleMatrix result(1, num_dep);

        std::vector<double> vals = getDependentFloatingSpeciesAmountsV();

        for (int i = 0; i < num_dep; i++) {
            result(0, i) = vals[i];
        }

        result.setColNames(getDependentFloatingSpeciesIds());
        return result;
    }

    ls::DoubleMatrix RoadRunner::getIndependentFloatingSpeciesConcentrationsNamedArray() {
        check_model();

        size_t num_ind = getNumberOfIndependentSpecies();
        ls::DoubleMatrix result(1, num_ind);

        std::vector<double> vals = getIndependentFloatingSpeciesConcentrationsV();

        for (int i = 0; i < num_ind; i++) {
            result(0, i) = vals[i];
        }

        result.setColNames(getIndependentFloatingSpeciesIds());
        return result;
    }

    ls::DoubleMatrix RoadRunner::getDependentFloatingSpeciesConcentrationsNamedArray() {
        check_model();

        size_t num_dep = getNumberOfDependentSpecies();
        ls::DoubleMatrix result(1, num_dep);

        std::vector<double> vals = getDependentFloatingSpeciesConcentrationsV();

        for (int i = 0; i < num_dep; i++) {
            result(0, i) = vals[i];
        }

        result.setColNames(getDependentFloatingSpeciesIds());
        return result;
    }


    std::vector<double> RoadRunner::getRatesOfChange() {
        check_model();

        int ssvl = impl->model->getStateVector(NULL);
        double *vals = new double[ssvl];
        double *ssv = new double[ssvl];
        std::vector<double> v(ssvl);

        impl->model->getStateVector(ssv);
        impl->model->getStateVectorRate(impl->model->getTime(), ssv, vals);

        if (getConservedMoietyAnalysis()) {
            LibStructural *ls = getLibStruct();
            ls::DoubleMatrix lm = *ls->getLinkMatrix();

            for (int i = 0; i < ssvl; ++i) {
                double sum = 0;
                for (int j = 0; j < ssvl; ++j) {
                    sum += lm[i][j] * vals[j];
                }
                v[i] = sum;
            }
        } else {
            for (int i = 0; i < ssvl; ++i)
                v[i] = vals[i];
        }

        delete[] vals;
        delete[] ssv;

        return v;
    }

    ls::DoubleMatrix RoadRunner::getRatesOfChangeNamedArray() {
        check_model();

        int ssvl = impl->model->getStateVector(NULL);
        double *vals = new double[ssvl];
        double *ssv = new double[ssvl];
        ls::DoubleMatrix v(1, ssvl);

        impl->model->getStateVector(ssv);
        impl->model->getStateVectorRate(impl->model->getTime(), ssv, vals);
        if (getConservedMoietyAnalysis()) {
            LibStructural *ls = getLibStruct();
            ls::DoubleMatrix lm = *ls->getLinkMatrix();

            for (int i = 0; i < ssvl; ++i) {
                double sum = 0;
                for (int j = 0; j < ssvl; ++j) {
                    sum += lm[i][j] * vals[j];
                }
                v(0, i) = sum;
            }
        } else {
            for (int i = 0; i < ssvl; ++i)
                v(0, i) = vals[i];
        }

        delete[] vals;
        delete[] ssv;

        v.setColNames(getRateOfChangeIds());

        return v;
    }

    std::vector<double> RoadRunner::getIndependentRatesOfChange() {
        check_model();

        std::vector<std::string> idfsId = getIndependentFloatingSpeciesIds();
        std::vector<std::string> fsId = getFloatingSpeciesIds();
        size_t nindep = idfsId.size();
        std::vector<double> v(nindep);

        std::vector<double> rate = getRatesOfChange();

        for (int i = 0; i < nindep; ++i) {
            std::vector<std::string>::iterator it = find(fsId.begin(), fsId.end(), idfsId[i]);
            size_t index = distance(fsId.begin(), it);

            v[i] = rate[index];
        }

        return v;
    }

    ls::DoubleMatrix RoadRunner::getIndependentRatesOfChangeNamedArray() {
        check_model();

        vector<double> vals = getIndependentRatesOfChange();
        int nindep = vals.size();
        ls::DoubleMatrix v(1, nindep);

        for (int i = 0; i < nindep; ++i) {
            v(0, i) = vals[i];
        }

        v.setColNames(getIndependentFloatingSpeciesIds());

        return v;
    }

    std::vector<double> RoadRunner::getDependentRatesOfChange() {
        check_model();

        std::vector<std::string> dfsId = getDependentFloatingSpeciesIds();
        std::vector<std::string> fsId = getFloatingSpeciesIds();
        size_t ndep = dfsId.size();
        std::vector<double> v(ndep);

        std::vector<double> rate = getRatesOfChange();

        for (int i = 0; i < ndep; ++i) {
            std::vector<std::string>::iterator it = find(fsId.begin(), fsId.end(), dfsId[i]);
            size_t index = distance(fsId.begin(), it);

            v[i] = rate[index];
        }

        return v;
    }

    ls::DoubleMatrix RoadRunner::getDependentRatesOfChangeNamedArray() {
        check_model();

        vector<double> vals = getDependentRatesOfChange();
        int ndep = vals.size();
        ls::DoubleMatrix v(1, ndep);

        for (int i = 0; i < ndep; ++i) {
            v(0, i) = vals[i];
        }

        v.setColNames(getDependentFloatingSpeciesIds());

        return v;
    }

    // A number of MCA functions below combine a matrix fetched from
    // LibStructural (stoichiometry, Nr, the link matrix) with one built
    // directly from roadrunner's own model (typically the elasticity
    // matrix, or roadrunner's own species/reaction index space). This is
    // only safe if both sides agree on species/reaction ordering, and they
    // are not guaranteed to: LibStructural derives its ordering from raw
    // SBML declaration order and has no notion of rate rules at all, while
    // roadrunner's own model (LLVMModelDataSymbols::initFloatingSpecies)
    // orders floating species "independent-first" (species with no
    // rate/assignment rule) and "dependent" ones (species with a rule)
    // last. These two orderings happen to coincide when a model has no
    // rate rules, or when every floating species has one -- which is why
    // this was easy to miss -- but they diverge as soon as a model mixes
    // rule-free and rule-governed floating species, silently misaligning
    // any subsequent matrix multiply or index-based lookup.
    //
    // reorderRows/reorderCols return a COPY of `m` with the requested
    // dimension permuted so its row/col names read exactly as
    // `targetOrder`. They never mutate `m` itself: matrices fetched via
    // e.g. LibStructural::getNrMatrix() are owned by (and cached inside)
    // the LibStructural instance, and must not be modified in place.
    static ls::DoubleMatrix reorderRows(const ls::DoubleMatrix &m, const std::vector<std::string> &targetOrder) {
        const std::vector<std::string> &labels = m.getRowNames();
        if (labels.size() != targetOrder.size()) {
            throw std::runtime_error("reorderRows: matrix has " + std::to_string(labels.size()) +
                                      " rows but target order has " + std::to_string(targetOrder.size()) +
                                      " entries");
        }

        std::unordered_map<std::string, size_t> indexOf;
        indexOf.reserve(labels.size());
        for (size_t i = 0; i < labels.size(); ++i) {
            indexOf[labels[i]] = i;
        }

        ls::DoubleMatrix result(m.numRows(), m.numCols());
        result.setColNames(m.getColNames());
        result.setRowNames(targetOrder);

        for (size_t newRow = 0; newRow < targetOrder.size(); ++newRow) {
            auto it = indexOf.find(targetOrder[newRow]);
            if (it == indexOf.end()) {
                throw std::runtime_error("reorderRows: could not locate '" + targetOrder[newRow] +
                                          "' among matrix row labels");
            }
            size_t oldRow = it->second;
            for (size_t col = 0; col < m.numCols(); ++col) {
                result(newRow, col) = m(oldRow, col);
            }
        }
        return result;
    }

    static ls::DoubleMatrix reorderCols(const ls::DoubleMatrix &m, const std::vector<std::string> &targetOrder) {
        const std::vector<std::string> &labels = m.getColNames();
        if (labels.size() != targetOrder.size()) {
            throw std::runtime_error("reorderCols: matrix has " + std::to_string(labels.size()) +
                                      " cols but target order has " + std::to_string(targetOrder.size()) +
                                      " entries");
        }

        std::unordered_map<std::string, size_t> indexOf;
        indexOf.reserve(labels.size());
        for (size_t i = 0; i < labels.size(); ++i) {
            indexOf[labels[i]] = i;
        }

        ls::DoubleMatrix result(m.numRows(), m.numCols());
        result.setRowNames(m.getRowNames());
        result.setColNames(targetOrder);

        for (size_t newCol = 0; newCol < targetOrder.size(); ++newCol) {
            auto it = indexOf.find(targetOrder[newCol]);
            if (it == indexOf.end()) {
                throw std::runtime_error("reorderCols: could not locate '" + targetOrder[newCol] +
                                          "' among matrix col labels");
            }
            size_t oldCol = it->second;
            for (size_t row = 0; row < m.numRows(); ++row) {
                result(row, newCol) = m(row, oldCol);
            }
        }
        return result;
    }

    // Fetches a matrix from LibStructural, attaches the row/col labels
    // LibStructural reports for it, then sorts according to the requested
    // row/column order.
    static ls::DoubleMatrix importLibStructMatrix(const ls::DoubleMatrix &raw,
                                                   const std::vector<std::string> &rowLabels,
                                                   const std::vector<std::string> &colLabels,
                                                   const std::vector<std::string> &targetRowOrder,
                                                   const std::vector<std::string> &targetColOrder) {
        ls::DoubleMatrix m(raw);
        m.setRowNames(rowLabels);
        m.setColNames(colLabels);
        if (!targetRowOrder.empty()) {
            m = reorderRows(m, targetRowOrder);
        }
        if (!targetColOrder.empty()) {
            m = reorderCols(m, targetColOrder);
        }
        return m;
    }

    // A floating species governed by a rate rule can never be a
    // reactant/product of any reaction, but needs to be present for various
    // MCA analyses.  This function notes those species.
    static std::vector<int> rateRuleSlotForFloatingSpecies(ExecutableModel *model) {
        int numFloating = model->getNumFloatingSpecies();
        std::vector<int> slot(numFloating, -1);

        // getRateRuleSymbols() is allowed to throw NotImplementedException
        // on some ExecutableModel backends (see the same guard around its
        // use in createDefaultTimeCourseSelectionList() above); fall back
        // to "no rate rules found" rather than propagating that failure.
        try {
            std::vector<std::string> rateRuleSymbols = model->getRateRuleSymbols();
            for (size_t k = 0; k < rateRuleSymbols.size(); ++k) {
                int fsIndex = model->getFloatingSpeciesIndex(rateRuleSymbols[k]);
                if (fsIndex >= 0) {
                    slot[fsIndex] = static_cast<int>(k);
                }
            }
        } catch (const NotImplementedException &) {
            rrLog(Logger::LOG_WARNING) << "Querying rate rule symbols not supported with this executable model";
        }
        return slot;
    }

    // True for each floating species (by global index) governed by an
    // assignment rule.
    static std::vector<bool> assignmentRuleFloatingSpeciesMask(ExecutableModel *model) {
        int numFloating = model->getNumFloatingSpecies();
        std::vector<bool> mask(numFloating, false);

        std::list<std::string> assignmentRuleIds;
        model->getAssignmentRuleIds(assignmentRuleIds);
        for (const std::string &id : assignmentRuleIds) {
            int fsIndex = model->getFloatingSpeciesIndex(id);
            if (fsIndex >= 0) {
                mask[fsIndex] = true;
            }
        }
        return mask;
    }

    // Computes the derivative of getRatesOfChange()[rateOfChangeIndex]
    // with respect to each floating species named by global index in
    // `columnIndices`, via a 4th-order central finite-difference stencil.
    // Values are perturbed/measured in concentration units. Restores every 
    // perturbed species' concentration before returning, including if an 
    // exception is thrown partway through.
    static std::vector<double> differentiateRateOfChange(RoadRunner &rr, ExecutableModel *model,
                                                           int rateOfChangeIndex,
                                                           const std::vector<int> &columnIndices,
                                                           double diffStepSize) {
        std::vector<double> row(columnIndices.size(), 0.0);

        for (size_t k = 0; k < columnIndices.size(); ++k) {
            int j = columnIndices[k];
            double originalConc = 0;
            model->getFloatingSpeciesConcentrations(1, &j, &originalConc);

            double hstep = differentiationStepSize(originalConc, diffStepSize);

            try {
                double value = originalConc + hstep;
                model->setFloatingSpeciesConcentrations(1, &j, &value);
                double fi = rr.getRatesOfChange()[rateOfChangeIndex];

                value = originalConc + 2 * hstep;
                model->setFloatingSpeciesConcentrations(1, &j, &value);
                double fi2 = rr.getRatesOfChange()[rateOfChangeIndex];

                value = originalConc - hstep;
                model->setFloatingSpeciesConcentrations(1, &j, &value);
                double fd = rr.getRatesOfChange()[rateOfChangeIndex];

                value = originalConc - 2 * hstep;
                model->setFloatingSpeciesConcentrations(1, &j, &value);
                double fd2 = rr.getRatesOfChange()[rateOfChangeIndex];

                double f1 = fd2 + 8 * fi;
                double f2 = -(8 * fd + fi2);
                row[k] = 1.0 / (12.0 * hstep) * (f1 + f2);
            }
            catch (const std::exception &) {
                model->setFloatingSpeciesConcentrations(1, &j, &originalConc);
                throw;
            }

            model->setFloatingSpeciesConcentrations(1, &j, &originalConc);
        }
        return row;
    }

    // Computes the derivative of getRatesOfChange()[rateOfChangeIndex]
    // with respect to a named parameter (anything RoadRunner can
    // getValue()/setValue() by name -- a global parameter, boundary
    // species, compartment, etc.), via the same 4th-order central
    // finite-difference stencil used above. Used for the rate-rule
    // "pseudo-process" entries of dv/dp in getFrequencyResponse,
    // mirroring what getUnscaledParameterElasticity does for real
    // reactions (whose rate comes from getReactionRates() instead).
    static double differentiateRateOfChangeWrtParameter(RoadRunner &rr, int rateOfChangeIndex,
                                                          const std::string &parameterName, double diffStepSize) {
        double originalValue = rr.getValue(parameterName);

        double hstep = differentiationStepSize(originalValue, diffStepSize);

        double result = 0;
        try {
            rr.setValue(parameterName, originalValue + hstep);
            double fi = rr.getRatesOfChange()[rateOfChangeIndex];

            rr.setValue(parameterName, originalValue + 2 * hstep);
            double fi2 = rr.getRatesOfChange()[rateOfChangeIndex];

            rr.setValue(parameterName, originalValue - hstep);
            double fd = rr.getRatesOfChange()[rateOfChangeIndex];

            rr.setValue(parameterName, originalValue - 2 * hstep);
            double fd2 = rr.getRatesOfChange()[rateOfChangeIndex];

            double f1 = fd2 + 8 * fi;
            double f2 = -(8 * fd + fi2);
            result = 1.0 / (12.0 * hstep) * (f1 + f2);
        }
        catch (const std::exception &) {
            rr.setValue(parameterName, originalValue);
            throw;
        }

        rr.setValue(parameterName, originalValue);
        return result;
    }

    // ------------------------------------------------------------------
    // "Extended process" helpers.
    //
    // A rate rule contributes exactly the same kind of information to a
    // model as a reaction does: a rate expression, plus (trivially, for
    // the one species it governs) a stoichiometric coefficient of 1. The
    // functions below treat each rate-rule-governed floating species as
    // its own virtual "reaction" -- a pseudo-process, id'd
    // "<speciesId>_rate_rule" -- appended alongside the model's real
    // reactions, rather than excluded from the matrices reactions
    // normally populate. 
    // ------------------------------------------------------------------

    // Ordered (ascending, global floating-species-index) list of floating
    // species governed by a rate rule.
    static std::vector<int> rateRuleSpeciesIndicesInOrder(const std::vector<int> &rateRuleSlot) {
        std::vector<int> indices;
        for (size_t i = 0; i < rateRuleSlot.size(); ++i) {
            if (rateRuleSlot[i] >= 0) {
                indices.push_back((int) i);
            }
        }
        return indices;
    }

    // getReactionIds() followed by one "<speciesId>_rate_rule" pseudo-id
    // per rate-rule floating species, in rateRuleSpeciesIndicesInOrder().
    static std::vector<std::string> extendedProcessIds(RoadRunner &rr, ExecutableModel *model,
                                                        const std::vector<int> &rateRuleSlot) {
        std::vector<std::string> ids = rr.getReactionIds();
        for (int idx : rateRuleSpeciesIndicesInOrder(rateRuleSlot)) {
            ids.push_back(model->getFloatingSpeciesId(idx) + "_rate_rule");
        }
        return ids;
    }

    // Current "rate" of each entry in the extended process list: the
    // reaction rate for a real reaction, or the rate rule's own current
    // value (read out of the packed vector RoadRunner::getRatesOfChange()
    // returns) for a pseudo-process.
    static std::vector<double> extendedProcessRates(RoadRunner &rr, ExecutableModel *model,
                                                     const std::vector<int> &rateRuleSlot) {
        int nReactions = model->getNumReactions();
        std::vector<int> rrIndices = rateRuleSpeciesIndicesInOrder(rateRuleSlot);

        std::vector<double> rates(nReactions + rrIndices.size(), 0.0);
        if (nReactions > 0) {
            model->getReactionRates(nReactions, 0, &rates[0]);
        }
        if (!rrIndices.empty()) {
            std::vector<double> stateRates = rr.getRatesOfChange();
            for (size_t k = 0; k < rrIndices.size(); ++k) {
                rates[nReactions + k] = stateRates[rateRuleSlot[rrIndices[k]]];
            }
        }
        return rates;
    }

    // Extends a full (non-reduced) stoichiometry matrix with one
    // pseudo-column per rate-rule-governed floating species: a unit
    // vector (1 at that species' own row, 0 elsewhere), representing the
    // rate rule's entire contribution going directly into that species'
    // own d/dt. Every floating species already has a row in the full
    // (unreduced) stoichiometry matrix, so unlike Nr below, only new
    // columns are needed here.
    static ls::DoubleMatrix extendStoichiometryForRateRuleSpecies(const ls::DoubleMatrix &rsm,
                                                                   const std::vector<std::string> &floatingSpeciesIds,
                                                                   const std::vector<int> &rateRuleSlot) {
        std::vector<int> rrIndices = rateRuleSpeciesIndicesInOrder(rateRuleSlot);
        if (rrIndices.empty()) {
            return rsm;
        }

        int oldRows = rsm.numRows();
        int oldCols = rsm.numCols();

        ls::DoubleMatrix result(oldRows, oldCols + (int) rrIndices.size());
        for (int i = 0; i < oldRows; ++i) {
            for (int j = 0; j < oldCols; ++j) {
                result(i, j) = rsm(i, j);
            }
        }

        const std::vector<std::string> &rowNames = rsm.getRowNames();
        std::vector<std::string> newColNames = rsm.getColNames();
        for (size_t k = 0; k < rrIndices.size(); ++k) {
            const std::string &speciesId = floatingSpeciesIds[rrIndices[k]];
            newColNames.push_back(speciesId + "_rate_rule");

            auto it = std::find(rowNames.begin(), rowNames.end(), speciesId);
            if (it == rowNames.end()) {
                throw std::runtime_error("extendStoichiometryForRateRuleSpecies: species '" + speciesId +
                                          "' not found among stoichiometry matrix rows");
            }
            size_t rowIdx = std::distance(rowNames.begin(), it);
            result((int) rowIdx, oldCols + (int) k) = 1.0;
        }

        result.setRowNames(rowNames);
        result.setColNames(newColNames);
        return result;
    }

    // Extends Nr (rows: LibStructural's chosen independent species, cols:
    // reactions) and L (rows: all floating species, cols: same
    // independent set as Nr's rows) so each rate-rule floating species
    // gets its own row in Nr and column in L, related by a unit
    // ("virtual reaction") coefficient -- exactly mirroring
    // extendStoichiometryForRateRuleSpecies above, but Nr also needs a new
    // *row* per species (unlike the full stoichiometry matrix, Nr doesn't
    // already have one: LibStructural has no notion of rate rules, so it
    // sees a rate-rule species' all-zero row as a trivial standalone
    // conservation law and folds the species out of its independent set
    // entirely). Mutates both matrices in place.
    static void extendNrAndLinkForRateRuleSpecies(ls::DoubleMatrix &Nr, ls::DoubleMatrix &LinkMatrix,
                                                   const std::vector<std::string> &floatingSpeciesIds,
                                                   const std::vector<int> &rateRuleSlot) {
        std::vector<int> rrIndices = rateRuleSpeciesIndicesInOrder(rateRuleSlot);
        if (rrIndices.empty()) {
            return;
        }
        int nExtra = (int) rrIndices.size();

        // --- Nr: add nExtra rows and nExtra columns ---
        int oldNrRows = Nr.numRows();
        int oldNrCols = Nr.numCols();

        ls::DoubleMatrix NrExt(oldNrRows + nExtra, oldNrCols + nExtra);
        for (int i = 0; i < oldNrRows; ++i) {
            for (int j = 0; j < oldNrCols; ++j) {
                NrExt(i, j) = Nr(i, j);
            }
        }
        std::vector<std::string> newNrRowNames = Nr.getRowNames();
        std::vector<std::string> newNrColNames = Nr.getColNames();
        for (int k = 0; k < nExtra; ++k) {
            std::string label = floatingSpeciesIds[rrIndices[k]] + "_rate_rule";
            newNrRowNames.push_back(label);
            newNrColNames.push_back(label);
            NrExt(oldNrRows + k, oldNrCols + k) = 1.0;
        }
        NrExt.setRowNames(newNrRowNames);
        NrExt.setColNames(newNrColNames);
        Nr = NrExt;

        // --- LinkMatrix: add nExtra columns (rows already cover every
        // floating species) ---
        std::vector<std::string> linkRowNames = LinkMatrix.getRowNames();
        int oldLinkRows = LinkMatrix.numRows();
        int oldLinkCols = LinkMatrix.numCols();

        ls::DoubleMatrix LinkExt(oldLinkRows, oldLinkCols + nExtra);
        for (int i = 0; i < oldLinkRows; ++i) {
            for (int j = 0; j < oldLinkCols; ++j) {
                LinkExt(i, j) = LinkMatrix(i, j);
            }
        }
        std::vector<std::string> newLinkColNames = LinkMatrix.getColNames();
        for (int k = 0; k < nExtra; ++k) {
            const std::string &speciesId = floatingSpeciesIds[rrIndices[k]];
            newLinkColNames.push_back(speciesId + "_rate_rule");

            auto it = std::find(linkRowNames.begin(), linkRowNames.end(), speciesId);
            if (it == linkRowNames.end()) {
                throw std::runtime_error("extendNrAndLinkForRateRuleSpecies: species '" + speciesId +
                                          "' not found among link matrix rows");
            }
            size_t rowIdx = std::distance(linkRowNames.begin(), it);
            LinkExt((int) rowIdx, oldLinkCols + k) = 1.0;
        }
        LinkExt.setRowNames(linkRowNames);
        LinkExt.setColNames(newLinkColNames);
        LinkMatrix = LinkExt;
    }

    ls::DoubleMatrix RoadRunner::getFullJacobian() {
        check_model();

        get_self();
        ConfigValueGuard restoreJacobianMode(Config::ROADRUNNER_JACOBIAN_MODE);
        Config::setValue(Config::ROADRUNNER_JACOBIAN_MODE, Config::ROADRUNNER_JACOBIAN_MODE_CONCENTRATIONS); 

        if (self.model->getNumReactions() == 0 && self.model->getNumRateRules() > 0) {
            if (self.model->getNumFloatingSpecies() < self.model->getNumRateRules()) {
                std::stringstream errSS;
                errSS << "cannot compute full Jacobian because there are fewer floating species (" <<
                      self.model->getNumFloatingSpecies() << ")" << " than rate rules ("
                      << self.model->getNumRateRules() << ").";
                errSS << " You may need to declare one or more of your variables as a species. See " <<
                      "https://tellurium.readthedocs.io/en/latest/antimony.html#rate-rules if you are using Antimony.";
                throw std::out_of_range(errSS.str());
            }
            int n = self.model->getNumRateRules();
            ls::DoubleMatrix jac(n, n);

            std::vector<int> columnIndices(n);
            for (int c = 0; c < n; ++c) {
                columnIndices[c] = c;
            }

            for (int i = 0; i < n; i++) {
              // Uses differentiateRateOfChange because you can't have rate
              // rules for floating species and also have conserved moieties.
              std::vector<double> row = differentiateRateOfChange(
                        *this, self.model.get(), i, columnIndices, self.roadRunnerOptions.diffStepSize);

                int compIndex = self.model->getCompartmentIndexForFloatingSpecies(i);
                double compVol = this->getCompartmentByIndex(compIndex);
                if (compVol == 0) { compVol = 1; }

                for (int j = 0; j < n; j++) {
                    jac(i, j) = row[j] / compVol;
                }
            }

            // get the row/column ids, independent floating species
            std::list<std::string> list;
            self.model->getIds(SelectionRecord::FLOATING_AMOUNT, list);
            std::vector<std::string> ids(list.begin(), list.end());
            assert(ids.size() == jac.RSize() &&
                   ids.size() == jac.CSize() && "independent species ids length != RSize && CSize");
            jac.setColNames(ids);
            jac.setRowNames(ids);

            return jac;
        } else {
            // There might be no model.
            int nr = self.model->getNumReactions();
            if (nr == 0) {
                ls::DoubleMatrix jac(self.model->getNumRateRules(), self.model->getNumRateRules());
                return jac;
            }
      
            // rows: reactions (getReactionIds() order), cols: floating
            // species (getFloatingSpeciesIds() order) -- roadrunner's own
            // ordering.
            ls::DoubleMatrix uelast = getUnscaledElasticityMatrix();

            // ptr to libstruct owned obj.
            ls::DoubleMatrix *rsm;
            LibStructural *ls = getLibStruct();
            std::vector<std::string> rsmRowLabels, rsmColLabels;
            if (self.loadOpt.getConservedMoietyConversion()) {
                rsm = ls->getReorderedStoichiometryMatrix();
                ls->getReorderedStoichiometryMatrixLabels(rsmRowLabels, rsmColLabels);
            } else {
                rsm = ls->getStoichiometryMatrix();
                ls->getStoichiometryMatrixLabels(rsmRowLabels, rsmColLabels);
            }

            // This is the full (unreduced) stoichiometry matrix, so every
            // floating species has a row -- even one with an all-zero
            // stoichiometric coupling, e.g. a species that's only ever
            // referenced as a rate-law modifier or governed by a rate rule.
            ls::DoubleMatrix rsmOrdered = importLibStructMatrix(*rsm, rsmRowLabels, rsmColLabels,
                                                                 getFloatingSpeciesIds(), getReactionIds());

            // A rate-rule species' row will never have a non-zero value for
            // a normal reaction.  We add a pseudo-reaction for the rate
            // rule itself, where the value is one.
            std::vector<int> rateRuleSlot = rateRuleSlotForFloatingSpecies(self.model.get());
            ls::DoubleMatrix rsmExtended = extendStoichiometryForRateRuleSpecies(
                    rsmOrdered, getFloatingSpeciesIds(), rateRuleSlot);

            ls::DoubleMatrix jac = ls::mult(rsmExtended, uelast);

            // Now divide value in each row by comp vol of floating species.
            int jacCols = jac.CSize();
            //std::cout << "In new code......" << std::endl;
            assert(self.model->getNumFloatingSpecies() >= jac.RSize() && "Number of floating species less than jac.RSize()");
            for (int i= 0; i < jac.RSize(); i++) {
                if (i < self.model->getNumFloatingSpecies()) {
                    int compIndex = self.model->getCompartmentIndexForFloatingSpecies(i);
                    double compVol = this->getCompartmentByIndex(compIndex);
                    if (compVol == 0) { compVol = 1; }
                    for (int j = 0; j < jac.CSize(); j++) {
                        double origVal = jac[i][j];
                        jac[i][j] = origVal / compVol;
                    }
                }

            }
            // get the row/column ids, independent floating species
            std::list<std::string> list;
            self.model->getIds(SelectionRecord::FLOATING_AMOUNT, list);
            std::vector<std::string> ids(list.begin(), list.end());
            assert(ids.size() == jac.RSize() &&
                   ids.size() == jac.CSize() && "independent species ids length != RSize && CSize");
            jac.setColNames(ids);
            jac.setRowNames(ids);

            return jac;
        }
    }

    ls::DoubleMatrix RoadRunner::getReducedJacobian(double h) {
        get_self();

        check_model();

        if (h <= 0) {
            h = self.roadRunnerOptions.jacobianStepSize;
        }

        ConfigValueGuard restoreJacobianMode(Config::ROADRUNNER_JACOBIAN_MODE);

        // For our purposes here, we want all independent floating species
        // plus all floating species that have rate rules.
        int nIndSpecies = self.model->getNumIndFloatingSpecies();
        int numFloating = self.model->getNumFloatingSpecies();
        int numRateRules = self.model->getNumRateRules();

        std::vector<int> rateRuleSlot = rateRuleSlotForFloatingSpecies(self.model.get());

        std::vector<int> includedIndices;
        for (int i = 0; i < numFloating; ++i) {
            if (i < nIndSpecies || rateRuleSlot[i] >= 0) {
                includedIndices.push_back(i);
            }
        }
        int n = (int) includedIndices.size();

        // result matrix
        ls::DoubleMatrix jac(n, n);

        std::vector<std::string> ids;
        ids.reserve(n);
        for (int idx : includedIndices) {
            ids.push_back(self.model->getFloatingSpeciesId(idx));
        }
        jac.setColNames(ids);
        jac.setRowNames(ids);

        // function pointers to the model get values and set values based on
        // if we are doing amounts or concentrations.
        typedef int (ExecutableModel::*GetValueFuncPtr)(size_t len, int const *indx,
                                                        double *values);
        typedef int (ExecutableModel::*SetValueFuncPtr)(size_t len, int const *indx,
                                                        double const *values);

        GetValueFuncPtr getValuePtr = 0;
        SetValueFuncPtr setValuePtr = 0;

        Config::setValue(Config::ROADRUNNER_JACOBIAN_MODE, Config::ROADRUNNER_JACOBIAN_MODE_CONCENTRATIONS);

        if (Config::getValue(Config::ROADRUNNER_JACOBIAN_MODE).getAs<std::int32_t>()
            == Config::ROADRUNNER_JACOBIAN_MODE_AMOUNTS) {
            rrLog(Logger::LOG_DEBUG) << "getReducedJacobian in AMOUNT mode";
            getValuePtr = &ExecutableModel::getFloatingSpeciesAmounts;
            setValuePtr = &ExecutableModel::setFloatingSpeciesAmounts;
        } else {
            rrLog(Logger::LOG_DEBUG) << "getReducedJacobian in CONCENTRATION mode";
            getValuePtr = &ExecutableModel::getFloatingSpeciesConcentrations;
            setValuePtr = &ExecutableModel::setFloatingSpeciesConcentrations;
        }

        for (int ci = 0; ci < n; ++ci) {
            int i = includedIndices[ci];
            double savedVal = 0;
            double y = 0;

            // current value of species i
            (self.model.get()->*getValuePtr)(1, &i, &savedVal);

            // get the entire (packed) rate of change vector with
            // species i being value(i) + h;
            y = savedVal + h;
            (self.model.get()->*setValuePtr)(1, &i, &y);
            std::vector<double> dy0 = getRatesOfChange();

            // get the entire (packed) rate of change vector with
            // species i being value(i) - h;
            y = savedVal - h;
            (self.model.get()->*setValuePtr)(1, &i, &y);
            std::vector<double> dy1 = getRatesOfChange();

            // restore original value
            (self.model.get()->*setValuePtr)(1, &i, &savedVal);

            // matrix is row-major, so have to copy by elements
            for (int ri = 0; ri < n; ++ri) {
                int j = includedIndices[ri];
                // Map floating species j to its slot in the packed rate
                // vector: rate-rule species read from the rate-rule
                // section, rule-free species from the independent-species
                // section that follows it (whose slot is exactly its own
                // global floating-species index, since indFltSpecies
                // occupy indices [0, nIndSpecies) in that same order --
                // see LLVMModelDataSymbols::initFloatingSpecies).
                int stateIndex = (rateRuleSlot[j] >= 0) ? rateRuleSlot[j] : (numRateRules + j);

                jac(ri, ci) = (dy0[stateIndex] - dy1[stateIndex]) / (2.0 * h);
                int compIndex = self.model->getCompartmentIndexForFloatingSpecies(j);
                double compVol = this->getCompartmentByIndex(compIndex);
                if (compVol == 0) { compVol = 1; }
                double origVal = jac(ri, ci);
                jac(ri, ci) = origVal / compVol;
            }

        }
        return jac;
    }

    ls::DoubleMatrix RoadRunner::getLinkMatrix() {
        check_model();

        ls::LibStructural *ls = getLibStruct();

        // pointer to owned matrix
        ls::DoubleMatrix res = *ls->getLinkMatrix();

        ls->getLinkMatrixLabels(res.getRowNames(), res.getColNames());

        return res;
    }

    ls::DoubleMatrix RoadRunner::getReducedStoichiometryMatrix() {
        return getNrMatrix();
    }

    ls::DoubleMatrix RoadRunner::getNrMatrix() {
        check_model();

        ls::LibStructural *ls = getLibStruct();

        // pointer to owned matrix
        ls::DoubleMatrix res = *ls->getNrMatrix();

        ls->getNrMatrixLabels(res.getRowNames(), res.getColNames());

        return res;
    }

    ls::DoubleMatrix RoadRunner::getKMatrix() {
        check_model();

        ls::LibStructural *ls = getLibStruct();

        // pointer to owned matrix
        ls::DoubleMatrix res = *ls->getKMatrix();

        ls->getKMatrixLabels(res.getRowNames(), res.getColNames());

        return res;
    }


    ls::DoubleMatrix RoadRunner::getFullStoichiometryMatrix() {
        check_model();
        get_self();
        ls::LibStructural *ls = getLibStruct();

        if (self.loadOpt.getConservedMoietyConversion()) {
            // pointer to mat owned by ls
            ls::DoubleMatrix m = *ls->getReorderedStoichiometryMatrix();
            ls->getReorderedStoichiometryMatrixLabels(
                    m.getRowNames(), m.getColNames());
            return m;
        }

        // pointer to owned matrix
        ls::DoubleMatrix *mptr = ls->getStoichiometryMatrix();
        if (!mptr) {
            throw CoreException("Error: Stoichiometry matrix does not exist for this model");
        }
        ls::DoubleMatrix m = *mptr;
        ls->getStoichiometryMatrixLabels(m.getRowNames(), m.getColNames());
        return m;
    }


    ls::DoubleMatrix RoadRunner::getExtendedStoichiometryMatrix() {
        return getSubStoichiometryMatrix(true, true, true);
    }

    ls::DoubleMatrix RoadRunner::getReactantsStoichiometryMatrix(bool boundary)
    {
        return getSubStoichiometryMatrix(true, false, boundary);
    }

    ls::DoubleMatrix RoadRunner::getProductsStoichiometryMatrix(bool boundary)
    {
        return getSubStoichiometryMatrix(false, true, boundary);
    }


    ls::DoubleMatrix RoadRunner::getL0Matrix() {
        check_model();
        ls::LibStructural *ls = getLibStruct();

        // the libstruct getL0Matrix returns a NEW matrix,
        // nice consistent wrappers yes?!?!?
        ls::DoubleMatrix *tmp = ls->getL0Matrix();
        ls::DoubleMatrix m = *tmp;
        delete tmp;

        ls->getL0MatrixLabels(m.getRowNames(), m.getColNames());
        return m;
    }


    ls::DoubleMatrix RoadRunner::getConservationMatrix() {
        if (!getConservedMoietyAnalysis())
            throw CoreException("Cannot compute conservation matrix because conserved moieties are not enabled");

        ls::DoubleMatrix mat;

        try {
            if (impl->model) {
                ls::DoubleMatrix *aMat = getLibStruct()->getGammaMatrix();
                if (aMat) {
                    mat.resize(aMat->numRows(), aMat->numCols());
                    for (int row = 0; row < mat.RSize(); row++) {
                        for (int col = 0; col < mat.CSize(); col++) {
                            mat(row, col) = (*aMat)(row, col);
                        }
                    }

                    // Note that LibStruct::getGammaMatrixLabels() is not used because it merely populates
                    // the rows with indices, whereas we want the Moiety IDs
                    mat.setRowNames(getConservedMoietyIds());
                    mat.setColNames(getLibStruct()->getReorderedSpecies());
                }
                return mat;

            }
            throw CoreException(gEmptyModelMessage);
        }
        catch (const Exception &e) {
            throw CoreException("Unexpected error from getConservationMatrix(): ", e.Message());
        }
    }

// Help("Returns the number of dependent species in the model")
    int RoadRunner::getNumberOfDependentSpecies() {
        try {
            if (impl->model) {
                //return mStructAnalysis.GetInstance()->getNumDepSpecies();
                return getLibStruct()->getNumDepSpecies();
            }

            throw CoreException(gEmptyModelMessage);
        }

        catch (Exception &e) {
            throw CoreException("Unexpected error from getNumberOfDependentSpecies(): ", e.Message());
        }
    }

// Help("Returns the number of independent species in the model")
    int RoadRunner::getNumberOfIndependentSpecies() {
        try {
            if (impl->model) {
                return getLibStruct()->getNumIndSpecies();
            }
            //return StructAnalysis.getNumIndSpecies();
            throw CoreException(gEmptyModelMessage);
        }
        catch (Exception &e) {
            throw CoreException("Unexpected error from getNumberOfIndependentSpecies(): ", e.Message());
        }
    }

    double RoadRunner::getVariableValue(const VariableType variableType,
                                        const int variableIndex) {
        switch (variableType) {
            case vtFlux: {
                double result = 0;
                impl->model->getReactionRates(1, &variableIndex, &result);
                return result;
            }
                break;

            case vtSpecies: {
                double result = 0;
                impl->model->getFloatingSpeciesConcentrations(1, &variableIndex, &result);
                return result;
            }
                break;

            default:
                throw CoreException("Unrecognised variable in getVariableValue");
                break;
        }
        return 0;
    }

    size_t RoadRunner::createDefaultSteadyStateSelectionList() {
        impl->mSteadyStateSelection.clear();
        // default should be independent floating species only ...
        std::vector<std::string> floatingSpecies = getFloatingSpeciesIds();
        size_t numFloatingSpecies = floatingSpecies.size();
        //int numIndSpecies = getNumberOfIndependentSpecies();
        //impl->mSteadyStateSelection.resize(numIndSpecies);
        impl->mSteadyStateSelection.resize(numFloatingSpecies);
        //for (int i = 0; i < numIndSpecies; i++)
        for (int i = 0; i < numFloatingSpecies; i++) {
            SelectionRecord aRec;
            aRec.selectionType = SelectionRecord::FLOATING_CONCENTRATION;
            aRec.p1 = floatingSpecies[i];
            aRec.index = i;
            impl->mSteadyStateSelection[i] = aRec;
        }
        return impl->mSteadyStateSelection.size();
    }

    std::vector<SelectionRecord> &RoadRunner::getSteadyStateSelections() {
        return impl->mSteadyStateSelection;
    }

    std::vector<double> RoadRunner::getSteadyStateValues() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }
        if ((impl->loadOpt.loadFlags & LoadSBMLOptions::NO_DEFAULT_STEADY_STATE_SELECTIONS) == 0) {
            createDefaultSteadyStateSelectionList();
        }

        steadyState();

        const SelectedRates *rates = evaluateSelectedRates(impl->mSteadyStateSelection);
        std::vector<double> result; //= new double[oSelection.Length];
        for (int i = 0; i < impl->mSteadyStateSelection.size(); i++) {
            result.push_back(getValue(impl->mSteadyStateSelection[i], rates));
        }
        return result;
    }

    std::vector<std::string> RoadRunner::getSteadyStateSelectionStrings() const {
        std::vector<std::string> r;

        for (int i = 0; i < impl->mSteadyStateSelection.size(); i++) {
            r.push_back(impl->mSteadyStateSelection[i].to_string());
        }

        return r;
    }

    ls::DoubleMatrix RoadRunner::getSteadyStateValuesNamedArray() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }
        if ((impl->loadOpt.loadFlags & LoadSBMLOptions::NO_DEFAULT_STEADY_STATE_SELECTIONS) == 0) {
            createDefaultSteadyStateSelectionList();
        }

        steadyState();

        const SelectedRates *rates = evaluateSelectedRates(impl->mSteadyStateSelection);
        ls::DoubleMatrix v(1, static_cast<unsigned int>(impl->mSteadyStateSelection.size()));
        for (int i = 0; i < impl->mSteadyStateSelection.size(); i++) {
            v(0, i) = getValue(impl->mSteadyStateSelection[i], rates);
        }

        v.setColNames(getSteadyStateSelectionStrings());

        return v;
    }

    std::string RoadRunner::getModelName() {
        if (impl->document && impl->document->isSetModel()) {
            libsbml::Model *model = impl->document->getModel();
            if (model->isSetName()) {
                return model->getName();
            }
        }
        if (impl->model) {
            return impl->model->getModelName();
        }
        return "";
    }

    void RoadRunner::setModelName(const string &name) {
        if (impl->document && impl->document->isSetModel()) {
            impl->document->getModel()->setName(name);
        }
    }

    std::string RoadRunner::getModelId() {
        if (impl->document && impl->document->isSetModel()) {
            libsbml::Model *model = impl->document->getModel();
            if (model->isSetId()) {
                return model->getId();
            }
        }
        return "";
    }

    void RoadRunner::setModelId(const string &id) {
        if (impl->document && impl->document->isSetModel()) {
            impl->document->getModel()->setId(id);
        }
    }

    /**
    * find an symbol id in the model and set its value.
    */
    static void setSBMLValue(libsbml::Model *model, const std::string &id, double value, bool isConcentration = false) {
        if (model == NULL) {
            throw Exception("You need to load the model first");
        }

        libsbml::Species *oSpecies = model->getSpecies(id);
        if (oSpecies != NULL) {
            if (isConcentration) {
                oSpecies->unsetInitialAmount();
                oSpecies->setInitialConcentration(value);
            }
            else {
                oSpecies->unsetInitialConcentration();
                oSpecies->setInitialAmount(value);
            }
            return;
        }

        if (isConcentration) {
            throw std::invalid_argument(
                "Unable to set initial value: no species with ID " + id + " exists in the model");
        }

        libsbml::Compartment *oCompartment = model->getCompartment(id);
        if (oCompartment != NULL) {
            oCompartment->setVolume(value);
            return;
        }

        libsbml::Parameter* param = model->getParameter(id);
        if (param != NULL) {
            param->setValue(value);
            return;
        }

        //If it's something else, it could be a stoichiometry:
        // Don't call getElementBySId first; it's expensive, and very unlikely to not be a parameter, species, or compartment.
        libsbml::SBase* element = model->getElementBySId(id);
        if (element == NULL) {
            throw std::invalid_argument(
                "Unable to set initial value: no element with ID " + id + " exists in the model");
        }
        int type = element->getTypeCode();
        if (type == libsbml::SBML_SPECIES_REFERENCE) {
            libsbml::SpeciesReference* sr = static_cast<libsbml::SpeciesReference*>(element);
            sr->setStoichiometry(value);
            return;
        }

        string package = element->getPackageName();
        throw std::invalid_argument(
                "Cannot set the initial value of '" + id + "':  cannot set the value of elements of type " + string(libsbml::SBMLTypeCode_toString(type, package.c_str())) + ".");

    }


    static void setSpeciesAmount(libsbml::Model *model, const std::string &id, double value) {
        if (model == NULL) {
            throw Exception("You need to load the model first");
        }

        libsbml::Species *oSpecies = model->getSpecies(id);
        if (oSpecies == NULL) {
            throw Exception("No such species found in model.");
        }
        if (oSpecies->isSetInitialConcentration()) {
            oSpecies->unsetInitialConcentration();
        }
        oSpecies->setInitialAmount(value);
        return;
    }


// Help("Get the number of reactions")
    int RoadRunner::getNumberOfReactions() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }
        return impl->model->getNumReactions();
    }

// Help("Returns the rate of a reaction by its index")
    double RoadRunner::getReactionRate(const int &index) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if ((index >= 0) && (index < impl->model->getNumReactions())) {
            double result = 0;
            impl->model->getReactionRates(1, &index, &result);
            return result;
        } else {
            throw CoreException(format("Index in getReactionRate out of range: [{0}]", index));
        }
    }


    double RoadRunner::getRateOfChange(const int &index) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if ((index >= 0) && (index < impl->model->getNumFloatingSpecies())) {
            double value = 0;
            impl->model->getFloatingSpeciesAmountRates(1, &index, &value);
            return value;
        }

        throw CoreException(format("Index in getRateOfChange out of range: [{0}]", index));
    }


// Help("Get the number of compartments")
    int RoadRunner::getNumberOfCompartments() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }
        return impl->model->getNumCompartments();
    }


    void RoadRunner::setCompartmentByIndex(const int &index, const double &value) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if ((index >= 0) && (index < impl->model->getNumCompartments())) {
            impl->model->setCompartmentVolumes(1, &index, &value);
        } else {
            throw CoreException(format("Index in getCompartmentByIndex out of range: [{0}]", index));
        }
    }

    double RoadRunner::getCompartmentByIndex(const int &index) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if ((index >= 0) && (index < impl->model->getNumCompartments())) {
            double result = 0;
            impl->model->getCompartmentVolumes(1, &index, &result);
            return result;
        }

        throw CoreException(format("Index in getCompartmentByIndex out of range: [{0}]", index));
    }

    int RoadRunner::getNumberOfBoundarySpecies() {
        if (!impl->model) {
            throw Exception(gEmptyModelMessage);
        }
        return impl->model->getNumBoundarySpecies();
    }

// Help("Sets the value of a boundary species by its index")
    void RoadRunner::setBoundarySpeciesByIndex(const int &index, const double &value) {
        if (!impl->model) {
            throw Exception(gEmptyModelMessage);
        }

        if ((index >= 0) && (index < impl->model->getNumBoundarySpecies())) {
            impl->model->setBoundarySpeciesConcentrations(1, &index, &value);
        } else {
            throw Exception(format("Index in getBoundarySpeciesByIndex out of range: [{0}]", index));
        }
    }

// Help("Returns the value of a boundary species by its index")
    double RoadRunner::getBoundarySpeciesByIndex(const int &index) {
        if (!impl->model) {
            throw Exception(gEmptyModelMessage);
        }
        if ((index >= 0) && (index < impl->model->getNumBoundarySpecies())) {
            double result = 0;
            impl->model->getBoundarySpeciesConcentrations(1, &index, &result);
            return result;
        }
        throw Exception(format("Index in getBoundarySpeciesByIndex out of range: [{0}]", index));
    }


    ls::DoubleMatrix RoadRunner::getBoundarySpeciesConcentrationsNamedArray() {
        check_model();

        int l = impl->model->getNumBoundarySpecies();

        double *vals = new double[l];
        impl->model->getBoundarySpeciesConcentrations(l, NULL, vals);

        LibStructural *ls = getLibStruct();
        ls::DoubleMatrix v(1, l);

        for (int i = 0; i < l; ++i)
            v(0, i) = vals[i];

        delete[] vals;

        v.setColNames(getBoundarySpeciesIds());

        return v;
    }


    ls::DoubleMatrix RoadRunner::getBoundarySpeciesAmountsNamedArray() {
        check_model();

        int l = impl->model->getNumBoundarySpecies();

        double *vals = new double[l];
        impl->model->getBoundarySpeciesAmounts(l, NULL, vals);

        LibStructural *ls = getLibStruct();
        ls::DoubleMatrix v(1, l);

        for (int i = 0; i < l; ++i)
            v(0, i) = vals[i];

        delete[] vals;

        v.setColNames(getBoundarySpeciesIds());

        return v;
    }


// Help("Get the number of floating species")
    int RoadRunner::getNumberOfFloatingSpecies() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }
        return impl->model->getNumFloatingSpecies();
    }


// Help("Sets the value of a floating species by its index")
    void RoadRunner::setFloatingSpeciesInitialConcentrationByIndex(const int &index, const double &value) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if ((index >= 0) && (index < impl->model->getNumFloatingSpecies())) {
            impl->model->setFloatingSpeciesInitConcentrations(1, &index, &value);
            reset();
        } else {
            throw CoreException(
                    format("Index in setFloatingSpeciesInitialConcentrationByIndex out of range: [{0}]", index));
        }
    }

// Help("Sets the value of a floating species by its index")
    void RoadRunner::setFloatingSpeciesByIndex(int index, double value) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if ((index >= 0) && (index < impl->model->getNumFloatingSpecies())) {
            impl->model->setFloatingSpeciesConcentrations(1, &index,
                                                          &value); // This updates the amount std::vector aswell
        } else {
            throw CoreException(format("Index in setFloatingSpeciesByIndex out of range: [{0}]", index));
        }
    }

// Help("Returns the value of a floating species by its index")
    double RoadRunner::getFloatingSpeciesByIndex(const int index) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if ((index >= 0) && (index < impl->model->getNumFloatingSpecies())) {
            double result = 0;
            impl->model->getFloatingSpeciesConcentrations(1, &index, &result);
            return result;
        }
        throw CoreException(format("Index in getFloatingSpeciesByIndex out of range: [{0}]", index));
    }

// Help("Returns an array of floating species concentrations")
    std::vector<double> RoadRunner::getFloatingSpeciesConcentrationsV() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }


        std::vector<double> result(impl->model->getNumFloatingSpecies(), 0);
        if (result.size()) {
            impl->model->getFloatingSpeciesConcentrations(result.size(), 0, &result[0]);
        }
        return result;
    }

// Help("Returns an array of floating species amounts")
    std::vector<double> RoadRunner::getFloatingSpeciesAmountsV() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }


        std::vector<double> result(impl->model->getNumFloatingSpecies(), 0);
        if (result.size()) {
            impl->model->getFloatingSpeciesAmounts(result.size(), 0, &result[0]);
        }
        return result;
    }

// Help("returns an array of floating species initial conditions")
    std::vector<double> RoadRunner::getFloatingSpeciesInitialConcentrations() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }
        std::vector<double> initYs(impl->model->getNumFloatingSpecies());
        if (initYs.size()) {
            impl->model->getFloatingSpeciesInitConcentrations(initYs.size(), 0, &initYs[0]);
        }
        return initYs;
    }

// Help("Sets the initial conditions for all floating species in the model")
    void RoadRunner::setFloatingSpeciesInitialConcentrations(const std::vector<double> &values) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if (values.size()) {
            impl->model->setFloatingSpeciesConcentrations(values.size(), 0, &values[0]);
            impl->model->setFloatingSpeciesInitConcentrations(values.size(), 0, &values[0]);
        }
        reset();
    }

// Help("Set the concentrations for all floating species in the model")
    void RoadRunner::setFloatingSpeciesConcentrations(const std::vector<double>& values) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if (values.size()) {
            impl->model->setFloatingSpeciesConcentrations(values.size(), 0, &values[0]);
        }
    }

    std::vector<double> RoadRunner::getBoundarySpeciesConcentrationsV() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }


        std::vector<double> result(impl->model->getNumBoundarySpecies(), 0);
        if (result.size()) {
            impl->model->getBoundarySpeciesConcentrations(result.size(), 0, &result[0]);
        }
        return result;
    }

    std::vector<double> RoadRunner::getBoundarySpeciesAmountsV() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }


        std::vector<double> result(impl->model->getNumBoundarySpecies(), 0);
        if (result.size()) {
            impl->model->getBoundarySpeciesAmounts(result.size(), 0, &result[0]);
        }
        return result;
    }


// Help("Set the concentrations for all boundary species in the model")
    void RoadRunner::setBoundarySpeciesConcentrations(const std::vector<double>& values) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if (values.size()) {
            impl->model->setBoundarySpeciesConcentrations(values.size(), 0, &values[0]);
        }
    }


// Help("Set the amounts for all boundary species in the model")
    void RoadRunner::setBoundarySpeciesAmounts(const std::vector<double>& values) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if (values.size()) {
            impl->model->setBoundarySpeciesAmounts(values.size(), 0, &values[0]);
        }
    }


// Help("Get the number of global parameters")
    size_t RoadRunner::getNumberOfGlobalParameters() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }
        return getGlobalParameterIds().size();
    }

    void RoadRunner::setGlobalParameterByIndex(const int index, const double value) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        impl->model->setGlobalParameterValues(1, &index, &value);
    }

    void RoadRunner::setGlobalParameterByName(const std::string &param, const double value) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }
        int index_of_param;
        std::vector<std::string> global_parameter_ids = getGlobalParameterIds();
        auto iterator = std::find(global_parameter_ids.begin(), global_parameter_ids.end(), param);
        if (iterator == global_parameter_ids.end()) {
            throw std::invalid_argument("std::invalid_argument: RoadRunner::setGlobalParameterByName "
                                        "Parameter \"" + param + "\" not found in model");
        } else {
            index_of_param = static_cast<int>(std::distance(global_parameter_ids.begin(), iterator));
        }
        impl->model->setGlobalParameterValues(1, &index_of_param, &value);
    }

    double RoadRunner::getGlobalParameterByName(const std::string &param) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }
        int index_of_param;
        std::vector<std::string> global_parameter_ids = getGlobalParameterIds();
        auto iterator = std::find(global_parameter_ids.begin(), global_parameter_ids.end(), param);
        if (iterator == global_parameter_ids.end()) {
            throw std::invalid_argument("std::invalid_argument: RoadRunner::setGlobalParameterByName "
                                        "Parameter \"" + param + "\" not found in model");
        } else {
            index_of_param = static_cast<int>(std::distance(global_parameter_ids.begin(), iterator));
        }
        double value;
        impl->model->getGlobalParameterValues(1, &index_of_param, &value);
        return value;
    }

// Help("Returns the value of a global parameter by its index")
    double RoadRunner::getGlobalParameterByIndex(const int &index) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if ((index >= 0) &&
            (index < (impl->model->getNumGlobalParameters() + impl->model->getNumDepFloatingSpecies()))) {
            int arraySize = impl->model->getNumGlobalParameters() + impl->model->getNumDepFloatingSpecies();
            if (impl->model->getNumReactions() == 0 && impl->model->getNumRateRules() > 0) {
                int arraySize = impl->model->getNumGlobalParameters();
            }
            double *data = new double[arraySize];

            if (impl->model->getNumReactions() == 0 && impl->model->getNumRateRules() > 0) {
                impl->model->getGlobalParameterValues(impl->model->getNumGlobalParameters(), 0, data);
            } else {
                impl->model->getGlobalParameterValues(impl->model->getNumGlobalParameters(), 0, data);

                impl->model->getConservedMoietyValues(impl->model->getNumDepFloatingSpecies(), 0,
                                                      data + impl->model->getNumGlobalParameters());
            }

            double result = data[index];
            delete[] data;
            return result;
        }

        throw CoreException(format("Index in getNumGlobalParameters out of range: [{0}]", index));
    }

// Help("Get the values for all global parameters in the model")
    std::vector<double> RoadRunner::getGlobalParameterValues() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if (impl->model->getNumDepFloatingSpecies() > 0) {
            std::vector<double> result(impl->model->getNumGlobalParameters() +
                                       impl->model->getNumDepFloatingSpecies());

            if (result.size()) {
                impl->model->getGlobalParameterValues(
                    impl->model->getNumGlobalParameters(), 0, &result[0]);

                impl->model->getConservedMoietyValues(
                    impl->model->getNumDepFloatingSpecies(), 0,
                    &result[impl->model->getNumGlobalParameters()]);
            }
            return result;
        }

        std::vector<double> result(impl->model->getNumGlobalParameters());
        if (result.size()) {
            impl->model->getGlobalParameterValues(result.size(), 0, &result[0]);
        }
        return result;
    }


//---------------- MCA functions......
//        [Help("Get unscaled control coefficient with respect to a global parameter")]
    double RoadRunner::getuCC(const std::string &variableName, const std::string &parameterName) {
        try {
            if (!impl->model) {
                throw CoreException(gEmptyModelMessage);
            }

            ParameterType parameterType;
            VariableType variableType;
            double originalParameterValue;
            int variableIndex;
            int parameterIndex;

            std::string variableNameMod = variableName;

            variableNameMod.erase(std::remove(variableNameMod.begin(), variableNameMod.end(), '['),
                                  variableNameMod.end());
            variableNameMod.erase(std::remove(variableNameMod.begin(), variableNameMod.end(), ']'),
                                  variableNameMod.end());

            // Check the variable name
            if ((variableIndex = impl->model->getReactionIndex(variableNameMod)) >= 0) {
                variableType = vtFlux;
            } else if ((variableIndex = impl->model->getFloatingSpeciesIndex(variableNameMod)) >= 0) {
                variableType = vtSpecies;
            } else {
                throw CoreException("Unable to locate variable: [" + variableNameMod + "]");
            }

            // Check for the parameter name
            if ((parameterIndex = impl->model->getGlobalParameterIndex(parameterName)) >= 0) {
                parameterType = ptGlobalParameter;
            } else if ((parameterIndex = impl->model->getBoundarySpeciesIndex(parameterName)) >= 0) {
                parameterType = ptBoundaryParameter;
            } else if ((parameterIndex = impl->model->getConservedMoietyIndex(parameterName)) >= 0) {
                parameterType = ptConservationParameter;
            } else {
                throw CoreException("Unable to locate parameter: [" + parameterName + "]");
            }

            //Save the current state before calculating the steady state so we can restore it later.
            int nfloat = impl->model->getNumFloatingSpecies();
            std::vector<double> floats(nfloat);
            impl->model->getFloatingSpeciesAmounts(nfloat, 0, floats.data());
            int nboundary = impl->model->getNumBoundarySpecies();
            std::vector<double> boundaries(nboundary);
            impl->model->getBoundarySpeciesAmounts(nboundary, 0, boundaries.data());
            int ncomp = impl->model->getNumCompartments();
            std::vector<double> comps(ncomp);
            impl->model->getCompartmentVolumes(ncomp, 0, comps.data());
            int nparam = impl->model->getNumGlobalParameters();
            std::vector<double> params(nparam);
            impl->model->getGlobalParameterValues(nparam, 0, params.data());

            // Set if conserved moiety analysis is turned on here.
            bool restoreMoietyAnalysis = false;
            auto restoreState = [&]() {
                // The saved values are indexed by the unconverted model.
                if (restoreMoietyAnalysis) {
                    setConservedMoietyAnalysis(false);
                }
                impl->model->setFloatingSpeciesAmounts(nfloat, 0, floats.data(), false);
                impl->model->setBoundarySpeciesAmounts(nboundary, 0, boundaries.data(), false);
                impl->model->setCompartmentVolumes(ncomp, 0, comps.data(), false);
                impl->model->setGlobalParameterValues(nparam, 0, params.data(), false);
            };

            double result = 0;
            try {
                // Convert conserved moieties once for all the steady state
                // calculations below, so that none of them has to.
                if (getSteadyStateSolver()->getValue("auto_moiety_analysis")) {
                    if (!getConservedMoietyAnalysis()) {
                        updateStoichiometriesWith(impl->document.get(), impl->model.get(), getReactionIds());
                        enableConservedMoietyAnalysisIfNeeded(*this, impl->document->getModel());
                        restoreMoietyAnalysis = getConservedMoietyAnalysis();
                    }
                }
                if (restoreMoietyAnalysis) {
                    // The conversion reorders the model's symbols.
                    variableIndex = variableType == vtFlux
                                    ? impl->model->getReactionIndex(variableNameMod)
                                    : impl->model->getFloatingSpeciesIndex(variableNameMod);
                    parameterIndex = parameterType == ptGlobalParameter
                                     ? impl->model->getGlobalParameterIndex(parameterName)
                                     : impl->model->getBoundarySpeciesIndex(parameterName);
                }

                mcaSteadyState();

                // Get the original parameter value
                originalParameterValue = impl->getParameterValue(parameterType, parameterIndex);

                double hstep = differentiationStepSize(originalParameterValue,
                                                       impl->roadRunnerOptions.diffStepSize);

                impl->setParameterValue(parameterType, parameterIndex, originalParameterValue + hstep);
                mcaSteadyState();
                double fi = getVariableValue(variableType, variableIndex);

                impl->setParameterValue(parameterType, parameterIndex, originalParameterValue + 2 * hstep);
                mcaSteadyState();
                double fi2 = getVariableValue(variableType, variableIndex);

                impl->setParameterValue(parameterType, parameterIndex, originalParameterValue - hstep);
                mcaSteadyState();
                double fd = getVariableValue(variableType, variableIndex);

                impl->setParameterValue(parameterType, parameterIndex, originalParameterValue - 2 * hstep);
                mcaSteadyState();
                double fd2 = getVariableValue(variableType, variableIndex);

                // Use instead the 5th order approximation double unscaledValue = (0.5/hstep)*(fi-fd);
                // The following separated lines avoid small amounts of roundoff error
                double f1 = fd2 + 8 * fi;
                double f2 = -(8 * fd + fi2);

                result = 1 / (12 * hstep) * (f1 + f2);
            }
            catch (...) //Catch anything... and restore the original state
            {
                restoreState();
                throw;
            }

            restoreState();
            return result;
        }
        catch (const Exception &e) {
            throw CoreException(
                    "Unable to calculate control coefficients in getuCC(), perhaps due to an inability to reach the steady state.  Error from the calculation: ",
                    e.Message());
        }
    }

//        [Help("Get scaled control coefficient with respect to a global parameter")]
    double RoadRunner::getCC(const std::string &variableName, const std::string &parameterName) {
        VariableType variableType;
        ParameterType parameterType;
        int variableIndex;
        int parameterIndex;

        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        std::string variableNameMod = variableName;

        variableNameMod.erase(std::remove(variableNameMod.begin(), variableNameMod.end(), '['), variableNameMod.end());
        variableNameMod.erase(std::remove(variableNameMod.begin(), variableNameMod.end(), ']'), variableNameMod.end());

        // Check the variable name
        if ((variableIndex = impl->model->getReactionIndex(variableNameMod)) >= 0) {
            variableType = vtFlux;
        } else if ((variableIndex = impl->model->getFloatingSpeciesIndex(variableNameMod)) >= 0) {
            variableType = vtSpecies;
        } else {
            throw CoreException("Unable to locate variable: [" + variableNameMod + "]");
        }

        // Check for the parameter name
        if ((parameterIndex = impl->model->getGlobalParameterIndex(parameterName)) >= 0) {
            parameterType = ptGlobalParameter;
        } else if ((parameterIndex = impl->model->getBoundarySpeciesIndex(parameterName)) >= 0) {
            parameterType = ptBoundaryParameter;
        } else if ((parameterIndex = impl->model->getConservedMoietyIndex(parameterName)) >= 0) {
            parameterType = ptConservationParameter;
        } else {
            throw CoreException("Unable to locate parameter: [" + parameterName + "]");
        }

        double ucc = getuCC(variableNameMod, parameterName);
        double variableValue = getVariableValue(variableType, variableIndex);
        if (variableType == vtFlux && abs(variableValue) < impl->roadRunnerOptions.fluxThreshold) {
            return 0.0;
        }
        double parameterValue = impl->getParameterValue(parameterType, parameterIndex);
        return ucc * parameterValue / variableValue;
    }


    // Computes d(rate of reaction r)/d(floating species j) for every r in
    // `reactionIndices` and every j in `speciesIndices`, via a 4th-order
    // central finite-difference stencil.  Returns result[k][m]: the
    // derivative of the rate of reaction reactionIndices[m] with respect to
    // species speciesIndices[k].
    //
    // Every initial-value setter resets the model, so the model state is
    // saved and restored once for the whole batch, not once per
    // (reaction, species) pair, and each perturbed state yields the rates of
    // every requested reaction at once.
    static std::vector<std::vector<double>> unscaledElasticityColumns(
            ExecutableModel *model, double diffStepSize,
            const std::vector<int> &reactionIndices, const std::vector<int> &speciesIndices) {
        std::vector<std::vector<double>> columns(speciesIndices.size(),
                                                 std::vector<double>(reactionIndices.size(), 0.0));
        if (columns.empty() || reactionIndices.empty()) {
            return columns;
        }

        typedef int (ExecutableModel::* GetValueFuncPtr)(size_t len, int const *indx,
                                                         double *values);
        typedef int (ExecutableModel::* SetValueFuncPtr)(size_t len, int const *indx,
                                                         double const *values);

        GetValueFuncPtr getValuePtr = 0;
        GetValueFuncPtr getInitValuePtr = 0;
        SetValueFuncPtr setValuePtr = 0;
        SetValueFuncPtr setInitValuePtr = 0;
        GetValueFuncPtr getInitVolumesPtr = &ExecutableModel::getCompartmentInitVolumes;
        SetValueFuncPtr setInitVolumesPtr = &ExecutableModel::setCompartmentInitVolumes;
        GetValueFuncPtr getCurrentVolumesPtr = &ExecutableModel::getCompartmentVolumes;

        if (Config::getValue(Config::ROADRUNNER_JACOBIAN_MODE).getAs<std::int32_t>() ==
            Config::ROADRUNNER_JACOBIAN_MODE_AMOUNTS) {
            getValuePtr = &ExecutableModel::getFloatingSpeciesAmounts;
            getInitValuePtr = &ExecutableModel::getFloatingSpeciesInitAmounts;
            setValuePtr = &ExecutableModel::setFloatingSpeciesAmounts;
            setInitValuePtr = &ExecutableModel::setFloatingSpeciesInitAmounts;
        } else {
            getValuePtr = &ExecutableModel::getFloatingSpeciesConcentrations;
            getInitValuePtr = &ExecutableModel::getFloatingSpeciesInitConcentrations;
            setValuePtr = &ExecutableModel::setFloatingSpeciesConcentrations;
            setInitValuePtr = &ExecutableModel::setFloatingSpeciesInitConcentrations;
        }

        // Need to save the time, too, since calling setInitValuePtr will
        // reset time to -inf.  We can't *not* call reset, either, as it's
        // necessary for other things to work.
        double origTime = model->getTime();

        // Setting init values automatically sets the current values to the
        // init values, so save the current values to set them back as init
        // conditions.
        std::vector<double> currentVals(model->getNumFloatingSpecies());
        if (currentVals.size()) {
            (model->*getValuePtr)(currentVals.size(), 0, &currentVals[0]);
        }

        // If the initial volumes have changed, we have to set them, but
        // we'll need to reset them later.
        std::vector<double> origInitVolumes(model->getNumCompartments());
        if (origInitVolumes.size()) {
            (model->*getInitVolumesPtr)(origInitVolumes.size(), 0, &origInitVolumes[0]);
        }

        std::vector<double> currentVolumes(model->getNumCompartments());
        if (currentVolumes.size()) {
            (model->*getCurrentVolumesPtr)(currentVolumes.size(), 0, &currentVolumes[0]);
        }

        // Don't try to compute any elasticities if there a numerically suspicious values
        for (size_t i = 0; i + 1 < currentVals.size(); i++) {
            if (fabs(currentVals[i]) > 1E100) {
                throw std::runtime_error(
                        "Floating species concentations are of the order of 1E100, unable to compute elasticities");
            }
        }

        std::vector<double> origInitVal(model->getNumFloatingSpecies());
        if (origInitVal.size()) {
            (model->*getInitValuePtr)(origInitVal.size(), 0, &origInitVal[0]);
        }

        // Sets every floating species' value from `vals`, one species at a
        // time.  This allows us to set normal species and species with rate
        // rules, while skipping species with assignment rules (whose values
        // cannot be set).
        auto setAllFloatingSpeciesValues = [&](SetValueFuncPtr ptr, const std::vector<double> &vals) {
            for (int s = 0; s < (int) vals.size(); ++s) {
                try {
                    (model->*ptr)(1, &s, &vals[s]);
                } catch (const std::exception &) {
                    // Governed by an assignment rule -- nothing to do,
                    // its value is always recomputed from other values.
                }
            }
        };

        std::vector<int> settableSpecies;
        std::vector<double> settableVals;
        auto restoreSettableInitValues = [&]() {
            for (size_t m = 0; m < settableSpecies.size(); ++m) {
                settableVals[m] = currentVals[settableSpecies[m]];
            }
            (model->*setInitValuePtr)(settableSpecies.size(), settableSpecies.data(), settableVals.data());
            model->setTime(origTime);
        };

        std::vector<double> rates(reactionIndices.size());
        auto ratesWithSpeciesInitValue = [&](int j, double value) {
            (model->*setInitValuePtr)(1, &j, &value);
            model->setTime(origTime);
            model->getReactionRates(reactionIndices.size(), reactionIndices.data(), rates.data());
            return rates;
        };

        try {
            // First set the initial volumes so everything else matches.
            if (currentVolumes.size()) {
                (model->*setInitVolumesPtr)(currentVolumes.size(), 0, &currentVolumes[0]);
            }

            // Now set init amounts to current amounts, restore them later.
            // Have to do this as this is only way to set conserved moiety
            // values.  Record which species accept a value, so the whole
            // set can be restored with a single call (and so a single
            // reset) after each species is perturbed.
            for (int s = 0; s < (int) currentVals.size(); ++s) {
                try {
                    (model->*setInitValuePtr)(1, &s, &currentVals[s]);
                    settableSpecies.push_back(s);
                } catch (const std::exception &) {
                    // Governed by an assignment rule.
                }
            }
            settableVals.resize(settableSpecies.size());
            model->setTime(origTime);

            for (size_t k = 0; k < speciesIndices.size(); ++k) {
                int j = speciesIndices[k];
                double origCurrentVal = currentVals[j];

                // sanity check
                double tmp = 0;
                (model->*getInitValuePtr)(1, &j, &tmp);
                assert_similar(origCurrentVal, tmp);
                (model->*getValuePtr)(1, &j, &tmp);
                assert_similar(origCurrentVal, tmp);

                double hstep = differentiationStepSize(origCurrentVal, diffStepSize);

                std::vector<double> fi = ratesWithSpeciesInitValue(j, origCurrentVal + hstep);
                std::vector<double> fi2 = ratesWithSpeciesInitValue(j, origCurrentVal + 2 * hstep);
                std::vector<double> fd = ratesWithSpeciesInitValue(j, origCurrentVal - hstep);
                std::vector<double> fd2 = ratesWithSpeciesInitValue(j, origCurrentVal - 2 * hstep);

                // Use instead the 5th order approximation
                // double unscaledElasticity = (0.5/hstep)*(fi-fd);
                // The following separated lines avoid small amounts of roundoff error
                for (size_t m = 0; m < reactionIndices.size(); ++m) {
                    double f1 = fd2[m] + 8 * fi[m];
                    double f2 = -(8 * fd[m] + fi2[m]);
                    columns[k][m] = 1 / (12 * hstep) * (f1 + f2);
                }

                restoreSettableInitValues();
            }
        }
        catch (const std::exception &) {
            // Whatever happens, make sure we restore the species and volumes levels, and time.
            if (origInitVolumes.size()) {
                (model->*setInitVolumesPtr)(origInitVolumes.size(), 0, &origInitVolumes[0]);
            }
            setAllFloatingSpeciesValues(setInitValuePtr, origInitVal);
            model->setTime(origTime);

            setAllFloatingSpeciesValues(setValuePtr, currentVals);
            throw;
        }

        // Whatever happens, make sure we restore the species and volumes levels, and time.
        // The initial volumes go first: setting initial concentrations
        // converts them to amounts using the initial volumes.
        if (origInitVolumes.size()) {
            (model->*setInitVolumesPtr)(origInitVolumes.size(), 0, &origInitVolumes[0]);
        }
        setAllFloatingSpeciesValues(setInitValuePtr, origInitVal);

        setAllFloatingSpeciesValues(setValuePtr, currentVals);
        model->setTime(origTime);

        return columns;
    }

    double RoadRunner::getUnscaledSpeciesElasticity(int reactionId, int speciesIndex) {
        get_self();

        check_model();

        return unscaledElasticityColumns(self.model.get(), self.roadRunnerOptions.diffStepSize,
                                         {reactionId}, {speciesIndex})[0][0];
    }


    ls::DoubleMatrix RoadRunner::getUnscaledElasticityMatrix() {
        get_self();

        check_model();

        // Rows: reactions, followed by "<speciesId>_rate_rule" rules 
        // for floating species with rate rules.
        int nReactions = self.model->getNumReactions();
        std::vector<int> rateRuleSlot = rateRuleSlotForFloatingSpecies(self.model.get());
        std::vector<int> rrIndices = rateRuleSpeciesIndicesInOrder(rateRuleSlot);
        int nRateRuleRows = (int) rrIndices.size();

        ls::DoubleMatrix uElastMatrix(nReactions + nRateRuleRows, self.model->getNumFloatingSpecies());

        uElastMatrix.setRowNames(extendedProcessIds(*this, self.model.get(), rateRuleSlot));
        uElastMatrix.setColNames(getFloatingSpeciesIds());

        std::vector<bool> isAssignmentRuleSpecies = assignmentRuleFloatingSpeciesMask(self.model.get());
        bool skipAssignmentRuleSpecies = !self.loadOpt.getConservedMoietyConversion();

        // Species that originally were assignment rules should be skipped,
        // since they can't be part of MCA in general, but if a species
        // is a conserved moiety species, it still applies.
        std::vector<int> allFloatingSpecies;
        for (int c = 0; c < self.model->getNumFloatingSpecies(); ++c) {
            if (!isAssignmentRuleSpecies[c] || !skipAssignmentRuleSpecies) {
                allFloatingSpecies.push_back(c);
            }
        }

        std::vector<int> reactionIndices(nReactions);
        for (int i = 0; i < nReactions; i++) {
            reactionIndices[i] = i;
        }
        std::vector<std::vector<double>> reactionColumns = unscaledElasticityColumns(
                self.model.get(), self.roadRunnerOptions.diffStepSize, reactionIndices, allFloatingSpecies);
        for (size_t k = 0; k < allFloatingSpecies.size(); ++k) {
            for (int i = 0; i < nReactions; i++) {
                uElastMatrix[i][allFloatingSpecies[k]] = reactionColumns[k][i];
            }
        }

        if (nRateRuleRows > 0) {
            for (int r = 0; r < nRateRuleRows; ++r) {
                std::vector<double> row = differentiateRateOfChange(
                        *this, self.model.get(), rateRuleSlot[rrIndices[r]], allFloatingSpecies,
                        self.roadRunnerOptions.diffStepSize);
                for (size_t k = 0; k < allFloatingSpecies.size(); ++k) {
                    uElastMatrix[nReactions + r][allFloatingSpecies[k]] = row[k];
                }
            }
        }

        return uElastMatrix;
    }

    ls::DoubleMatrix RoadRunner::getScaledElasticityMatrix() {
        get_self();

        check_model();

        ls::DoubleMatrix uelast = getUnscaledElasticityMatrix();
        ls::DoubleMatrix result(uelast.RSize(), uelast.CSize());

        result.setColNames(uelast.getColNames());
        result.setRowNames(uelast.getRowNames());

        // uelast's rows beyond the real reactions are rate-rule
        // pseudo-processes (see getUnscaledElasticityMatrix); their "rate"
        // is the rate rule's own current value rather than a reaction
        // rate, hence extendedProcessRates() instead of a plain
        // getReactionRates() call.
        std::vector<int> rateRuleSlot = rateRuleSlotForFloatingSpecies(self.model.get());
        std::vector<double> rates = extendedProcessRates(*this, self.model.get(), rateRuleSlot);

        for (int i = 0; i < uelast.RSize(); i++) {
            for (int j = 0; j < uelast.CSize(); j++) // Columns are species
            {
                double concentration = 0;
                self.model->getFloatingSpeciesConcentrations(1, &j, &concentration);

                result[i][j] = uelast[i][j] * concentration / rates[i];
            }
        }
        return result;
    }


    double RoadRunner::getScaledFloatingSpeciesElasticity(const std::string &reactionName,
                                                          const std::string &speciesName) {
        get_self();

        check_model();

        int speciesIndex = 0;
        int reactionIndex = 0;

        if ((speciesIndex = self.model->getFloatingSpeciesIndex(speciesName)) < 0) {
            throw std::invalid_argument("invalid species name: " + speciesName);
        }
        if ((reactionIndex = self.model->getReactionIndex(reactionName)) < 0) {
            throw std::invalid_argument("invalid reaction name: " + reactionName);
        }

        double concentration = 0;
        self.model->getFloatingSpeciesConcentrations(1, &speciesIndex, &concentration);

        double reactionRate = 0;
        self.model->getReactionRates(1, &reactionIndex, &reactionRate);

        return getUnscaledSpeciesElasticity(reactionIndex, speciesIndex) *
               concentration / reactionRate;
    }


    // Brings the model to the steady state at which control coefficients are computed.
    static void steadyStateForControlCoefficients(RoadRunner &rr) {
        if (rr.steadyState() > rr.getSteadyStateThreshold()) {
            if (rr.steadyState() > 1E-2) {
                throw CoreException("Unable to locate steady state during control coefficient computation");
            }
        }
    }

    // Computes the unscaled concentration control coefficients, ucc = -L Jac^-1 Nr,
    // from the unscaled elasticities at the current state.
    static ls::DoubleMatrix unscaledConcentrationControlCoefficients(RoadRunner &rr, ExecutableModel *model,
                                                                     LibStructural *ls,
                                                                     ls::DoubleMatrix &uelast) {
        // Fetch Nr/L directly from LibStructural rather than through the
        // public getNrMatrix()/getLinkMatrix() wrappers -- those
        // intentionally preserve LibStructural's own native ordering for
        // callers who ask for those matrices directly. Nr's
        // reaction-columns and L's species-rows need reconciling to
        // roadrunner's own ordering before combining with uelast; the
        // "independent species" dimension shared between Nr's rows and
        // L's columns is left untouched, since LibStructural already
        // keeps that dimension self-consistent between the two.
        std::vector<std::string> nrRowLabels, nrColLabels;
        ls->getNrMatrixLabels(nrRowLabels, nrColLabels);
        ls::DoubleMatrix Nr = importLibStructMatrix(*ls->getNrMatrix(), nrRowLabels, nrColLabels,
                                                     {}, rr.getReactionIds());

        std::vector<std::string> linkRowLabels, linkColLabels;
        ls->getLinkMatrixLabels(linkRowLabels, linkColLabels);
        ls::DoubleMatrix LinkMatrix = importLibStructMatrix(*ls->getLinkMatrix(), linkRowLabels, linkColLabels,
                                                             rr.getFloatingSpeciesIds(), {});

        // Give each rate-rule floating species its own row in Nr and
        // column in L.
        std::vector<int> rateRuleSlot = rateRuleSlotForFloatingSpecies(model);
        extendNrAndLinkForRateRuleSpecies(Nr, LinkMatrix, rr.getFloatingSpeciesIds(), rateRuleSlot);

        ls::DoubleMatrix T1 = mult(Nr, uelast);
        ls::DoubleMatrix Jac = mult(T1, LinkMatrix);

        // Compute -Jac
        ls::DoubleMatrix T2 = Jac * (-1.0);

        ComplexMatrix temp(T2); //Get a complex matrix from a double one. Imag part is zero
        ComplexMatrix Inv = GetInverse(temp);

        // &&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&
        // Sauro: mult which takes complex matrix need to be implemented
        ls::DoubleMatrix T3 = mult(Inv, Nr); // Compute ( - Jac)^-1 . Nr

        // Finally include the dependent set as well.
        ls::DoubleMatrix T4 = mult(LinkMatrix, T3); // Compute L (iwI - Jac)^-1 . Nr

        T4.setRowNames(rr.getFloatingSpeciesIds());
        T4.setColNames(extendedProcessIds(rr, model, rateRuleSlot));

        return T4;
    }

// Use the formula: ucc = -L Jac^-1 Nr
// [Help("Compute the matrix of unscaled concentration control coefficients")]
    ls::DoubleMatrix RoadRunner::getUnscaledConcentrationControlCoefficientMatrix() {
        get_self();

        check_model();

        steadyStateForControlCoefficients(*this);
        ls::DoubleMatrix uelast = getUnscaledElasticityMatrix();

        return unscaledConcentrationControlCoefficients(*this, self.model.get(), getLibStruct(), uelast);
    }


    ls::DoubleMatrix RoadRunner::getScaledConcentrationControlCoefficientMatrix() {
        get_self();

        check_model();

        ls::DoubleMatrix ucc = getUnscaledConcentrationControlCoefficientMatrix();

        if (ucc.size() > 0) {
            // ucc's columns beyond the real reactions are rate-rule
            // pseudo-processes (see getUnscaledElasticityMatrix); their
            // "rate" is the rate rule's own current value rather than a
            // reaction rate, hence extendedProcessRates() instead of a
            // plain getReactionRates() call.
            std::vector<int> rateRuleSlot = rateRuleSlotForFloatingSpecies(self.model.get());
            std::vector<double> rates = extendedProcessRates(*this, self.model.get(), rateRuleSlot);

            for (int i = 0; i < ucc.RSize(); i++) {
                for (int j = 0; j < ucc.CSize(); j++) {
                    double conc = 0;
                    self.model->getFloatingSpeciesConcentrations(1, &i, &conc);
                    ucc[i][j] = ucc[i][j] * rates[j] / conc;
                }
            }
        }
        return ucc;
    }

// Use the formula: ucc = elast CS + I
// [Help("Compute the matrix of unscaled flux control coefficients")]
    ls::DoubleMatrix RoadRunner::getUnscaledFluxControlCoefficientMatrix() {
        get_self();

        check_model();

        steadyStateForControlCoefficients(*this);
        ls::DoubleMatrix uec = getUnscaledElasticityMatrix();
        ls::DoubleMatrix ucc = unscaledConcentrationControlCoefficients(*this, self.model.get(), getLibStruct(), uec);

        ls::DoubleMatrix T1 = mult(uec, ucc);

        // Add an identity matrix I to T1, that is add a 1 to every diagonal of T1
        for (int i = 0; i < T1.RSize(); i++) {
            T1[i][i] = T1[i][i] + 1;
        }

        std::vector<int> rateRuleSlot = rateRuleSlotForFloatingSpecies(self.model.get());
        std::vector<std::string> processIds = extendedProcessIds(*this, self.model.get(), rateRuleSlot);
        T1.setRowNames(processIds);
        T1.setColNames(processIds);

        return T1;
    }

// [Help("Compute the matrix of scaled flux control coefficients")]
    ls::DoubleMatrix RoadRunner::getScaledFluxControlCoefficientMatrix() {
        try {
            if (!impl->model) {
                throw CoreException(gEmptyModelMessage);
            }

            ls::DoubleMatrix ufcc = getUnscaledFluxControlCoefficientMatrix();

            if (ufcc.RSize() > 0) {
                // ufcc's rows/cols beyond the real reactions are rate-rule
                // pseudo-processes (see getUnscaledElasticityMatrix); use
                // extendedProcessRates()/extendedProcessIds() instead of
                // per-cell getReactionRates()/getReactionId() calls so
                // those are scaled and logged correctly too.
                std::vector<int> rateRuleSlot = rateRuleSlotForFloatingSpecies(impl->model.get());
                std::vector<double> rates = extendedProcessRates(*this, impl->model.get(), rateRuleSlot);
                std::vector<std::string> processIds = extendedProcessIds(*this, impl->model.get(), rateRuleSlot);

                for (int i = 0; i < ufcc.RSize(); i++) {
                    double irate = rates[i];
                    if (abs(irate) < impl->roadRunnerOptions.fluxThreshold) {
                        rrLog(rr::Logger::LOG_INFORMATION) << "The reaction '";
                        rrLog(rr::Logger::LOG_INFORMATION) << processIds[i];
                        rrLog(rr::Logger::LOG_INFORMATION) << "' value is close to zero, so setting the scaled coefficients to zero as well.";
                        irate = 0;
                    }
                    for (int j = 0; j < ufcc.CSize(); j++) {
                        if (irate != 0) {
                            double jrate = rates[j];
                            ufcc[i][j] = ufcc[i][j] * jrate / irate;
                        } else {
                            ufcc[i][j] = 0;
                        }
                    }
                }
            }
            return ufcc;
        }
        catch (const Exception &e) {
            throw CoreException("Unexpected error from getScaledFluxControlCoefficientMatrix(): ", e.Message());
        }
    }

    void convertSBMLVersionDocument(libsbml::SBMLDocument* doc, int level, int version) {
      // this does an in-place conversion, at least for the time being
      libsbml::SBMLLevelVersionConverter versionConverter;

      libsbml::ConversionProperties versionProps = versionConverter.getDefaultProperties();

      // this is how the target version is set
      libsbml::SBMLNamespaces targetNamespace(level, version);

      // clones the ns
      versionProps.setTargetNamespaces(&targetNamespace);

      versionConverter.setProperties(&versionProps);

      // converter does an in-place conversion
      doc->setApplicableValidators((unsigned char)Config::getInt(
        Config::SBML_APPLICABLEVALIDATORS));

      versionConverter.setDocument(doc);

      if (versionConverter.convert() != libsbml::LIBSBML_OPERATION_SUCCESS) {
        rrLog(rr::Logger::LOG_ERROR) << "could not change source sbml level or version";

        const libsbml::SBMLErrorLog* log = doc->getErrorLog();
        std::string errors = log ? log->toString() : std::string(" NULL SBML Error Log");
        rrLog(rr::Logger::LOG_ERROR) << "Conversion Errors: " + errors;

        throw std::logic_error("Error version converting sbml: " + errors);
      }
    }

    static std::string convertSBMLVersion(const std::string &str, int level, int version) {
        libsbml::SBMLReader reader;
        std::stringstream stream;
        libsbml::SBMLDocument *doc = 0;


        try {
            // new doc
            doc = reader.readSBMLFromString(str);
            convertSBMLVersionDocument(doc, level, version);
            libsbml::SBMLWriter writer;
            writer.writeSBML(doc, stream);
            delete doc;
        }
        catch (std::exception &) {
            delete doc;
            throw;
        }

        return stream.str();
    }

    std::string RoadRunner::getSBML(int level, int version) {
        check_model();

        std::stringstream stream;

        libsbml::SBMLWriter writer;
        if (level > 0 && version > 0 && level != impl->document->getLevel() && version != impl->document->getVersion()) {
          //Need to convert the level/version
          libsbml::SBMLDocument doc(*impl->document.get());
          convertSBMLVersionDocument(&doc, level, version);
          writer.writeSBML(impl->document.get(), stream);
        }
        else {
          writer.writeSBML(impl->document.get(), stream);
        }

        return stream.str();
    }

    libsbml::SBMLDocument* RoadRunner::getCurrentSBMLDocument(int level, int version)
    {
      if (!impl->model) {
        libsbml::SBMLDocument* empty = new libsbml::SBMLDocument(level, version);
        empty->createModel();
        return empty;
      }
      get_self();

      libsbml::SBMLDocument* doc = impl->document->clone();
      libsbml::Model* model = doc->getModel();

      while (model->getNumInitialAssignments() > 0) {
        delete model->removeInitialAssignment(0);
      }

      std::vector<std::string> array = getFloatingSpeciesIds();
      for (int i = 0; i < array.size(); i++) {
        double value = 0;
        if (model->getSpecies(array[i])) {
          if (model->getSpecies(array[i])->isSetInitialConcentration()) {
            impl->model->getFloatingSpeciesConcentrations(1, &i, &value);
            setSBMLValue(model, array[i], value, true);
          }
          else {
            impl->model->getFloatingSpeciesAmounts(1, &i, &value);
            setSBMLValue(model, array[i], value, false);
          }
        }
      }

      array = getBoundarySpeciesIds();
      for (int i = 0; i < array.size(); i++) {
        double value = 0;
        if (model->getSpecies(array[i])) {
          if (model->getSpecies(array[i])->isSetInitialConcentration()) {
            impl->model->getBoundarySpeciesConcentrations(1, &i, &value);
            setSBMLValue(model, array[i], value, true);
          }
          else {
            impl->model->getBoundarySpeciesAmounts(1, &i, &value);
            setSBMLValue(model, array[i], value, false);
          }
        }
      }

      array = getCompartmentIds();
      for (int i = 0; i < array.size(); i++) {
        double value = 0;
        impl->model->getCompartmentVolumes(1, &i, &value);
        try {
          setSBMLValue(model, array[i], value);
        }
        catch(std::exception e) {
          continue;
        }
      }

      array = getGlobalParameterIds();
      for (int i = 0; i < impl->model->getNumGlobalParameters(); i++) {
        double value = 0;
        impl->model->getGlobalParameterValues(1, &i, &value);

        libsbml::Parameter* param = model->getParameter(array[i]);
        if (param != NULL) {
          param->setValue(value);
        }
        else {
          //Could be a species reference that we converted to a global parameter.
          if (self.model->getConservedMoietyIndex(array[i]) < 0) {
            libsbml::SBase* ref = model->getElementBySId(array[i]);
            if (ref == NULL || ref->getTypeCode() != libsbml::SBML_SPECIES_REFERENCE) {
              continue;
            }
            libsbml::SpeciesReference* sref = static_cast<libsbml::SpeciesReference*>(ref);
            sref->setStoichiometry(value);

          }
        }
      }

      //Set any changed stoichiometries
      updateStoichiometriesWith(doc, impl->model.get(), getReactionIds());


      if (level > 0 && version > 0 && level != doc->getLevel() && version != doc->getVersion()) {
        convertSBMLVersionDocument(doc, level, version);
      }
      return doc;
    }

    void RoadRunner::updateStoichiometriesWith(libsbml::SBMLDocument* doc, ExecutableModel* ex_model, vector<string> rxnids)
    {
      if (!doc || !ex_model) {
        return;
      }
      libsbml::Model* model = doc->getModel();
      if (!model) {
        return;
      }
      int n_ind = ex_model->getNumIndFloatingSpecies();
      for (int nr = 0; nr < rxnids.size(); nr++) {
        string rxnid = rxnids[nr];
        libsbml::Reaction* rxn = model->getReaction(rxnid);
        if (!rxn) continue;
        int rxnindex = ex_model->getReactionIndex(rxnid);

        // First pass: sum stoichiometries across both reactants and products per species.
        // We use the same sign convention as getStoichiometry(): negative for reactants,
        // positive for products.
        std::map<string, double> totalStoich;
        for (unsigned int r = 0; r < rxn->getNumReactants(); r++) {
          libsbml::SpeciesReference* sr = rxn->getReactant(r);
          totalStoich[sr->getSpecies()] -= sr->getStoichiometry();
        }
        for (unsigned int p = 0; p < rxn->getNumProducts(); p++) {
          libsbml::SpeciesReference* sp = rxn->getProduct(p);
          totalStoich[sp->getSpecies()] += sp->getStoichiometry();
        }

        // Second pass: for each species, apply any delta to the first species reference
        // seen across both reactants and products.
        set<string> seen;
        for (unsigned int r = 0; r < rxn->getNumReactants(); r++) {
          libsbml::SpeciesReference* sr = rxn->getReactant(r);
          string specid = sr->getSpecies();
          if (seen.find(specid) != seen.end()) continue;
          seen.insert(specid);

          int specindex = ex_model->getFloatingSpeciesIndex(specid);
          if (specindex < 0) continue;
          if (specindex >= n_ind) continue;

          double desired = ex_model->getStoichiometry(specindex, rxnindex);  // negative
          double delta = desired - totalStoich[specid];
          if (std::abs(delta) > 1e-15) {
            // Reactant stoichiometries are positive in SBML, so subtract delta
            sr->setStoichiometry(sr->getStoichiometry() - delta);
          }
        }
        for (unsigned int p = 0; p < rxn->getNumProducts(); p++) {
          libsbml::SpeciesReference* sp = rxn->getProduct(p);
          string specid = sp->getSpecies();
          if (seen.find(specid) != seen.end()) continue;
          seen.insert(specid);

          int specindex = ex_model->getFloatingSpeciesIndex(specid);
          if (specindex < 0) continue;
          if (specindex >= n_ind) continue;

          double desired = ex_model->getStoichiometry(specindex, rxnindex);  // positive
          double delta = desired - totalStoich[specid];
          if (std::abs(delta) > 1e-15) {
            // Product stoichiometries are positive in SBML, so add delta
            sp->setStoichiometry(sp->getStoichiometry() + delta);
          }
        }
      }
    }

    std::string RoadRunner::getCurrentSBML(int level, int version) {

        std::stringstream stream;

        libsbml::SBMLDocument* doc = getCurrentSBMLDocument(level, version);

        libsbml::SBMLWriter writer;
        writer.writeSBML(doc, stream);
        delete doc;

        return stream.str();
    }

    void RoadRunner::changeInitialConditions(const std::vector<double>& ic) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        if (ic.size()) {
            impl->model->setFloatingSpeciesConcentrations(ic.size(), 0, &ic[0]);
            impl->model->setFloatingSpeciesInitConcentrations(ic.size(), 0, &ic[0]);
        }
    }

// Help("Returns the current std::vector of reactions rates")
    std::vector<double> RoadRunner::getReactionRates() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        std::vector<double> rates(impl->model->getNumReactions());
        if (rates.size()) {
            impl->model->getReactionRates(rates.size(), 0, &rates[0]);
        }
        return rates;
    }


    void RoadRunner::setValue(const std::string &sId, double dValue) {
        check_model();

        //Run 'createSelection' so it throws if it's an invalid ID right away.
        SelectionRecord sel = createSelection(sId);

        if (sel.selectionType & SelectionRecord::INITIAL) {
            if (sel.selectionType & SelectionRecord::CONCENTRATION) {
                setInitConcentration(sel.p1, dValue);
            }
            else if (sel.selectionType & SelectionRecord::STOICHIOMETRY && !sel.p2.empty()) {
                // unnamed speciesReference, addressed by species + reaction
                // rather than by id.
                setInitStoichiometryValue(sel.p1, sel.p2, dValue);
            }
            else {
                setInitValue(sel.p1, dValue);
            }
        }
        else {
            try {
                impl->model->setValue(sId, dValue);
            }
            catch (const rrllvm::LLVMException&) {
                // The compiled model only sees the assignment rule that an
                // algebraic rule was turned into, so its message names the
                // wrong kind of rule.
                if (isSolvedByAlgebraicRule(sel.p1)) {
                    throw rrllvm::LLVMException("Could not set value for " + sel.p1
                        + ", as it is determined by an algebraic rule, and can not be set independently.");
                }
                throw;
            }
        }
    }

    bool RoadRunner::isSolvedByAlgebraicRule(const std::string &sId) const {
        using namespace libsbml;
        if (!impl->document || !impl->document->isSetModel()) {
            return false;
        }
        const Model *sbmlModel = impl->document->getModel();
        if (sbmlModel->getAssignmentRuleByVariable(sId) || sbmlModel->getRateRuleByVariable(sId)) {
            return false;
        }
        for (unsigned i = 0; i < sbmlModel->getNumRules(); ++i) {
            const Rule *rule = sbmlModel->getRule(i);
            if (!rule->isAlgebraic() || !rule->isSetMath()) {
                continue;
            }
            std::unique_ptr<List> names(rule->getMath()->getListOfNodes(
                [](const ASTNode* node) -> int { return node->getType() == AST_NAME; }));
            for (unsigned j = 0; j < names->getSize(); ++j) {
                if (static_cast<const ASTNode*>(names->get(j))->getName() == sId) {
                    return true;
                }
            }
        }
        return false;
    }


    double RoadRunner::getValue(const std::string &sel) {
        return getValue(createSelection(sel));
    }


    std::vector<double> RoadRunner::getSelectedValues() {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        std::vector<double> result;
        result.resize(impl->mSelectionList.size());

        const SelectedRates *rates = evaluateSelectedRates(impl->mSelectionList);
        for (int i = 0; i < impl->mSelectionList.size(); i++) {
            result[i] = getNthSelectedOutput(i, impl->model->getTime(), rates);
        }
        return result;
    }


    static std::vector<std::string> createSelectionList(const SimulateOptions &o) {
        //read from settings the variables found in the amounts and concentrations lists
        std::vector<std::string> result;

        // have an implied time
        result.emplace_back("time");

        // need to add them in order
        for (std::vector<std::string>::const_iterator var = o.variables.begin(); var != o.variables.end(); ++var) {
            if (find(o.concentrations.begin(), o.concentrations.end(), *var)
                != o.concentrations.end()) {
                result.push_back("[" + *var + "]");
            } else {
                result.push_back(*var);
            }

        }

        return result;
    }

    SelectionRecord RoadRunner::createSelection(const std::string &str) {
        if (!impl->model) {
            throw Exception("Can not create selection without a model");
        }

        SelectionRecord sel(str);

        if (sel.selectionType == SelectionRecord::UNKNOWN) {
            throw Exception("invalid selection std::string " + str);
        }

        // check to see that we have valid selection ids
        switch (sel.selectionType) {
            case SelectionRecord::TIME:
            case SelectionRecord::UNKNOWN_ELEMENT:
                // check for sbml element types

                if ((sel.index = impl->model->getFloatingSpeciesIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::FLOATING_AMOUNT;
                    break;
                } else if ((sel.index = impl->model->getBoundarySpeciesIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::BOUNDARY_AMOUNT;
                    break;
                } else if ((sel.index = impl->model->getCompartmentIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::COMPARTMENT;
                    break;
                } else if ((sel.index = impl->model->getGlobalParameterIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::GLOBAL_PARAMETER;
                    break;
                } else if ((sel.index = impl->model->getReactionIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::REACTION_RATE;
                    break;
                } else if ((sel.index = impl->model->getMultiSpeciesReferenceIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::MULTI_SPECIES_REFERENCE;
                    break;
                } else if ((sel.index = impl->model->getStoichiometryIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::STOICHIOMETRY;
                    break;
                } else if (sel.selectionType == SelectionRecord::TIME) {
                    //Need to put this here in case there's an actual SBML variable called 'time'
                    break;
                } else {
                    throw Exception("No sbml element exists for symbol '" + str + "'");
                    break;
                }
            case SelectionRecord::UNKNOWN_CONCENTRATION:
                if ((sel.index = impl->model->getFloatingSpeciesIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::FLOATING_CONCENTRATION;
                    break;
                } else if ((sel.index = impl->model->getBoundarySpeciesIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::BOUNDARY_CONCENTRATION;
                    break;
                } else {
                    std::string msg = "No sbml element exists for concentration selection '" + str + "'";
                    throw Exception(msg);
                    break;
                }
            case SelectionRecord::FLOATING_AMOUNT_RATE:
                if ((sel.index = impl->model->getFloatingSpeciesIndex(sel.p1)) >= 0) {
                    break;
                } else if ((sel.index = impl->model->getBoundarySpeciesIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::BOUNDARY_AMOUNT_RATE;
                    break;
                } else if ((sel.index = impl->model->getGlobalParameterIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::GLOBAL_PARAMETER_RATE;
                    break;
                } else if ((sel.index = impl->model->getCompartmentIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::COMPARTMENT_RATE;
                    break;
                } else {
                    throw Exception("Invalid id '" + str +
                                    "' for rate of change: must be a floating species, global parameter, or compartment.");
                    break;
                }
            case SelectionRecord::FLOATING_CONCENTRATION_RATE:
                if ((sel.index = impl->model->getFloatingSpeciesIndex(sel.p1)) >= 0) {
                    break;
                } else if ((sel.index = impl->model->getBoundarySpeciesIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::BOUNDARY_CONCENTRATION_RATE;
                    break;
                } else {
                    throw Exception(
                            "Invalid id '" + str + "' for concentration rate of change: must be a floating species.");
                    break;
                }
            case SelectionRecord::CONTROL:
            case SelectionRecord::UNSCALED_CONTROL:
                // check that the control coef args are valid
                if (impl->model->getReactionIndex(sel.p1) >= 0 ||
                    impl->model->getFloatingSpeciesIndex(sel.p1) >= 0) {
                    if (impl->model->getGlobalParameterIndex(sel.p2) >= 0 ||
                        impl->model->getBoundarySpeciesIndex(sel.p2) >= 0 ||
                        impl->model->getConservedMoietyIndex(sel.p2) >= 0) {
                        rrLog(Logger::LOG_INFORMATION) << "Valid metabolic control selection: " << sel.to_repr();
                    } else {
                        throw Exception("The second argument to a metabolic control coefficient selection, " + sel.p2 +
                                        ", must be either a global parameter, boundary species or conserved sum");
                    }
                } else {
                    throw Exception("The first argument to a metabolic control coefficient selection, " + sel.p1 +
                                    ", must be either a reaction or a floating species.");
                }

                break;
            case SelectionRecord::ELASTICITY:
            case SelectionRecord::UNSCALED_ELASTICITY:
                // check that the elasticity coef args are valid
                if (impl->model->getReactionIndex(sel.p1) >= 0) {
                    if (impl->model->getGlobalParameterIndex(sel.p2) >= 0 ||
                        impl->model->getBoundarySpeciesIndex(sel.p2) >= 0 ||
                        impl->model->getFloatingSpeciesIndex(sel.p2) >= 0) {
                        rrLog(Logger::LOG_INFORMATION) << "Valid elasticity coefficient selection: " << sel.to_repr();
                    } else {
                        throw Exception("The second argument to an elasticity coefficient selection, " + sel.p2 +
                                        ", must be either a global parameter or a species.");
                    }
                } else {
                    throw Exception("The first argument to a metabolic control coefficient selection, " + sel.p1 +
                                    ", must be a reaction.");
                }

                break;
            case SelectionRecord::EIGENVALUE_REAL:
            case SelectionRecord::EIGENVALUE_IMAG:
            case SelectionRecord::EIGENVALUE_COMPLEX:
                if ((sel.index = impl->model->getFloatingSpeciesIndex(sel.p1)) >= 0) {
                    break;
                } else {
                    throw Exception("eigen argument '" + sel.p1 + "' is not a floating species.");
                }
                break;
            case SelectionRecord::STOICHIOMETRY:
                if (sel.p2.empty()) {
                  if (impl->model->getStoichiometryIndex(sel.p1) < 0) {
                    throw Exception("The id '" + sel.p1 + "' is not the id of a stoichiometry (speciesReference).");
                  }
                  break;
                }
                else {
                    if (impl->model->getFloatingSpeciesIndex(sel.p1) >= 0) {
                        if (impl->model->getReactionIndex(sel.p2) >= 0) {
                            sel.index = impl->model->getStoichiometryIndex(sel.p1, sel.p2);
                            if (sel.index < 0) {
                              throw Exception("The species id '" + sel.p1 + "' and reaction id '" + sel.p2 + "' does not lead to a valid stoichiometry.");
                            }
                            break;
                        } else {
                            throw Exception("second argument to stoich '" + sel.p2 + "' is not a reaction id.");
                        }
                    } else {
                        throw Exception("first argument to stoich '" + sel.p1 + "' is not a floating species id.");
                    }
                }
            case SelectionRecord::INITIAL_CONCENTRATION:
                if ((sel.index = impl->model->getFloatingSpeciesIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::INITIAL_FLOATING_CONCENTRATION;
                    break;
                } else if ((sel.index = impl->model->getBoundarySpeciesIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::INITIAL_BOUNDARY_CONCENTRATION;
                    break;
                } else {
                    throw Exception("Invalid id '" + sel.p1 + "' for initial concentration");
                    break;
                }
            case SelectionRecord::INITIAL_AMOUNT:
                if ((sel.index = impl->model->getFloatingSpeciesIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::INITIAL_FLOATING_AMOUNT;
                    break;
                } else if ((sel.index = impl->model->getBoundarySpeciesIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::INITIAL_BOUNDARY_AMOUNT;
                    break;
                } else if ((sel.index = impl->model->getGlobalParameterIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::INITIAL_GLOBAL_PARAMETER;
                    break;
                } else if ((sel.index = impl->model->getCompartmentIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::INITIAL_COMPARTMENT;
                    break;
                } else if ((sel.index = impl->model->getMultiSpeciesReferenceIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::INITIAL_MULTI_SPECIES_REFERENCE;
                    break;
                } else if ((sel.index = impl->model->getStoichiometryIndex(sel.p1)) >= 0) {
                    sel.selectionType = SelectionRecord::INITIAL_STOICHIOMETRY;
                    break;
                } else if ((sel.index = impl->model->getStoichiometryIndex(sel.p1, sel.p2)) >= 0) {
                    sel.selectionType = SelectionRecord::INITIAL_STOICHIOMETRY;
                    break;
                }
                else {
                    throw Exception("Invalid id '" + sel.p1 + "' for initial amount");
                    break;
                }
            case SelectionRecord::INITIAL_STOICHIOMETRY:
                if (sel.p2.empty()) {
                    if ((sel.index = impl->model->getStoichiometryIndex(sel.p1)) < 0) {
                        throw Exception("The id '" + sel.p1 + "' is not the id of a stoichiometry (speciesReference).");
                    }
                    break;
                }
                else {
                    if (impl->model->getFloatingSpeciesIndex(sel.p1) >= 0) {
                        if (impl->model->getReactionIndex(sel.p2) >= 0) {
                            sel.index = impl->model->getStoichiometryIndex(sel.p1, sel.p2);
                            if (sel.index < 0) {
                                throw Exception("The species id '" + sel.p1 + "' and reaction id '" + sel.p2 + "' does not lead to a valid stoichiometry.");
                            }
                            break;
                        } else {
                            throw Exception("second argument to stoich '" + sel.p2 + "' is not a reaction id.");
                        }
                    } else {
                        throw Exception("first argument to stoich '" + sel.p1 + "' is not a floating species id.");
                    }
                }
            default:
                //rrLog(Logger::LOG_ERROR) << "A new SelectionRecord should not have this value: "
                //                         << sel.to_repr();
                throw Exception("Invalid selection '" + str + "' for selecting an element of this model.");
              break;
        }

        return sel;
    }

    bool compareNoCaseRR(const string& str1, const string& str2)
    {
#if defined(_WIN32)
        int res = stricmp(str1.c_str(), str2.c_str());
#else
        int res = strcasecmp(str1.c_str(), str2.c_str());
#endif
        return res == 0 ? true : false;
    }

    void RoadRunner::setSelections(const std::vector<std::string> &_selList) {
        impl->mSelectionList.clear();

        for (int i = 0; i < _selList.size(); ++i) {
            impl->mSelectionList.push_back(createSelection(_selList[i]));
        }

        //Even if there's a 'time' variable in the model, if the first variable is 'time', make it the TIME selection record anyway.
        if (impl->mSelectionList.size() && impl->mSelectionList[0].selectionType != SelectionRecord::TIME && compareNoCaseRR(impl->mSelectionList[0].p1, "time"))
        {
            impl->mSelectionList[0].selectionType = SelectionRecord::TIME;
        }

        std::vector<std::string> selstr = std::vector<std::string>(impl->mSelectionList.size());
        for (int i = 0; i < selstr.size(); ++i) {
            selstr[i] = impl->mSelectionList[i].to_string();
        }
        impl->simulationResult.setColNames(selstr.begin(), selstr.end());
    }

    void RoadRunner::setSelections(const std::vector<rr::SelectionRecord> &ss) {
        impl->mSelectionList = ss;
    }

    void RoadRunner::setSteadyStateSelections(const std::vector<std::string> &ss) {
        impl->mSteadyStateSelection.clear();

        for (int i = 0; i < ss.size(); ++i) {
            impl->mSteadyStateSelection.push_back(createSelection(ss[i]));
        }
        impl->loadOpt.loadFlags = impl->loadOpt.loadFlags | LoadSBMLOptions::NO_DEFAULT_STEADY_STATE_SELECTIONS;
    }

    void RoadRunner::setSteadyStateSelections(const std::vector<rr::SelectionRecord> &ss) {
        impl->mSteadyStateSelection = ss;
    }

//Compute the frequency response, startW, Number Of Decades, Number of Points, parameterName, variableName
    ls::Matrix<double> RoadRunner::getFrequencyResponse(double startFrequency,
                                                        int numberOfDecades, int numberOfPoints,
                                                        const std::string &parameterName,
                                                        const std::string &variableName,
                                                        bool useDB, bool useHz) {
        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }

        try {
            std::vector<std::string> reactionNames = getReactionIds();
            std::vector<std::string> speciesNames = getFloatingSpeciesIds();

            std::vector<int> rateRuleSlot = rateRuleSlotForFloatingSpecies(impl->model.get());
            std::vector<int> rrIndices = rateRuleSpeciesIndicesInOrder(rateRuleSlot);

            // Prepare the dv/dp array -- one entry per real reaction, plus
            // one per rate-rule pseudo-process (see the "extended process"
            // helpers above getFullJacobian).
            Matrix<std::complex<double>> dvdp(static_cast<unsigned int>(reactionNames.size() + rrIndices.size()), 1);

            if (steadyState() > 1E-2) {
                throw Exception("Unable to locate steady state during frequency response computation");
            }

            ComplexMatrix uelast(getUnscaledElasticityMatrix());

            // Fetch Nr/L directly from LibStructural and reconcile their
            // reaction/species ordering to roadrunner's own (reactionNames
            // and speciesNames, both already in roadrunner order above)
            // before converting to complex matrices.
            LibStructural *ls = getLibStruct();

            std::vector<std::string> nrRowLabels, nrColLabels;
            ls->getNrMatrixLabels(nrRowLabels, nrColLabels);
            ls::DoubleMatrix NrOrdered = importLibStructMatrix(*ls->getNrMatrix(), nrRowLabels, nrColLabels,
                                                                {}, reactionNames);

            std::vector<std::string> linkRowLabels, linkColLabels;
            ls->getLinkMatrixLabels(linkRowLabels, linkColLabels);
            ls::DoubleMatrix LinkMatrixOrdered = importLibStructMatrix(*ls->getLinkMatrix(), linkRowLabels,
                                                                        linkColLabels, speciesNames, {});

            // Give each rate-rule floating species its own row in Nr and
            // column in L -- see extendNrAndLinkForRateRuleSpecies's
            // comment for the full reasoning (same fix as
            // getUnscaledConcentrationControlCoefficientMatrix).
            extendNrAndLinkForRateRuleSpecies(NrOrdered, LinkMatrixOrdered, speciesNames, rateRuleSlot);

            ComplexMatrix Nr = NrOrdered;
            ComplexMatrix LinkMatrix = LinkMatrixOrdered;

            // Compute dv/dp
            for (int j = 0; j < reactionNames.size(); j++) {
                double val = getUnscaledParameterElasticity(reactionNames[j], parameterName);
                dvdp(j, 0) = std::complex<double>(val, 0.0);
                rrLog(lDebug) << "dv/dp: " << dvdp(j, 0);
            }
            // ... and the analogous d(rate rule's own flux)/d(parameter)
            // for each rate-rule pseudo-process, since there's no
            // reaction backing a rate rule to ask getReactionRates()/
            // getUnscaledParameterElasticity() about.
            for (size_t k = 0; k < rrIndices.size(); k++) {
                double val = differentiateRateOfChangeWrtParameter(
                        *this, rateRuleSlot[rrIndices[k]], parameterName, impl->roadRunnerOptions.diffStepSize);
                dvdp((int) reactionNames.size() + (int) k, 0) = std::complex<double>(val, 0.0);
                rrLog(lDebug) << "dv/dp: " << dvdp((int) reactionNames.size() + (int) k, 0);
            }

            // Compute the Jacobian first
            ComplexMatrix T1(Nr.RSize(), uelast.CSize());
            T1 = mult(Nr, uelast);
            rrLog(lInfo) << T1;

            ComplexMatrix Jac(Nr.RSize(), LinkMatrix.CSize());
            Jac = mult(T1, LinkMatrix);

            ComplexMatrix Id(Nr.RSize(), Nr.RSize());

            //Create Identity matrix
            for (int i = 0; i < Id.RSize(); i++) {
                Id(i, i) = std::complex<double>(1, 0);
            }

            ComplexMatrix T2(Nr.RSize(), LinkMatrix.CSize());   // Stores iwI - Jac  and (iwI - Jac)^-1
            ComplexMatrix T3(LinkMatrix.RSize(), 1);            // Stores (iwI - Jac)^-1 . Nr
            ComplexMatrix T4(Nr.RSize(), Nr.CSize());
            ComplexMatrix T5(LinkMatrix.RSize(), 1);
            ComplexMatrix Inv(Nr.RSize(), LinkMatrix.CSize());

            // resultArray stores frequency, gain and phase
            ls::Matrix<double> resultArray(numberOfPoints, 3);

            // Main loop, generate log spaced frequency numbers and compute the gain and phase at each frequency
            std::vector<double> w(logspace(startFrequency, numberOfDecades, numberOfPoints));

            for (int i = 0; i < numberOfPoints; i++) {
                std::complex<double> diagVal(0.0, w[i]);

                T1 = multDiag(Id, diagVal); // Compute iwI
                T2 = subtract(T1, Jac);     // Compute iwI - Jac //// Compute (iwI - Jac)^-1
                Inv = GetInverse(T2);
                T3 = mult(Inv, Nr);        // Compute (iwI - Jac)^-1 . Nr

                for (int j = 0; j < reactionNames.size(); j++) {
                    double realPart = getUnscaledParameterElasticity(reactionNames[j], parameterName);
                    dvdp(j, 0) = std::complex<double>(realPart, 0.0);
                }
                for (size_t k = 0; k < rrIndices.size(); k++) {
                    double realPart = differentiateRateOfChangeWrtParameter(
                            *this, rateRuleSlot[rrIndices[k]], parameterName, impl->roadRunnerOptions.diffStepSize);
                    dvdp((int) reactionNames.size() + (int) k, 0) = std::complex<double>(realPart, 0.0);
                }

                T4 = mult(T3, dvdp);    // Compute(iwI - Jac)^-1 . Nr . dvdp

                // Finally include the dependent set as well.
                T5 = mult(LinkMatrix, T4); // Compute L (iwI - Jac)^-1 . Nr . dvdp

                for (int j = 0; j < speciesNames.size(); j++) {
                    if (speciesNames[j] == variableName) {
                        double dw = abs(T5(j, 0));
                        if (useDB) {
                            dw = 20.0 * log10(dw);
                        }
                        resultArray(i, 1) = dw;
                        std::complex<double> val(T5(j, 0));

                        double phase = (180.0 / M_PI) * rr::phase(val) + getAdjustment(val);
                        resultArray(i, 2) = phase;
                        break;
                    }
                }
                if (useHz) {
                    // Store frequency, convert to Hz by dividing by 2Pi
                    resultArray[i][0] = w[i] / (2. * M_PI);
                } else {
                    // Store frequency, leave as rad/sec
                    resultArray[i][0] = w[i];
                }
            }
            return resultArray;
        }
        catch (const Exception &e) {
            throw Exception("Unexpected error in getFrequencyResponse(): " + e.Message());
        }
    }


    double
    RoadRunner::getUnscaledParameterElasticity(const std::string &reactionName, const std::string &parameterName) {
        int parameterIndex;

        if (!impl->model) {
            throw CoreException(gEmptyModelMessage);
        }
        try {
            int reactionIndex = impl->model->getReactionIndex(reactionName);

            if (reactionIndex == -1) {
                throw CoreException(
                        "Internal Error: unable to locate reaction name while computing unscaled elasticity");
            }

            // Look for the parameter name, check local parameters first, then global
            ParameterType parameterType;

            if (impl->model->getGlobalParameterIndex(parameterName) != -1) {
                parameterIndex = impl->model->getGlobalParameterIndex(parameterName);
                parameterType = ptGlobalParameter;
            } else if (impl->model->getBoundarySpeciesIndex(parameterName) != -1) {
                parameterIndex = impl->model->getBoundarySpeciesIndex(parameterName);
                parameterType = ptBoundaryParameter;
            } else if (impl->model->getConservedMoietyIndex(parameterName) != -1) {
                parameterIndex = impl->model->getConservedMoietyIndex(parameterName);
                parameterType = ptConservationParameter;
            } else {
                return 0.0;
            }

            double originalParameterValue = 0.0;
            double result = 0;
            switch (parameterType) {
                case ptGlobalParameter:
                    originalParameterValue = getGlobalParameterByIndex(parameterIndex);
                    break;
                case ptBoundaryParameter:
                    originalParameterValue = getBoundarySpeciesByIndex(parameterIndex);
                    break;
                case ptConservationParameter:
                    //originalParameterValue = impl->mModel->getC ;//model.ct[parameterIndex];
                    impl->model->getConservedMoietyValues(1, &parameterIndex, &result);
                    originalParameterValue = result;
                    break;
                default:
                    throw (Exception("This parameterType is not supported in getUnscaledParameterElasticity"));
            }

            double hstep = differentiationStepSize(originalParameterValue,
                                                   impl->roadRunnerOptions.diffStepSize);

            double f1, f2, fi, fi2, fd, fd2;
            impl->changeParameter(parameterType, reactionIndex, parameterIndex, originalParameterValue, hstep);
            impl->model->getReactionRates(1, &reactionIndex, &fi);

            impl->changeParameter(parameterType, reactionIndex, parameterIndex, originalParameterValue, 2.0 * hstep);
            impl->model->getReactionRates(1, &reactionIndex, &fi2);

            impl->changeParameter(parameterType, reactionIndex, parameterIndex, originalParameterValue, -hstep);
            impl->model->getReactionRates(1, &reactionIndex, &fd);

            impl->changeParameter(parameterType, reactionIndex, parameterIndex, originalParameterValue, -2.0 * hstep);
            impl->model->getReactionRates(1, &reactionIndex, &fd2);

            // Use instead the 5th order approximation double unscaledElasticity = (0.5/hstep)*(fi-fd);
            // The following separated lines avoid small amounts of roundoff error
            f1 = fd2 + 8.0 * fi;
            f2 = -(8.0 * fd + fi2);

            // What ever happens, make sure we restore the species level
            impl->changeParameter(parameterType, reactionIndex, parameterIndex, originalParameterValue, 0);
            return 1.0 / (12.0 * hstep) * (f1 + f2);
        }
        catch (const Exception &ex) {
            throw (Exception("Problem in getUnscaledParameterElasticity():" + ex.getMessage()));
        }
    }


    std::vector<double> logspace(const double &startW, const double &d2, const int &n) {
        double d1 = 0;
        std::vector<double> y(n);
        for (int i = 0; i <= n - 2; i++) {
            y[i] = i * (d2 - d1);
            y[i] = y[i] / (n - 1);
            y[i] = d1 + y[i];
            y[i] = pow(10, y[i]) * startW;
        }
        y[n - 1] = pow(10, d2) * startW;
        return y;
    }

    double phase(std::complex<double> &val) {
        if ((std::real(val) == 0.0) && (imag(val) == 0.0)) {
            return 0.0;
        } else {
            return atan2(imag(val), std::real(val));
        }
    }

//This function is used in roadrunners freq analysis code...
    double getAdjustment(std::complex<double> &z) {
        double adjustment;
        if (std::real(z) >= 0 && imag(z) >= 0) {
            adjustment = 0;
        } else if (std::real(z) >= 0 && imag(z) < 0) {
            adjustment = 360;
        } else if (std::real(z) < 0 && imag(z) >= 0) {
            adjustment = 0;
        } else {
            adjustment = 360;
        }
        return adjustment;
    }


/************************ Selection Ids Species Section ***********************/
/******************************************************************************/
/******************************************************************************/

    void RoadRunner::getIds(int types, std::list<std::string> &ids) {
        if (impl->model) {
            impl->model->getIds(types, ids);

            /**
         * types is -1 when SelectionRecord is set to ALL.
         */
            if (types & SelectionRecord::EIGENVALUE_REAL) {
                std::list<std::string> eigen;
                impl->model->getIds(SelectionRecord::FLOATING_AMOUNT, eigen);

                for (std::list<std::string>::const_iterator i =
                        eigen.begin(); i != eigen.end(); ++i) {
                    ids.push_back("eigen(" + *i + ")");
                    ids.push_back("eigenReal(" + *i + ")");
                    ids.push_back("eigenImag(" + *i + ")");
                }
            }
        }
    }

    std::vector<std::string> RoadRunner::getIndependentFloatingSpeciesIds() {
        return getLibStruct()->getIndependentSpecies();
    }

    std::vector<std::string> RoadRunner::getDependentFloatingSpeciesIds() {
        return getLibStruct()->getDependentSpecies();
    }

    int RoadRunner::getSupportedIdTypes() {
        int types = impl->model ? impl->model->getSupportedIdTypes() : 0;

        return types | SelectionRecord::ELASTICITY |
               SelectionRecord::UNSCALED_ELASTICITY |
               SelectionRecord::CONTROL |
               SelectionRecord::UNSCALED_CONTROL |
               SelectionRecord::EIGENVALUE_REAL;
    }

    std::vector<std::string> RoadRunner::getRateOfChangeIds() {
        std::list<std::string> rate_list, ind_spec_list;

        if (impl->model) {
            impl->model->getIds(SelectionRecord::RATE, rate_list);
            impl->model->getIds(SelectionRecord::FLOATING_AMOUNT_RATE, ind_spec_list);
        }

        std::vector<std::string> ret(rate_list.begin(), rate_list.end());
        for (auto isl = ind_spec_list.begin(); isl != ind_spec_list.end(); isl++)
        {
            bool found = false;
            for (auto rr = rate_list.begin(); rr != rate_list.end(); rr++)
            {
                if (*rr == *isl) {
                    found = true;
                }
            }
            if (!found)
            {
                ret.push_back(*isl);
            }
        }
        return ret;
    }

    std::vector<std::string> RoadRunner::getCompartmentIds() {
        std::list<std::string> list;

        if (impl->model) {
            impl->model->getIds(SelectionRecord::COMPARTMENT, list);
        }

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getGlobalParameterIds() {
        std::list<std::string> list;

        if (impl->model) {
            impl->model->getIds(SelectionRecord::GLOBAL_PARAMETER, list);
        }

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getBoundarySpeciesIds() {
        std::list<std::string> list;

        if (impl->model) {
            impl->model->getIds(SelectionRecord::BOUNDARY_AMOUNT, list);
        }

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getAssignmentRuleIds() {
        std::list<std::string> list;
        if (impl->model) {
            impl->model->getAssignmentRuleIds(list);
        }

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getRateRuleIds() {
        std::list<std::string> list;
        if (impl->model) {
            impl->model->getRateRuleIds(list);
        }

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getInitialAssignmentIds() {
        std::list<std::string> list;
        if (impl->model) {
            impl->model->getInitialAssignmentIds(list);
        }

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getBoundarySpeciesConcentrationIds() {
        std::list<std::string> list;

        if (impl->model) {
            impl->model->getIds(SelectionRecord::BOUNDARY_CONCENTRATION, list);
        }

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getConservedMoietyIds() {
        return createModelStringList(impl->model.get(), &ExecutableModel::getNumConservedMoieties,
                                     &ExecutableModel::getConservedMoietyId);
    }

    std::vector<std::string> RoadRunner::getFloatingSpeciesIds() {
        std::list<std::string> list;

        if (impl->model) {
            impl->model->getIds(SelectionRecord::FLOATING_AMOUNT, list);
        }

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getFloatingSpeciesConcentrationIds() {
        std::list<std::string> list;

        if (impl->model) {
            impl->model->getIds(SelectionRecord::FLOATING_CONCENTRATION, list);
        }

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getFloatingSpeciesInitialConditionIds() {
        std::list<std::string> list;

        if (impl->model) {
            impl->model->getIds(SelectionRecord::INITIAL_FLOATING_CONCENTRATION, list);
        }

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getFloatingSpeciesInitialConcentrationIds() {
        std::list<std::string> list;

        if (impl->model) {
            impl->model->getIds(SelectionRecord::INITIAL_FLOATING_CONCENTRATION, list);
        }

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getReactionIds() {
        std::list<std::string> list;

        if (impl->model) {
            impl->model->getIds(SelectionRecord::REACTION_RATE, list);
        }

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getEigenValueIds() {
        std::list<std::string> list;

        getIds(SelectionRecord::EIGENVALUE_REAL, list);

        return std::vector<std::string>(list.begin(), list.end());
    }

    std::vector<std::string> RoadRunner::getStoichiometryIds()
    {
      std::list<std::string> list;

      getIds(SelectionRecord::STOICHIOMETRY, list);

      return std::vector<std::string>(list.begin(), list.end());
    }


/************************ End Selection Ids Species Section *******************/
/******************************************************************************/
/******************************************************************************/

    RoadRunnerOptions &RoadRunner::getOptions() {
        return impl->roadRunnerOptions;
    }

    const ls::DoubleMatrix *RoadRunner::getSimulationData() const {
        return &impl->simulationResult;
    }

    void RoadRunner::applySimulateOptions() {
        get_self();

        if (self.simulateOpt.duration < 0 || self.simulateOpt.steps < 0) {
            throw std::invalid_argument("duration and steps must be non-negative");
        }

        // This one creates the list of what we will look at in the result
        // uses values (potentially) from simulate options.
        createTimeCourseSelectionList();
        self.simulateOpt.initialize();

        if (self.simulateOpt.reset_model) {
            reset(); // reset back to initial conditions
            self.simulateOpt.reset_model = false;
        }
    }


    static void metabolicControlCheck(ExecutableModel *model) {
        if (model->getNumEvents() > 0 && !Config::getBool(Config::ALLOW_EVENTS_IN_STEADY_STATE_CALCULATIONS)) {
            throw std::invalid_argument(
                    "The steady state cannot be calculated in a model with events, which this model has. To override set ALLOW_EVENTS_IN_STEADY_STATE_CALCULATIONS to True."
                    "To override, run 'roadrunner.Config.setValue(roadrunner.Config.ALLOW_EVENTS_IN_STEADY_STATE_CALCULATIONS, True)'.");
        }
    }

    void RoadRunner::saveState(std::string filename, char opt) {
        check_model();
        std::unique_ptr<std::stringstream> state(saveStateS(opt));
        std::ofstream of(filename, std::iostream::binary);
        of << state->rdbuf();
        of.close();
    }

    std::stringstream *RoadRunner::saveStateS(char opt) {
        check_model();
        switch (opt) {
            case 'b': {
                // binary mode
                // can be loaded later
                // released to the caller only on success, so nothing leaks if saving throws
                auto outPtr = std::make_unique<std::stringstream>(
                        std::iostream::binary | std::stringstream::out | std::stringstream::in);
                rr::saveBinary(*outPtr, fileMagicNumber);
                rr::saveBinary(*outPtr, dataVersionNumber);
                //Save all of roadrunner's data to the file
                rr::saveBinary(*outPtr, impl->mInstanceID);

                saveSelectionVector(*outPtr, impl->mSelectionList);

                rr::saveBinary(*outPtr, impl->loadOpt.version);
                rr::saveBinary(*outPtr, impl->loadOpt.size);
                rr::saveBinary(*outPtr, impl->loadOpt.modelGeneratorOpt);
                rr::saveBinary(*outPtr, impl->loadOpt.loadFlags);

                rr::saveBinary(*outPtr, impl->loadOpt.getKeys().size());

                for (std::string k: impl->loadOpt.getKeys()) {
                    rr::saveBinary(*outPtr, k);
                    rr::saveBinary(*outPtr, impl->loadOpt.getItem(k));
                }

                saveSelectionVector(*outPtr, impl->mSteadyStateSelection);

                rr::saveBinary(*outPtr, impl->simulationResult.getColNames());
                rr::saveBinary(*outPtr, impl->simulationResult.getRowNames());

                rr::saveBinary(*outPtr, impl->simulateOpt.reset_model);
                rr::saveBinary(*outPtr, impl->simulateOpt.structured_result);
                rr::saveBinary(*outPtr, impl->simulateOpt.copy_result);
                rr::saveBinary(*outPtr, impl->simulateOpt.steps);
                rr::saveBinary(*outPtr, impl->simulateOpt.start);
                rr::saveBinary(*outPtr, impl->simulateOpt.duration);
                rr::saveBinary(*outPtr, impl->simulateOpt.variables);
                rr::saveBinary(*outPtr, impl->simulateOpt.amounts);
                rr::saveBinary(*outPtr, impl->simulateOpt.concentrations);
                rr::saveBinary(*outPtr, impl->simulateOpt.times);

                //rr::saveBinary(out, impl->simulateOpt.getKeys().size());

                //for (std::string k : impl->simulateOpt.getKeys()) {
                //    rr::saveBinary(out, k);
                //    rr::saveBinary(out, impl->simulateOpt.getItem(k));
                //}

                rr::saveBinary(*outPtr, impl->roadRunnerOptions.flags);
                rr::saveBinary(*outPtr, impl->roadRunnerOptions.jacobianStepSize);
                rr::saveBinary(*outPtr, impl->roadRunnerOptions.diffStepSize);
                rr::saveBinary(*outPtr, impl->roadRunnerOptions.steadyStateThreshold);
                rr::saveBinary(*outPtr, impl->roadRunnerOptions.fluxThreshold);

                rr::saveBinary(*outPtr, impl->configurationXML);
                //Save the model (which saves the model data symbols and model resources)
                impl->model->saveState(*outPtr);

                rr::saveBinary(*outPtr, impl->integrator->getName());
                rr::saveBinary(*outPtr, static_cast<unsigned long>(impl->integrator->getNumParams()));
                for (std::string k: impl->integrator->getSettings()) {
                    rr::saveBinary(*outPtr, k);
                    rr::saveBinary(*outPtr, impl->integrator->getValue(k));
                }

                rr::saveBinary(*outPtr, impl->steady_state_solver->getName());
                rr::saveBinary(*outPtr, static_cast<unsigned long>(impl->steady_state_solver->getNumParams()));
                for (std::string k: impl->steady_state_solver->getSettings()) {
                    rr::saveBinary(*outPtr, k);
                    rr::saveBinary(*outPtr, impl->steady_state_solver->getValue(k));
                }


                rr::saveBinary(*outPtr, impl->sensitivity_solver->getName());
                rr::saveBinary(*outPtr, static_cast<unsigned long>(impl->sensitivity_solver->getNumParams()));
                for (std::string k: impl->sensitivity_solver->getSettings()) {
                    rr::saveBinary(*outPtr, k);
                    rr::saveBinary(*outPtr, impl->sensitivity_solver->getValue(k));
                }

                //Currently I save and reload the SBML that was used to create the model
                //It is not parsed however, unless a instance of LibStructural needs to be
                //created
                //It might also be possible to construct LibStructural without SBML, but I'm not familiar with it
                //If this implementation is too slow we can change that
                std::unique_ptr<char, decltype(&free)> sbmlToSave(impl->document->toSBML(), &free);
                rr::saveBinary(*outPtr, std::string(sbmlToSave.get()));

                return outPtr.release();
            }

            case 'r': {
                // human-readble mode
                // for user debugging
                // released to the caller only on success, so nothing leaks if saving throws
                auto outPtr = std::make_unique<std::stringstream>(
                        std::iostream::binary | std::stringstream::out | std::stringstream::in);
                //                if (!*outPtr) {
                //                    throw std::invalid_argument("Error opening file " + filename + ": " + std::string(strerror(errno)));
                //                }

                *outPtr << "mInstanceID: " << impl->mInstanceID << std::endl;
                *outPtr << "roadRunnerOptions: " << std::endl;
                *outPtr << "	flags: " << impl->roadRunnerOptions.flags << std::endl;
                *outPtr << "	jacobianStepSize: " << impl->roadRunnerOptions.jacobianStepSize << std::endl;
                *outPtr << "    diffStepSize: " << impl->roadRunnerOptions.diffStepSize << std::endl;
                *outPtr << "    steadyStateThreshold: " << impl->roadRunnerOptions.steadyStateThreshold << std::endl << std::endl;

                *outPtr << "loadOpt: " << std::endl;
                *outPtr << "	version: " << impl->loadOpt.version << std::endl;
                *outPtr << "	modelGeneratorOpt: " << impl->loadOpt.modelGeneratorOpt << std::endl;
                *outPtr << "	loadFlags: " << impl->loadOpt.loadFlags << std::endl;
                for (std::string k: impl->loadOpt.getKeys()) {
                    *outPtr << "	" << k << ": ";

                    switch (impl->loadOpt.getItem(k).type()) {
                        case Setting::BOOL:
                            *outPtr << impl->loadOpt.getItem(k).get<bool>();
                            break;
                        case Setting::CHAR:
                            *outPtr << impl->loadOpt.getItem(k).get<char>();
                            break;
                        case Setting::DOUBLE:
                            *outPtr << impl->loadOpt.getItem(k).get<double>();
                            break;
                        case Setting::FLOAT:
                            *outPtr << impl->loadOpt.getItem(k).get<float>();
                            break;
                        case Setting::INT32:
                            *outPtr << impl->loadOpt.getItem(k).get<std::int32_t>();
                            break;
                        case Setting::INT64:
                            *outPtr << impl->loadOpt.getItem(k).get<std::int64_t>();
                            break;
                        case Setting::STRING:
                            *outPtr << impl->loadOpt.getItem(k).get<std::string>();
                            break;
                        case Setting::UCHAR:
                            *outPtr << impl->loadOpt.getItem(k).get<unsigned char>();
                            break;
                        case Setting::UINT32:
                            *outPtr << impl->loadOpt.getItem(k).get<unsigned int>();
                            break;
                        case Setting::UINT64:
                            *outPtr << impl->loadOpt.getItem(k).get<std::uint64_t>();
                            break;
                        default:
                            break;
                    }
                    *outPtr << std::endl;
                }
                *outPtr << std::endl;

                *outPtr << "simulateOpt: " << std::endl;
                *outPtr << impl->simulateOpt.toString() << std::endl << std::endl;

                *outPtr << "mSelectionList: " << std::endl;
                for (SelectionRecord sr: impl->mSelectionList) {
                    *outPtr << sr.to_string() << std::endl;
                }
                *outPtr << std::endl;

                *outPtr << "mSteadyStateSelection: " << std::endl;
                for (SelectionRecord sr: impl->mSteadyStateSelection) {
                    *outPtr << sr.to_string() << std::endl;
                }
                *outPtr << std::endl;

                *outPtr << impl->integrator->toString();
                *outPtr << std::endl;
                *outPtr << impl->steady_state_solver->toString();
                *outPtr << std::endl;

                *outPtr << "simulationResult: " << std::endl;
                *outPtr << impl->simulationResult;
                *outPtr << std::endl;

                *outPtr << std::dec << impl->model.get();

                //*outPtr << "configurationXML" << impl->configurationXML << std::endl;
                //*outPtr << impl->currentSBML;
                return outPtr.release();

            }
            default:
                throw std::invalid_argument("Invalid option for saveState(), 'b' or 'r' expected");
                break;
        }
        return {};
    }

    void RoadRunner::saveSelectionVector(std::ostream &out, std::vector<SelectionRecord> &v) {
        rr::saveBinary(out, v.size());
        for (SelectionRecord sr: v) {
            rr::saveBinary(out, sr.index);
            rr::saveBinary(out, sr.p1);
            rr::saveBinary(out, sr.p2);
            rr::saveBinary(out, sr.selectionType);
        }
    }

    void RoadRunner::loadState(const std::string &filename) {
        if (!std::filesystem::exists(filename)) {
            std::string err = "Input argument filename doesn't exist: " + filename;
            rrLogDebug << err;
            throw std::invalid_argument(err);
        }
        std::ifstream ifs(filename, std::ios::binary);
        auto ss = std::make_unique<std::stringstream>(
                std::iostream::binary |
                std::stringstream::out |
                std::stringstream::in);
        *ss << ifs.rdbuf();
        loadStateS(ss.release());  // loadStateS takes ownership
    }

    void RoadRunner::loadStateS(std::stringstream *inPtr) {
        rrLog(Logger::LOG_DEBUG) << __FUNC__;
        // loadStateS takes ownership of the stream: it is released on every
        // path out of this function, including when loading throws.
        std::unique_ptr<std::stringstream> owner(inPtr);
        std::stringstream *in = owner.get();
        int inMagicNumber;
        rr::loadBinary(*in, inMagicNumber);
        std::string x = in->str();
        if (inMagicNumber != fileMagicNumber) {
            throw std::invalid_argument(
                    "The state has the wrong magic number. Are you sure it is a roadrunner save state?");
        }

        int inVersionNumber;
        rr::loadBinary(*in, inVersionNumber);
        rrLogDebug << "inVersionNumber:" << inVersionNumber;
        if (inVersionNumber < dataVersionNumber) {
            throw std::invalid_argument(
                    "The file state was saved with a previous version of roadrunner");
        }
        if (inVersionNumber > dataVersionNumber) {
            throw std::invalid_argument(
                    "The file state was saved with a version of roadrunner more recent than this executable.");
        }
        //load roadrunner's data in the same order saveState saves it in
        int oldInstanceID;
        rr::loadBinary(*in, oldInstanceID); //Keep our current one; it's supposed to be unique.

        loadSelectionVector(*in, impl->mSelectionList);

        rr::loadBinary(*in, impl->loadOpt.version);
        rr::loadBinary(*in, impl->loadOpt.size);
        rr::loadBinary(*in, impl->loadOpt.modelGeneratorOpt);
        rr::loadBinary(*in, impl->loadOpt.loadFlags);

        size_t loadOptSize;
        rr::loadBinary(*in, loadOptSize);

        for (int i = 0; i < loadOptSize; i++) {
            std::string k;
            rr::loadBinary(*in, k);
            rr::Setting v;
            rr::loadBinary(*in, v);
            impl->loadOpt.setItem(k, v);
        }
        loadSelectionVector(*in, impl->mSteadyStateSelection);
        std::vector<std::string> colNames;
        rr::loadBinary(*in, colNames);
        impl->simulationResult.setColNames(colNames.begin(), colNames.end());
        std::vector<std::string> rowNames;
        rr::loadBinary(*in, rowNames);
        impl->simulationResult.setRowNames(rowNames.begin(), rowNames.end());
        rr::loadBinary(*in, impl->simulateOpt.reset_model);
        rr::loadBinary(*in, impl->simulateOpt.structured_result);
        rr::loadBinary(*in, impl->simulateOpt.copy_result);
        rr::loadBinary(*in, impl->simulateOpt.steps);
        rr::loadBinary(*in, impl->simulateOpt.start);
        rr::loadBinary(*in, impl->simulateOpt.duration);
        rr::loadBinary(*in, impl->simulateOpt.variables);
        rr::loadBinary(*in, impl->simulateOpt.amounts);
        rr::loadBinary(*in, impl->simulateOpt.concentrations);
        rr::loadBinary(*in, impl->simulateOpt.times);

        //size_t simulateOptSize;
        //rr::loadBinary(*in, simulateOptSize);
        //for (int i = 0; i < simulateOptSize; i++) {
        //    std::string k;
        //    rr::loadBinary(*in, k);
        //    rr::Setting v;
        //    rr::loadBinary(*in, v);
        //    impl->simulateOpt.setItem(k, v);
        //}
        rr::loadBinary(*in, impl->roadRunnerOptions.flags);
        rr::loadBinary(*in, impl->roadRunnerOptions.jacobianStepSize);
        rr::loadBinary(*in, impl->roadRunnerOptions.diffStepSize);
        rr::loadBinary(*in, impl->roadRunnerOptions.steadyStateThreshold);
        rr::loadBinary(*in, impl->roadRunnerOptions.fluxThreshold);

        rr::loadBinary(*in, impl->configurationXML);
        //Create a new model from the stream
        //impl->model = new rrllvm::LLVMExecutableModel(*in, impl->loadOpt.modelGeneratorOpt);
        impl->model.reset(ExecutableModelFactory::createModel(*in, impl->loadOpt.modelGeneratorOpt));

        impl->syncAllSolversWithModel(impl->model.get());
        if (impl->mLS)
            delete impl->mLS;

        std::string integratorName;
        rr::loadBinary(*in, integratorName);
        setIntegrator(integratorName);
        unsigned long integratorNumParams;
        rr::loadBinary(*in, integratorNumParams);
        for (int i = 0; i < integratorNumParams; i++) {
            std::string k;
            rr::loadBinary(*in, k);
            rr::Setting v;
            rr::loadBinary(*in, v);
            if (k != "maximum_adams_order")
                impl->integrator->setValue(k, v);
        }

        std::string steadyStateSolverName;
        rr::loadBinary(*in, steadyStateSolverName);
        setSteadyStateSolver(steadyStateSolverName);
        unsigned long solverNumParams;
        rr::loadBinary(*in, solverNumParams);
        for (int i = 0; i < solverNumParams; i++) {
            std::string k;
            rr::loadBinary(*in, k);
            rr::Setting v;
            rr::loadBinary(*in, v);
            impl->steady_state_solver->setValue(k, v);
        }


        std::string sensitivitySolverName;
        rr::loadBinary(*in, sensitivitySolverName);
        setSensitivitySolver(sensitivitySolverName);
        unsigned long sensSolverNumParams;
        rr::loadBinary(*in, sensSolverNumParams);
        for (int i = 0; i < sensSolverNumParams; i++) {
            std::string k;
            rr::loadBinary(*in, k);
            rr::Setting v;
            rr::loadBinary(*in, v);
            impl->sensitivity_solver->setValue(k, v);
        }

        //Currently the SBML is saved with the binary data, see saveState above
        std::string savedSBML;
        rr::loadBinary(*in, savedSBML);
        libsbml::SBMLReader reader;
        libsbml::SBMLDocument *savedDocument = reader.readSBMLFromString(savedSBML);
        ensureModelInDocument(savedDocument);
        impl->document.reset(savedDocument);

        //Restart the integrator and reset the model time
        impl->integrator->restart(impl->model->getTime());
        reset(SelectionRecord::TIME);
    }

    void RoadRunner::loadSelectionVector(std::istream &in, std::vector<SelectionRecord> &v) {
        size_t vsize;
        rr::loadBinary(in, vsize);
        v.clear();
        for (int i = 0; i < vsize; i++) {
            SelectionRecord sr;
            rr::loadBinary(in, sr.index);
            rr::loadBinary(in, sr.p1);
            rr::loadBinary(in, sr.p2);
            rr::loadBinary(in, sr.selectionType);
            v.push_back(sr);
        }
    }

    ls::DoubleMatrix RoadRunner::getSubStoichiometryMatrix(bool reactants, bool products, bool boundary)
    {
        check_model();
        get_self();

        int nspecies = getNumberOfFloatingSpecies();
        if (boundary) {
            nspecies += getNumberOfBoundarySpecies();
        }
        int nrxns = getNumberOfReactions();

        vector<string> spec_ids = getFloatingSpeciesIds();
        if (boundary) {
            vector<string> boundary_ids = getBoundarySpeciesIds();
            spec_ids.insert(spec_ids.end(), boundary_ids.begin(), boundary_ids.end());
        }

        vector<string> rxn_ids = getReactionIds();

        ls::DoubleMatrix m(nspecies, nrxns);
        m.setColNames(rxn_ids);
        m.setRowNames(spec_ids);

        libsbml::SBMLReader reader;
        libsbml::SBMLDocument* doc = getCurrentSBMLDocument();
        libsbml::Model* model = doc->getModel();

        set<std::pair<string, string> > nonStandardStoichs;
        for (int rxn = 0; rxn < nrxns; ++rxn) {
            libsbml::Reaction* r = model->getReaction(rxn_ids[rxn]);
            assert(r);
            if (reactants) {
                for (int k = 0; k < r->getNumReactants(); ++k) {
                    libsbml::SpeciesReference* sr = r->getReactant(k);
                    string species = sr->getSpecies();
                    assert(sr);
                    if (sr->isSetStoichiometry()) {
                        double stoich = sr->getStoichiometry();
                        for (int spec = 0; spec < nspecies; spec++) {
                            if (species == spec_ids[spec]) {
                                m(spec, rxn) += -stoich;
                            }
                        }
                    }
                    else {
                        nonStandardStoichs.insert(make_pair(species, rxn_ids[rxn]));
                    }
                }
            }
            if (products) {
                for (int k = 0; k < r->getNumProducts(); ++k) {
                    libsbml::SpeciesReference* sr = r->getProduct(k);
                    string species = sr->getSpecies();
                    assert(sr);
                    if (sr->isSetStoichiometry()) {
                        double stoich = sr->getStoichiometry();
                        for (int spec = 0; spec < nspecies; spec++) {
                            if (species == spec_ids[spec]) {
                                m(spec, rxn) += stoich;
                            }
                        }
                    }
                    else {
                        nonStandardStoichs.insert(make_pair(species, rxn_ids[rxn]));
                    }
                }
            }
        }

        for (auto nss = nonStandardStoichs.begin(); nss != nonStandardStoichs.end(); nss++) {
            SelectionRecord stoich("stoich(" + nss->first + ", " + nss->second+ ")");
            try {
                double stoichval = getValue(stoich);
                size_t specindex = find(spec_ids.begin(), spec_ids.end(), nss->first) - spec_ids.begin();
                size_t rxnindex = find(rxn_ids.begin(), rxn_ids.end(), nss->first) - rxn_ids.begin();
                if (stoichval < 0 && reactants) {
                    m(specindex, rxnindex) = stoichval;
                }
                else if (stoichval > 0 && products) {
                    m(specindex, rxnindex) = stoichval;
                }
                else {
                    //It's zero, and needs to be set to that.
                    m(specindex, rxnindex) = stoichval;
                }
            }
            catch (const std::exception& e) {
                //Can happen (I think) with underdetermined models that won't simulate.
                continue;
            }
        }

        delete doc;

        return m;
    }


    void RoadRunner::addSpeciesConcentration(const std::string &sid, const std::string &compartment,
                                             double initConcentration, bool hasOnlySubstanceUnits,
                                             bool boundaryCondition, const std::string &substanceUnits,
                                             bool forceRegenerate) {
        checkID("addSpeciesConcentration", sid);

        libsbml::Model *model = impl->document->getModel();

        if (forceRegenerate && model->getCompartment(compartment) == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::addaddSpeciesConcentrationSpecies failed, no compartment " + compartment +
                    " existed in the model");
        }

        rrLog (Logger::LOG_DEBUG) << "Adding species " << sid << " in compartment " << compartment << "..."
                                  << std::endl;
        libsbml::Species *newSpecies = impl->document->getModel()->createSpecies();

        int ret = newSpecies->setId(sid);
        if (ret != libsbml::LIBSBML_OPERATION_SUCCESS) {
            newSpecies->removeFromParentAndDelete();
            throw std::invalid_argument(
                    "Roadrunner::addSpeciesConcentration failed: invalid species id '" + sid + "'.");
        }
        newSpecies->setCompartment(compartment);

        // if InitialAssignment is set for the species, then initialAmount will be ignored, but set it anyway.

        newSpecies->setInitialConcentration(initConcentration);
        newSpecies->setHasOnlySubstanceUnits(hasOnlySubstanceUnits);
        newSpecies->setBoundaryCondition(boundaryCondition);

        bool validUnit = false;
        if (!substanceUnits.empty()) {
            if (model->getUnitDefinition(substanceUnits) != NULL)
                validUnit = true;
            else {
                validUnit = libsbml::UnitKind_forName(substanceUnits.c_str()) != libsbml::UNIT_KIND_INVALID;
            }
        }

        if (validUnit) {
            newSpecies->setSubstanceUnits(substanceUnits);
        }

        newSpecies->setConstant(false);

        regenerateModel(forceRegenerate);
    }

    void RoadRunner::addSpeciesAmount(const std::string &sid, const std::string &compartment, double initAmount,
                                      bool hasOnlySubstanceUnits, bool boundaryCondition,
                                      const std::string &substanceUnits, bool forceRegenerate) {
        checkID("addSpeciesAmount", sid);
        checkID("addSpeciesAmount", sid);

        libsbml::Model *model = impl->document->getModel();

        if (forceRegenerate && model->getCompartment(compartment) == NULL) {
            throw std::invalid_argument("Roadrunner::addSpaddSpeciesAmountecies failed, no compartment " + compartment +
                                        " existed in the model");
        }

        rrLog(Logger::LOG_DEBUG) << "Adding species " << sid << " in compartment " << compartment << "..." << std::endl;
        libsbml::Species *newSpecies = impl->document->getModel()->createSpecies();

        int ret = newSpecies->setId(sid);
        if (ret != libsbml::LIBSBML_OPERATION_SUCCESS) {
            newSpecies->removeFromParentAndDelete();
            throw std::invalid_argument("Roadrunner::addSpeciesAmount failed: invalid species id '" + sid + "'.");
        }
        newSpecies->setCompartment(compartment);

        // if InitialAssignment is set for the species, then initialAmount will be ignored, but set it anyway.

        newSpecies->setInitialAmount(initAmount);
        newSpecies->setHasOnlySubstanceUnits(hasOnlySubstanceUnits);
        newSpecies->setBoundaryCondition(boundaryCondition);

        bool validUnit = false;
        if (!substanceUnits.empty()) {
            if (model->getUnitDefinition(substanceUnits) != NULL)
                validUnit = true;
            else {
                validUnit = libsbml::UnitKind_forName(substanceUnits.c_str()) != libsbml::UNIT_KIND_INVALID;
            }
        }

        if (validUnit) {
            newSpecies->setSubstanceUnits(substanceUnits);
        }

        newSpecies->setConstant(false);

        regenerateModel(forceRegenerate);
    }

    void RoadRunner::removeSpecies(const std::string &sid, bool forceRegenerate) {

        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        Species *s = sbmlModel->removeSpecies(sid);
        if (s == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::removeSpecies failed, no species with ID " + sid + " existed in the model");
        }

        rrLog(Logger::LOG_DEBUG) << "Removing species " << sid << "..." << std::endl;


        // delete all related reactions as well
        int index = 0;
        int numReaction = sbmlModel->getNumReactions();

        // TODO: will deleting one reaction interrupt with the order?
        // currently we are assuming that the order will keep the same
        for (uint i = 0; i < numReaction; i++) {
            Reaction *reaction = sbmlModel->getReaction(index);
            Reaction *toDelete = nullptr;

            const ListOfSpeciesReferences *reactants = reaction->getListOfReactants();
            for (uint j = 0; j < reactants->size(); j++) {

                if (reactants->get(j)->getSpecies() == sid) {
                    toDelete = sbmlModel->removeReaction(index);
                    break;
                }
            }

            if (toDelete != nullptr) {
                delete toDelete;
                // no need to check anymore
                continue;
            }

            const libsbml::ListOfSpeciesReferences *products = reaction->getListOfProducts();
            for (uint j = 0; j < products->size(); j++) {
                if (products->get(j)->getSpecies() == sid) {
                    toDelete = sbmlModel->removeReaction(index);
                    break;
                }
            }

            if (toDelete != nullptr) {
                delete toDelete;
                // no need to check anymore
                continue;
            }

            const libsbml::ListOfSpeciesReferences *modifiers = reaction->getListOfModifiers();
            for (uint j = 0; j < modifiers->size(); j++) {
                if (modifiers->get(j)->getSpecies() == sid) {
                    toDelete = sbmlModel->removeReaction(index);
                    break;
                }
            }

            if (toDelete != nullptr) {
                delete toDelete;
                // no need to check anymore
                continue;
            }

            // this reaction is not related to the deleted species
            index++;
        }

        removeVariable(sid);
        delete s;
        regenerateModel(forceRegenerate);
    }


    void RoadRunner::setBoundary(const std::string &sid, bool boundaryCondition, bool forceRegenerate) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        Species *species = sbmlModel->getSpecies(sid);

        if (species == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::setBoundarySpecies failed, no species with ID " + sid + " existed in the model");
        }

        rrLog(Logger::LOG_DEBUG) << "Setting boundary condition for species " << sid << "..." << std::endl;
        species->setBoundaryCondition(boundaryCondition);

        regenerateModel(forceRegenerate);
    }

    bool RoadRunner::getBoundary(const std::string &sid) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        Species *species = sbmlModel->getSpecies(sid);

        if (species == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::getBoundary failed, no species with ID " + sid + " existed in the model");
        }

        return species->getBoundaryCondition();
    }

    void
    RoadRunner::setHasOnlySubstanceUnits(const std::string &sid, bool hasOnlySubstanceUnits, bool forceRegenerate) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        Species *species = sbmlModel->getSpecies(sid);

        if (species == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::setHasOnlySubstanceUnits failed, no species with ID " + sid + " existed in the model");
        }

        rrLog(Logger::LOG_DEBUG) << "Setting hasOnlySubstanceUnits attribute for species " << sid << "..." << std::endl;
        species->setHasOnlySubstanceUnits(hasOnlySubstanceUnits);

        regenerateModel(forceRegenerate);
    }

    bool RoadRunner::getHasOnlySubstanceUnits(const std::string &sid) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        Species *species = sbmlModel->getSpecies(sid);

        if (species == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::getHasOnlySubstanceUnits failed, no species with ID " + sid + " existed in the model");
        }

        return species->getHasOnlySubstanceUnits();
    }


    void RoadRunner::setInitAmount(const std::string& sid, double initAmount) {
        //Error check:
        using namespace libsbml;
        Model* sbmlModel = impl->document->getModel();
        Species* species = sbmlModel->getSpecies(sid);
        if (species == NULL) {
            throw std::invalid_argument(
                "RoadRunner::setInitAmount failed, no species with ID " + sid + " existed in the model");
        }

        return setInitValue(sid, initAmount);
    }

    void RoadRunner::setInitConcentration(const std::string &sid, double initConcentration) {
        //Error check:
        using namespace libsbml;
        Model* sbmlModel = impl->document->getModel();
        Species* species = sbmlModel->getSpecies(sid);
        if (species == NULL) {
            throw std::invalid_argument(
                    "RoadRunner::setInitConcentration failed, no species with ID " + sid + " existed in the model");
        }

        return setInitValue("[" + sid + "]", initConcentration);
    }

    void RoadRunner::setInitValue(std::string sid, double initValue) {
        using namespace libsbml;
        Model* sbmlModel = impl->document->getModel();

        bool isConcentration = false;
        string origId = sid;

        if (sid[0] == '[' && sid[sid.size() - 1] == ']') {
            sid = sid.substr(1, sid.size() - 2);
            isConcentration = true;
        }

        //Set the SBML value, and then remove the initial assignment, if any.  Must be this order, because otherwise removing the initial assignment might leave the element with no value.  The model is regenerated once below, so that the subsequent 'setValue' works.
        setSBMLValue(sbmlModel, sid, initValue, isConcentration);
        removeInitialAssignment(sid, false, false, false);

        regenerateModel(true);
        impl->model->setValue("init(" + origId + ")", initValue);
        reset(
            SelectionRecord::TIME |
            SelectionRecord::RATE |
            SelectionRecord::FLOATING |
            SelectionRecord::BOUNDARY |
            SelectionRecord::COMPARTMENT |
            SelectionRecord::GLOBAL_PARAMETER |
            SelectionRecord::STOICHIOMETRY);
    }

    void RoadRunner::setInitStoichiometryValue(const std::string& speciesId, const std::string& reactionId, double initValue) {
        using namespace libsbml;
        Model* sbmlModel = impl->document->getModel();

        Reaction* reaction = sbmlModel->getReaction(reactionId);
        if (reaction == NULL) {
            throw std::invalid_argument("Unable to find reaction with id '" + reactionId + "'");
        }

        SpeciesReference* target = NULL;
        bool isReactant = false;
        for (unsigned int i = 0; i < reaction->getNumReactants(); i++) {
            SpeciesReference* r = reaction->getReactant(i);
            if (r->getSpecies() == speciesId) {
                if (target != NULL) {
                    throw std::invalid_argument("Species '" + speciesId + "' appears more than once in reaction '"
                        + reactionId + "'; unable to set its initial stoichiometry unambiguously.");
                }
                target = r;
                isReactant = true;
            }
        }
        for (unsigned int i = 0; i < reaction->getNumProducts(); i++) {
            SpeciesReference* p = reaction->getProduct(i);
            if (p->getSpecies() == speciesId) {
                if (target != NULL) {
                    throw std::invalid_argument("Species '" + speciesId + "' appears more than once in reaction '"
                        + reactionId + "'; unable to set its initial stoichiometry unambiguously.");
                }
                target = p;
                isReactant = false;
            }
        }
        if (target == NULL) {
            throw std::invalid_argument("Species '" + speciesId + "' is not a reactant or product of reaction '" + reactionId + "'");
        }

        // initValue is the desired stoichiometry-matrix cell value; the raw
        // SBML attribute is negated for a reactant relative to that (see
        // createStoichiometryNode), so undo that here before writing it.
        target->setStoichiometry(isReactant ? -initValue : initValue);

        regenerateModel(true);
        reset(
            SelectionRecord::TIME |
            SelectionRecord::RATE |
            SelectionRecord::FLOATING |
            SelectionRecord::BOUNDARY |
            SelectionRecord::COMPARTMENT |
            SelectionRecord::GLOBAL_PARAMETER |
            SelectionRecord::STOICHIOMETRY);
    }

    void RoadRunner::setConstant(const std::string& sid, bool constant, bool forceRegenerate) {
        using namespace libsbml;
        SBase *element = impl->document->getModel()->getElementBySId(sid);

        if (element == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::setConstant failed, no species/ parameter/ compartment/ species reference with ID " +
                    sid + " existed in the model");
        }

        switch (element->getTypeCode()) {
            case SBML_SPECIES:
                rrLog(Logger::LOG_DEBUG) << "Setting constant attribute for species " << sid << "..." << std::endl;
                static_cast<Species *>(element)->setConstant(constant);
                break;
            case SBML_PARAMETER:
                rrLog(Logger::LOG_DEBUG) << "Setting constant attribute for parameter " << sid << "..." << std::endl;
                static_cast<Parameter *>(element)->setConstant(constant);
                break;
            case SBML_COMPARTMENT:
                rrLog(Logger::LOG_DEBUG) << "Setting constant attribute for compartment " << sid << "..." << std::endl;
                static_cast<Compartment *>(element)->setConstant(constant);
                break;
            case SBML_SPECIES_REFERENCE:
                rrLog(Logger::LOG_DEBUG) << "Setting constant attribute for species reference " << sid << "..." << std::endl;
                static_cast<SpeciesReference *>(element)->setConstant(constant);
                break;
            default:
                throw std::invalid_argument(
                        "Roadrunner::setConstant failed, " + sid +
                        " is not a species, parameter, compartment, or species reference");
        }

        regenerateModel(forceRegenerate);
    }

    bool RoadRunner::getConstant(const std::string &sid) {
        using namespace libsbml;
        SBase *element = impl->document->getModel()->getElementBySId(sid);

        if (element != NULL) {
            switch (element->getTypeCode()) {
                case SBML_SPECIES:
                    return static_cast<Species *>(element)->getConstant();
                case SBML_PARAMETER:
                    return static_cast<Parameter *>(element)->getConstant();
                case SBML_COMPARTMENT:
                    return static_cast<Compartment *>(element)->getConstant();
                case SBML_SPECIES_REFERENCE:
                    return static_cast<SpeciesReference *>(element)->getConstant();
                default:
                    break;
            }
        }

        throw std::invalid_argument(
                "Roadrunner::getConstant failed, no species/ parameter/ compartment/ species reference with ID " + sid +
                " exists in the model");
    }


    void RoadRunner::addReaction(const std::string &sbmlRep, bool forceRegenerate) {

        rrLog(Logger::LOG_DEBUG) << "Adding new reaction ..." << std::endl;
        libsbml::Reaction *newReaction = impl->document->getModel()->createReaction();
        //libsbml's use of the expat parser requires you to declare the XML at the beginning of any string.
        string input = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n" + sbmlRep;
        libsbml::XMLInputStream stream(input.c_str(), false);
        newReaction->read(stream);
        // TODO: ERROR HANDLING

        regenerateModel(forceRegenerate);
    }

    void RoadRunner::addReaction(const std::string &rid, std::vector<std::string> reactants,
                                 std::vector<std::string> products, const std::string &kineticLaw,
                                 bool forceRegenerate) {

        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();

        checkID("addReaction", rid);

        rrLog(Logger::LOG_DEBUG) << "Adding reaction " << rid << "..." << std::endl;
        Reaction *newReaction = sbmlModel->createReaction();

        int ret = newReaction->setId(rid);
        if (ret != libsbml::LIBSBML_OPERATION_SUCCESS) {
            newReaction->removeFromParentAndDelete();
            throw std::invalid_argument("Roadrunner::addReaction failed: invalid reaction id '" + rid + "'.");
        }

        // no need to check reactants.size() + products.size() > 0
        for (int i = 0; i < reactants.size(); i++) {
            double stoichiometry = 1;
            char *sid = NULL;
            parseSpecies(reactants[i], &stoichiometry, &sid);
            if (sid == NULL) {
                throw std::invalid_argument(
                        "Roadrunner::addReaction failed, invalid stoichiomety value and species ID " + reactants[0]);
            }
            if (forceRegenerate && sbmlModel->getSpecies(sid) == NULL) {
                throw std::invalid_argument(
                        "Roadrunner::addReaction failed, no species with ID " + reactants[i] + " existed in the model");
            }
            SpeciesReference sr(newReaction->getSBMLNamespaces());
            sr.setStoichiometry(stoichiometry);
            sr.setConstant(true);
            sr.setSpecies(sid);
            newReaction->addReactant(&sr);
        }

        for (int i = 0; i < products.size(); i++) {
            char *sid = 0;
            double stoichiometry = 1;
            parseSpecies(products[i], &stoichiometry, &sid);
            if (sid == NULL) {
                throw std::invalid_argument(
                        "Roadrunner::addReaction failed, invalid stoichiomety value and species ID " + products[i]);
            }
            if (forceRegenerate && sbmlModel->getSpecies(sid) == NULL) {
                throw std::invalid_argument(
                        "Roadrunner::addReaction failed, no species with ID " + products[i] + " existed in the model");
            }
            SpeciesReference sr(newReaction->getSBMLNamespaces());
            sr.setStoichiometry(stoichiometry);
            sr.setConstant(true);
            sr.setSpecies(sid);
            newReaction->addProduct(&sr);
        }

        // illegal formulas will be caught during the regeneration
        ASTNode *mathRoot = SBML_parseL3Formula(kineticLaw.c_str());
        KineticLaw *kLaw = newReaction->createKineticLaw();
        kLaw->setMath(mathRoot);
        delete mathRoot;

        std::vector<std::string> kLawSpeciesIds;
        getSpeciesIdsFromAST(kLaw->getMath(), kLawSpeciesIds);
        for (std::string s: kLawSpeciesIds) {
            if (std::find(products.begin(), products.end(), s) == products.end()
                && std::find(reactants.begin(), reactants.end(), s) == reactants.end()) {
                newReaction->addModifier(sbmlModel->getSpecies(s));
            }
        }


        // set required attributes to default
        newReaction->setReversible(false);
        newReaction->setFast(false);

        regenerateModel(forceRegenerate);
    }


    void RoadRunner::removeReaction(const std::string &rid, bool deleteUnusedParameters, bool forceRegenerate) {
        using namespace libsbml;
        libsbml::Reaction *toDelete = impl->document->getModel()->removeReaction(rid);
        if (toDelete == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::removeReaction failed, no reaction with ID " + rid + " existed in the model");
        }
        rrLog(Logger::LOG_DEBUG) << "Removing reaction " << rid << "..." << std::endl;
        if (deleteUnusedParameters) {
            std::set<std::string> toCheck;
            getAllVariables(toDelete->getKineticLaw()->getMath(), toCheck);
            for (uint j = 0; j < toDelete->getNumReactants(); j++) {
                SpeciesReference *reactant = toDelete->getReactant(j);
                if (reactant->isSetId()) {
                    toCheck.insert(reactant->getId());
                }
                // only Level 2 support StoichiometryMath
                if (reactant->getStoichiometryMath() != NULL) {
                    getAllVariables(reactant->getStoichiometryMath()->getMath(), toCheck);
                }
            }

            for (uint j = 0; j < toDelete->getNumProducts(); j++) {
                SpeciesReference *product = toDelete->getProduct(j);
                if (product->isSetId()) {
                    toCheck.insert(product->getId());
                }
                if (product->getStoichiometryMath() != NULL) {
                    getAllVariables(product->getStoichiometryMath()->getMath(), toCheck);
                }
            }
            for (std::string sid: toCheck) {
                if (impl->document->getModel()->getParameter(sid) != NULL) {
                    if (!isParameterUsed(sid)) {
                        removeParameter(sid, false);
                    }
                }
            }
        }
        delete toDelete;
        regenerateModel(forceRegenerate);
    }

    bool RoadRunner::isParameterUsed(const std::string &sid) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        int num = sbmlModel->getNumReactions();
        //Check if this parameter occurs in a reaction
        for (uint i = 0; i < num; i++) {
            Reaction *reaction = sbmlModel->getReaction(i);
            if (impl->document->getLevel() == 2) {
                // only Level 2 support StoichiometryMath
                const ListOfSpeciesReferences *reactants = reaction->getListOfReactants();
                for (uint j = 0; j < reactants->size(); j++) {
                    // TODO: better way to cast?
                    SpeciesReference *reactant = (SpeciesReference *) reactants->get(j);
                    if (reactant->getStoichiometryMath() != NULL) {
                        if (hasVariable(reactant->getStoichiometryMath()->getMath(), sid)) {
                            return true;
                        }
                    }

                }

                const libsbml::ListOfSpeciesReferences *products = reaction->getListOfProducts();
                for (uint j = 0; j < products->size(); j++) {
                    SpeciesReference *product = (SpeciesReference *) products->get(j);
                    if (product->getStoichiometryMath() != NULL) {
                        if (hasVariable(product->getStoichiometryMath()->getMath(), sid)) {
                            return true;
                        }
                    }

                }
            }

            // TODO: check if getMath work with level 1
            if (reaction->getKineticLaw() && hasVariable(reaction->getKineticLaw()->getMath(), sid)) {
                return true;
            }
        }
        // Check if this parameter occurs in an assignment rule or rate rule
        for (uint i = 0; i < sbmlModel->getNumRules(); i++) {
            Rule *rule = sbmlModel->getRule(i);
            if (rule->getId() == sid) {
                return true;
            }
            if (hasVariable(rule->getMath(), sid)) {
                return true;
            }
        }
        // Check if this parameter occurs in an initial assigment
        for (uint i = 0; i < sbmlModel->getNumInitialAssignments(); i++) {
            InitialAssignment *initialAssignment = sbmlModel->getInitialAssignment(i);
            if (initialAssignment->getId() == sid) {
                return true;
            }
            if (hasVariable(initialAssignment->getMath(), sid)) {
                return true;
            }
        }
        return false;
    }


    void RoadRunner::setReversible(const std::string &rid, bool reversible, bool forceRegenerate) {

        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        Reaction *reaction = sbmlModel->getReaction(rid);

        if (reaction == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::setReversible failed, no reaction with ID " + rid + " existed in the model");
        }

        rrLog(Logger::LOG_DEBUG) << "Setting reversible attribute for reaction " << rid << "..." << std::endl;
        reaction->setReversible(reversible);

        regenerateModel(forceRegenerate);
    }

    bool RoadRunner::getReversible(const std::string &rid) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        Reaction *reaction = sbmlModel->getReaction(rid);

        if (reaction == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::getReversible failed, no reaction with ID " + rid + " existed in the model");
        }

        return reaction->getReversible();
    }


    void RoadRunner::setKineticLaw(const std::string &rid, const std::string &kineticLaw, bool forceRegenerate) {

        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        Reaction *reaction = sbmlModel->getReaction(rid);

        if (reaction == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::setKineticLaw failed, no reaction with ID " + rid + " existed in the model");
        }

        rrLog(Logger::LOG_DEBUG) << "Setting kinetic law for reaction " << rid << "..." << std::endl;


        KineticLaw *law = reaction->getKineticLaw();
        if (law == NULL) {
            law = reaction->createKineticLaw();
        }

        // need to do this instead of setFormula() for L3 parsing
        ASTNode *mathRoot = SBML_parseL3Formula(kineticLaw.c_str());
        law->setMath(mathRoot);
        delete mathRoot;

        std::vector<std::string> kLawSpeciesIds;
        getSpeciesIdsFromAST(law->getMath(), kLawSpeciesIds);
        for (std::string s: kLawSpeciesIds) {
            if (reaction->getProduct(s) != NULL) {
                continue;
            }

            if (reaction->getReactant(s) != NULL) {
                continue;
            }
            reaction->addModifier(sbmlModel->getSpecies(s));
        }

        regenerateModel(forceRegenerate);
    }


    std::string RoadRunner::getKineticLaw(const std::string &rid) {

        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        Reaction *reaction = sbmlModel->getReaction(rid);

        if (reaction == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::getKineticLaw failed, no reaction with ID " + rid + " exists in the model");
        }

        rrLog(Logger::LOG_DEBUG) << "Getting kinetic law for reaction " << rid << std::endl;


        KineticLaw *law = reaction->getKineticLaw();
        if (law == NULL) {
            return "";
        }

        const ASTNode *math = law->getMath();
        if (math == NULL) {
            return "";
        }

        char *mathchr = SBML_formulaToL3String(math);
        std::string ret(mathchr);
        free(mathchr);
        return ret;
    }


    void RoadRunner::addParameter(const std::string &pid, double value, bool forceRegenerate) {
        checkID("addParameter", pid);

        rrLog(Logger::LOG_DEBUG) << "Adding parameter " << pid << " with value " << value << std::endl;
        libsbml::Parameter *newParameter = impl->document->getModel()->createParameter();


        int ret = newParameter->setId(pid);
        if (ret != libsbml::LIBSBML_OPERATION_SUCCESS) {
            newParameter->removeFromParentAndDelete();
            throw std::invalid_argument("Roadrunner::addParameter failed: invalid parameter id '" + pid + "'.");
        }
        newParameter->setValue(value);
        // set required attributes to default
        newParameter->setConstant(false);

        regenerateModel(forceRegenerate);
    }

    void RoadRunner::removeParameter(const std::string &pid, bool forceRegenerate) {
        libsbml::Parameter *toDelete = impl->document->getModel()->removeParameter(pid);
        if (toDelete == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::removeParameter failed, no parameter with ID " + pid + " existed in the model");
        }
        rrLog(Logger::LOG_DEBUG) << "Removing parameter " << pid << "..." << std::endl;
        removeVariable(pid);
        delete toDelete;

        regenerateModel(forceRegenerate);
    }


    void RoadRunner::addCompartment(const std::string &cid, double initVolume, bool forceRegenerate) {
        checkID("addCompartment", cid);
        rrLog(Logger::LOG_DEBUG) << "Adding compartment " << cid << " with initial volume " << initVolume << std::endl;
        libsbml::Compartment *newCompartment = impl->document->getModel()->createCompartment();

        int ret = newCompartment->setId(cid);
        if (ret != libsbml::LIBSBML_OPERATION_SUCCESS) {
            newCompartment->removeFromParentAndDelete();
            throw std::invalid_argument("Roadrunner::addCompartment failed: invalid compartment id '" + cid + "'.");
        }
        newCompartment->setVolume(initVolume);
        // set required attributes to default
        newCompartment->setConstant(false);

        regenerateModel(forceRegenerate);
    }


    void RoadRunner::removeCompartment(const std::string &cid, bool forceRegenerate) {

        libsbml::Model *model = impl->document->getModel();
        libsbml::Compartment *toDelete = model->removeCompartment(cid);

        if (toDelete == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::removeCompartment failed, no compartment with ID " + cid + " existed in the model");
        }
        rrLog(Logger::LOG_DEBUG) << "Removing compartment " << cid << "..." << std::endl;


        // remove all species in the compartment
        int index = 0;
        int numSpecies = model->getNumSpecies();
        for (int i = 0; i < numSpecies; i++) {
            if (model->getSpecies(index)->getCompartment() == cid) {
                std::string temp = model->getSpecies(index)->getId();
                removeSpecies(model->getSpecies(index)->getId(), false);
            } else {
                index++;
            }
        }

        removeVariable(cid);
        delete toDelete;
        regenerateModel(forceRegenerate);
    }

    void checkAddRule(const std::string &vid, libsbml::Model *sbmlModel) {
        libsbml::SBase *sbase = const_cast<libsbml::SBase*>(RoadRunner::getElementWithMathematicalMeaning(sbmlModel, vid));
        if (sbase == NULL) {
            throw std::invalid_argument(
                    "Unable to add rule because no variable with ID " + vid + " was found in the model.");
        }
        switch (sbase->getTypeCode()) {
            case libsbml::SBML_COMPARTMENT: {
                libsbml::Compartment *comp = static_cast<libsbml::Compartment *>(sbase);
                comp->setConstant(false);
            }
                break;
            case libsbml::SBML_SPECIES: {
                libsbml::Species *species = static_cast<libsbml::Species *>(sbase);
                species->setConstant(false);
                if (species->isSetBoundaryCondition() && species->getBoundaryCondition() == false) {
                    throw std::invalid_argument("Unable to add rule because the species with ID " + vid +
                                                " is not a boundary species, and therefore may only change due to reactions.  To change this, the boundary species flag can be set with the function 'setBoundary(id, value)' or when added with 'addSpecies'.");
                }
                species->setBoundaryCondition(true);
            }
                break;
            case libsbml::SBML_PARAMETER: {
                libsbml::Parameter *param = static_cast<libsbml::Parameter *>(sbase);
                param->setConstant(false);
            }
                break;
            case libsbml::SBML_SPECIES_REFERENCE: {
                libsbml::SpeciesReference *sr = static_cast<libsbml::SpeciesReference *>(sbase);
                sr->setConstant(false);
            }
                break;
            default: {
                const char *code = libsbml::SBMLTypeCode_toString(sbase->getTypeCode(), "core");
                throw std::invalid_argument("Unable to add rule because the variable with ID " + vid + " is a " + code +
                                            ", which does not have mathematical meaning.");
            }
        }

        if (sbmlModel->getRule(vid) != NULL) {
            throw std::invalid_argument(
                    "Unable to add rule because the variable " + vid + " already has a rule existing in the model.");
        }
    }


    void RoadRunner::addAssignmentRule(const std::string &vid, const std::string &formula, bool forceRegenerate) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        checkAddRule(vid, sbmlModel);


        rrLog(Logger::LOG_DEBUG) << "Adding assignment rule for" << vid << "..." << std::endl;
        AssignmentRule *newRule = sbmlModel->createAssignmentRule();

        // potential errors with these two inputs will be detected during regeneration and ignored

        newRule->setVariable(vid);
        // need to do this instead of setFormula() for L3 parsing
        ASTNode *mathRoot = SBML_parseL3Formula(formula.c_str());
        newRule->setMath(mathRoot);
        delete mathRoot;

        regenerateModel(forceRegenerate, true);
    }

    void RoadRunner::addRateRule(const std::string &vid, const std::string &formula, bool forceRegenerate) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();

        checkAddRule(vid, sbmlModel);

        rrLog(Logger::LOG_DEBUG) << "Adding rate rule for" << vid << "..." << std::endl;
        RateRule *newRule = sbmlModel->createRateRule();

        // potential errors with these two inputs will be detected during regeneration

        newRule->setVariable(vid);
        // need to do this instead of setFormula() for L3 parsing
        ASTNode *mathRoot = SBML_parseL3Formula(formula.c_str());
        newRule->setMath(mathRoot);
        delete mathRoot;

        regenerateModel(forceRegenerate);
    }

    void RoadRunner::applyRemovedRuleValues(const std::string &vid, bool assignment, bool useInitialValueAsCurrent) {
        // The value comes from the SBML for an assignment rule, as the compiled model had
        // none of its own.
        libsbml::Model *sbmlModel = impl->document->getModel();
        // grab the initial initial value from sbml model
        if (assignment) {
            int index = impl->model->getFloatingSpeciesIndex(vid);
            if (index >= 0 && index < impl->model->getNumIndFloatingSpecies()) {

                double initValue = 0;
                if (sbmlModel->getSpecies(vid)->isSetInitialAmount()) {
                    initValue = sbmlModel->getSpecies(vid)->getInitialAmount();
                } else if (sbmlModel->getSpecies(vid)->isSetInitialConcentration()) {
                    double initConcentration = sbmlModel->getSpecies(vid)->getInitialConcentration();
                    int compartment = impl->model->getCompartmentIndex(sbmlModel->getSpecies(vid)->getCompartment());
                    double compartmentSize = 1;
                    impl->model->getCompartmentVolumes(1, &compartment, &compartmentSize);

                    initValue = initConcentration * compartmentSize;
                }

                impl->model->setFloatingSpeciesInitAmounts(1, &index, &initValue);
                if (useInitialValueAsCurrent) {
                    impl->model->setFloatingSpeciesAmounts(1, &index, &initValue);
                }
            }

            index = impl->model->getBoundarySpeciesIndex(vid);
            if (index >= 0 && index < impl->model->getNumBoundarySpecies()) {

                double initValue = 0;
                if (sbmlModel->getSpecies(vid)->isSetInitialAmount()) {
                    initValue = sbmlModel->getSpecies(vid)->getInitialAmount();
                } else if (sbmlModel->getSpecies(vid)->isSetInitialConcentration()) {
                    double initConcentration = sbmlModel->getSpecies(vid)->getInitialConcentration();
                    int compartment = impl->model->getCompartmentIndex(sbmlModel->getSpecies(vid)->getCompartment());
                    double compartmentSize = 1;
                    impl->model->getCompartmentVolumes(1, &compartment, &compartmentSize);

                    initValue = initConcentration * compartmentSize;
                }

                impl->model->setBoundarySpeciesInitAmounts(1, &index, &initValue);
                if (useInitialValueAsCurrent) {
                    impl->model->setBoundarySpeciesAmounts(1, &index, &initValue);
                }
            }

            index = impl->model->getCompartmentIndex(vid);
            if (index >= 0 && index < impl->model->getNumCompartments()) {
                double initValue = 0;
                if (sbmlModel->getCompartment(vid)->isSetSize()) {
                    initValue = sbmlModel->getCompartment(vid)->getSize();
                }
                impl->model->setCompartmentInitVolumes(1, &index, &initValue);
                if (useInitialValueAsCurrent) {
                    impl->model->setCompartmentVolumes(1, &index, &initValue);
                }
            }

            index = impl->model->getGlobalParameterIndex(vid);
            if (index >= 0 && index < impl->model->getNumGlobalParameters()) {
                double initValue = 0;
                if (sbmlModel->getParameter(vid)->isSetValue()) {
                    initValue = sbmlModel->getParameter(vid)->getValue();
                }
                impl->model->setGlobalParameterInitValues(1, &index, &initValue);
                if (useInitialValueAsCurrent) {
                    impl->model->setGlobalParameterValues(1, &index, &initValue);
                }
            }
        } else if (useInitialValueAsCurrent) {
            // recover the initial value for rate rules
            int index = impl->model->getFloatingSpeciesIndex(vid);
            if (index >= 0 && index < impl->model->getNumIndFloatingSpecies()) {
                double initValue = 0;
                impl->model->getFloatingSpeciesInitAmounts(1, &index, &initValue);
                impl->model->setFloatingSpeciesAmounts(1, &index, &initValue);

            }

            if (index >= 0 && index < impl->model->getNumBoundarySpecies()) {
                double initValue = 0;
                impl->model->getBoundarySpeciesInitAmounts(1, &index, &initValue);
                impl->model->setBoundarySpeciesAmounts(1, &index, &initValue);

            }

            index = impl->model->getCompartmentIndex(vid);
            if (index >= 0 && index < impl->model->getNumCompartments()) {
                double initValue = 0;
                impl->model->getCompartmentInitVolumes(1, &index, &initValue);
                impl->model->setCompartmentVolumes(1, &index, &initValue);
            }

            index = impl->model->getGlobalParameterIndex(vid);
            if (index >= 0 && index < impl->model->getNumGlobalParameters()) {
                double initValue = 0;
                impl->model->getGlobalParameterInitValues(1, &index, &initValue);
                impl->model->setGlobalParameterValues(1, &index, &initValue);
            }
        }
    }

// TODO: update C wrappers
    void RoadRunner::removeRules(const std::string &vid, bool useInitialValueAsCurrent, bool forceRegenerate) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();

        bool assignment = false;
        //check if the rule to remove is an assignment rule
        if (sbmlModel->getAssignmentRule(vid) != NULL) {
            assignment = true;
        }
        Rule *toDelete = sbmlModel->removeRule(vid);
        if (toDelete == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::removeRules failed, no rules for variable " + vid + " existed in the model");
        }
        rrLog(Logger::LOG_DEBUG) << "Removing rule for variable" << vid << "..." << std::endl;
        delete toDelete;

        if (forceRegenerate) {
            regenerateModel(true);
            applyRemovedRuleValues(vid, assignment, useInitialValueAsCurrent);
        }
        else {
            // The compiled model still has the rule and refuses the values, so
            // they are adjusted when the model is next regenerated.
            impl->pendingRuleRemovals.push_back({vid, assignment, useInitialValueAsCurrent});
        }
    }

    namespace {
        /** Algebraic rules only have an id from SBML Level 3 Version 2 on. */
        bool algebraicRulesHaveId(const libsbml::SBMLDocument* doc) {
            return doc->getLevel() > 3 || (doc->getLevel() == 3 && doc->getVersion() >= 2);
        }

        /** @return the index of the algebraic rule with id or metaid @p id, or -1. */
        int findAlgebraicRule(const libsbml::Model* model, const std::string& id) {
            for (unsigned i = 0; i < model->getNumRules(); ++i) {
                const libsbml::Rule* rule = model->getRule(i);
                if (rule->isAlgebraic() && ((rule->isSetIdAttribute() && rule->getIdAttribute() == id)
                    || (rule->isSetMetaId() && rule->getMetaId() == id))) {
                    return static_cast<int>(i);
                }
            }
            return -1;
        }

        /** Gives each algebraic rule that has no id or metaid one of the form _alg0, _alg1, ... that nothing else in the model uses. */
        void nameAlgebraicRules(libsbml::SBMLDocument* doc) {
            libsbml::Model* model = doc->getModel();
            if (!model) {
                return;
            }
            const bool useId = algebraicRulesHaveId(doc);

            // Every id and metaid used anywhere in the document.
            std::unordered_set<std::string> used;
            std::unique_ptr<libsbml::List> elements(doc->getAllElements());
            for (unsigned i = 0; i < elements->getSize(); ++i) {
                const libsbml::SBase* element = static_cast<const libsbml::SBase*>(elements->get(i));
                used.insert(element->getIdAttribute());
                used.insert(element->getMetaId());
            }

            unsigned next = 0;
            for (unsigned i = 0; i < model->getNumRules(); ++i) {
                libsbml::Rule* rule = model->getRule(i);
                if (!rule->isAlgebraic() || rule->isSetIdAttribute() || rule->isSetMetaId()) {
                    continue;
                }
                std::string name;
                do {
                    name = "_alg" + std::to_string(next++);
                } while (used.count(name) > 0);
                used.insert(name);
                if (useId) {
                    rule->setIdAttribute(name);
                }
                else {
                    rule->setMetaId(name);
                }
            }
        }
    }

    void RoadRunner::addAlgebraicRule(const std::string &id, const std::string &formula, bool forceRegenerate) {
        using namespace libsbml;
        SBMLDocument *doc = impl->document.get();
        Model *sbmlModel = doc->getModel();

        if (id.empty()) {
            throw std::invalid_argument("Roadrunner::addAlgebraicRule failed, the rule needs an id");
        }
        const bool useId = algebraicRulesHaveId(doc);
        if (useId ? !SyntaxChecker::isValidSBMLSId(id) : !SyntaxChecker::isValidXMLID(id)) {
            throw std::invalid_argument("Roadrunner::addAlgebraicRule failed, '" + id + "' is not a valid id");
        }
        if (findAlgebraicRule(sbmlModel, id) >= 0
            || (useId ? doc->getElementBySId(id) != nullptr : doc->getElementByMetaId(id) != nullptr)) {
            throw std::invalid_argument(
                "Roadrunner::addAlgebraicRule failed, the id " + id + " is already used in the model");
        }

        std::unique_ptr<ASTNode> math(SBML_parseL3Formula(formula.c_str()));
        if (!math) {
            char *error = SBML_getLastParseL3Error();
            std::string message = error ? error : "";
            free(error);
            throw std::invalid_argument(
                "Roadrunner::addAlgebraicRule failed, unable to parse '" + formula + "': " + message);
        }

        rrLog(Logger::LOG_DEBUG) << "Adding algebraic rule " << id << "..." << std::endl;
        AlgebraicRule *newRule = sbmlModel->createAlgebraicRule();
        if (useId) {
            newRule->setIdAttribute(id);
        }
        else {
            newRule->setMetaId(id);
        }
        newRule->setMath(math.get());

        try {
            regenerateModel(forceRegenerate, true);
        }
        catch (...) {
            // The old model is still loaded, so the document goes back to matching it.
            delete sbmlModel->getListOfRules()->remove(sbmlModel->getNumRules() - 1);
            throw;
        }
    }

    void RoadRunner::removeAlgebraicRule(const std::string &id, bool forceRegenerate) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();

        const int index = findAlgebraicRule(sbmlModel, id);
        if (index < 0) {
            throw std::invalid_argument(
                "Roadrunner::removeAlgebraicRule failed, no algebraic rule with id " + id + " existed in the model");
        }

        // No value is filled in for a symbol the rule was solving: if that leaves
        // a symbol without one, regenerating fails with the usual "missing a value"
        // error and the rule is put back. Without regenerating, the user can give
        // the symbol a value next.
        rrLog(Logger::LOG_DEBUG) << "Removing algebraic rule " << id << "..." << std::endl;
        std::unique_ptr<Rule> removed(static_cast<Rule*>(sbmlModel->getListOfRules()->remove(index)));

        try {
            regenerateModel(forceRegenerate);
        }
        catch (...) {
            sbmlModel->getListOfRules()->insertAndOwn(index, removed.release());
            throw;
        }
    }

    std::vector<std::string> RoadRunner::getAlgebraicRuleIds() const {
        std::vector<std::string> ids;
        if (!impl->document || !impl->document->isSetModel()) {
            return ids;
        }
        const libsbml::Model *sbmlModel = impl->document->getModel();
        for (unsigned i = 0; i < sbmlModel->getNumRules(); ++i) {
            const libsbml::Rule *rule = sbmlModel->getRule(i);
            if (!rule->isAlgebraic()) {
                continue;
            }
            if (rule->isSetIdAttribute()) {
                ids.push_back(rule->getIdAttribute());
            }
            else if (rule->isSetMetaId()) {
                ids.push_back(rule->getMetaId());
            }
        }
        return ids;
    }

    void RoadRunner::addInitialAssignment(const std::string &vid, const std::string &formula, bool forceRegenerate) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();

        if (sbmlModel->getCompartment(vid) == NULL && sbmlModel->getSpecies(vid) == NULL &&
            sbmlModel->getParameter(vid) == NULL && sbmlModel->getSpeciesReference(vid) == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::addInitialAssignment failed, no symbol with ID " + vid + " existed in the model");
        }

        if (sbmlModel->getAssignmentRule(vid) != NULL) {
            throw std::invalid_argument("Roadrunner::addInitialAssignment failed, symbol " + vid +
                                        " already has an assignment rule existing in the model");
        }

        if (sbmlModel->getInitialAssignment(vid) != NULL) {
            throw std::invalid_argument("Roadrunner::addInitialAssignment failed, symbol " + vid +
                                        " already has an initial assignment existing in the model");
        }

        rrLog(Logger::LOG_DEBUG) << "Adding initial assignment for" << vid << "..." << std::endl;
        InitialAssignment *newAssignment = sbmlModel->createInitialAssignment();

        newAssignment->setSymbol(vid);
        ASTNode_t *math = libsbml::SBML_parseL3Formula(formula.c_str());
        if (math == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::addInitialAssignment failed, an error occurred in parsing the formula");
        }
        newAssignment->setMath(math);

        delete math;

        regenerateModel(forceRegenerate, true);
    }

    void RoadRunner::removeInitialAssignment(const std::string &vid, bool forceRegenerate, bool errIfNotExist, bool replaceInitVal) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();

        InitialAssignment *toDelete = sbmlModel->removeInitialAssignment(vid);
        if (toDelete == NULL) {
            if (errIfNotExist) {
                throw std::invalid_argument(
                    "Roadrunner::removeInitialAssignment failed, no initial assignment for symbol " + vid +
                    " existed in the model");
            }
            // Otherwise, we don't need to do anything.
            return;
        }
        rrLog(Logger::LOG_DEBUG) << "Removing initial assignment for variable" << vid << "..." << std::endl;
        delete toDelete;

        if (replaceInitVal) {
            double initValue = impl->model->getValue("init(" + vid + ")");
            setSBMLValue(sbmlModel, vid, initValue, false);
        }

        regenerateModel(forceRegenerate);
        reset(
            SelectionRecord::TIME |
            SelectionRecord::RATE |
            SelectionRecord::FLOATING |
            SelectionRecord::BOUNDARY |
            SelectionRecord::COMPARTMENT |
            SelectionRecord::GLOBAL_PARAMETER |
            SelectionRecord::STOICHIOMETRY);
    }


    void RoadRunner::addEvent(const std::string &eid, bool useValuesFromTriggerTime, const std::string &trigger,
                              bool forceRegenerate) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        checkID("addEvent", eid);

        rrLog(Logger::LOG_DEBUG) << "Adding event " << eid << "..." << std::endl;
        Event *newEvent = sbmlModel->createEvent();
        newEvent->setId(eid);
        newEvent->setUseValuesFromTriggerTime(useValuesFromTriggerTime);

        Trigger *newTrigger = newEvent->createTrigger();
        ASTNode_t *formula = libsbml::SBML_parseL3Formula(trigger.c_str());
        if (formula == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::addEvent failed, an error occurred in parsing the trigger formula");
        }
        newTrigger->setMath(formula);
        delete formula;
        // set required attribute to default
        // TODO: should default be true or false?
        if (sbmlModel->getLevel() > 2) {
            newTrigger->setPersistent(false);
            newTrigger->setInitialValue(false);
        }

        // model regeneration will throw RuntimeError if the given formula is not valid
        regenerateModel(forceRegenerate);
    }


    void RoadRunner::addTrigger(const std::string &eid, const std::string &trigger, bool forceRegenerate) {
        using namespace libsbml;
        Event *event = impl->document->getModel()->getEvent(eid);

        if (event == NULL) {
            throw std::invalid_argument("Roadrunner::addTrigger failed, no event " + eid + " existed in the model");
        }

        Trigger *newTrigger = event->createTrigger();

        rrLog(Logger::LOG_DEBUG) << "Adding trigger for event " << eid << "..." << std::endl;
        ASTNode_t *formula = libsbml::SBML_parseL3Formula(trigger.c_str());
        if (formula == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::addTrigger failed, an error occurred in parsing the trigger formula");
        }
        newTrigger->setMath(formula);
        delete formula;
        // set required attributes to default
        if (impl->document->getModel()->getLevel() > 3) {
            newTrigger->setPersistent(false);
            newTrigger->setInitialValue(false);
        }

        // model regeneration will throw RuntimeError if the given formula is not valid
        regenerateModel(forceRegenerate, true);
    }

    void RoadRunner::setPersistent(const std::string &eid, bool persistent, bool forceRegenerate) {
        using namespace libsbml;
        Event *event = impl->document->getModel()->getEvent(eid);

        if (impl->document->getLevel() < 3) {
            throw std::runtime_error(
                    "Roadrunner::setPersistent failed, current SBML level and version does not have peresistent attribute in the trigger");
        }

        if (event == NULL) {
            throw std::invalid_argument("Roadrunner::setPersistent failed, no event " + eid + " existed in the model");
        }

        Trigger *trigger = event->getTrigger();
        if (trigger == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::setPersistent failed, given event " + eid + " does not have a trigger");
        }

        rrLog(Logger::LOG_DEBUG) << "Setting persistent for trigger of " << eid << "..." << std::endl;
        trigger->setPersistent(persistent);

        regenerateModel(forceRegenerate, true);
    }

    bool RoadRunner::getPersistent(const std::string &eid) {
        using namespace libsbml;
        Event *event = impl->document->getModel()->getEvent(eid);

        if (impl->document->getLevel() < 3) {
            throw std::runtime_error(
                    "Roadrunner::getPersistent failed, current SBML level and version does not have persistent attribute in the trigger");
        }

        if (event == NULL) {
            throw std::invalid_argument("Roadrunner::getPersistent failed, no event " + eid + " existed in the model");
        }

        Trigger *trigger = event->getTrigger();
        if (trigger == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::getPersistent failed, given event " + eid + " does not have a trigger");
        }

        return trigger->getPersistent();
    }

    void RoadRunner::setTriggerInitialValue(const std::string &eid, bool initValue, bool forceRegenerate) {
        using namespace libsbml;
        Event *event = impl->document->getModel()->getEvent(eid);

        if (impl->document->getLevel() < 3) {
            throw std::runtime_error(
                    "Roadrunner::setTriggerInitialValue failed, current SBML level and version does not have initialValue attribute in the trigger");
        }

        if (event == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::setTriggerInitialValue failed, no event " + eid + " existed in the model");
        }

        Trigger *trigger = event->getTrigger();
        if (trigger == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::setTriggerInitialValue failed, given event " + eid + " does not have a trigger");
        }

        rrLog(Logger::LOG_DEBUG) << "Setting initial value for trigger of " << eid << "..." << std::endl;
        trigger->setInitialValue(initValue);

        regenerateModel(forceRegenerate, true);
    }

    bool RoadRunner::getTriggerInitialValue(const std::string &eid) {
        using namespace libsbml;
        Event *event = impl->document->getModel()->getEvent(eid);

        if (impl->document->getLevel() < 3) {
            throw std::runtime_error(
                    "Roadrunner::getTriggerInitialValue failed, current SBML level and version does not have initialValue attribute in the trigger");
        }

        if (event == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::getTriggerInitialValue failed, no event " + eid + " existed in the model");
        }

        Trigger *trigger = event->getTrigger();
        if (trigger == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::getTriggerInitialValue failed, given event " + eid + " does not have a trigger");
        }

        return trigger->getInitialValue();
    }


    void RoadRunner::addPriority(const std::string &eid, const std::string &priority, bool forceRegenerate) {
        using namespace libsbml;
        Event *event = impl->document->getModel()->getEvent(eid);

        if (event == NULL) {
            throw std::invalid_argument("Roadrunner::addPriority failed, no event " + eid + " existed in the model");
        }

        Priority *newPriority = event->createPriority();
        if (newPriority == NULL) {
            throw std::runtime_error(
                    "Roadrunner::addPriority failed, current SBML level and version does not support Priority in event");
        }
        rrLog(Logger::LOG_DEBUG) << "Adding priority for event " << eid << "..." << std::endl;
        ASTNode_t *formula = libsbml::SBML_parseL3Formula(priority.c_str());
        if (formula == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::addPriority failed, an error occurred in parsing the priority formula");
        }
        newPriority->setMath(formula);
        delete formula;

        // model regeneration will throw RuntimeError if the given formula is not valid
        regenerateModel(forceRegenerate, true);
    }


    void RoadRunner::addDelay(const std::string &eid, const std::string &delay, bool forceRegenerate) {
        using namespace libsbml;
        Event *event = impl->document->getModel()->getEvent(eid);

        if (event == NULL) {
            throw std::invalid_argument("Roadrunner::addDelay failed, no event " + eid + " existed in the model");
        }

        rrLog(Logger::LOG_DEBUG) << "Adding delay for event " << eid << "..." << std::endl;
        Delay *newDelay = event->createDelay();
        ASTNode_t *formula = libsbml::SBML_parseL3Formula(delay.c_str());
        if (formula == NULL) {
            throw std::invalid_argument("Roadrunner::addDelay failed, an error occurred in parsing the delay formula");
        }
        newDelay->setMath(formula);
        delete formula;

        // model regeneration will throw RuntimeError if the given formula is not valid
        regenerateModel(forceRegenerate, true);

    }


    void RoadRunner::addEventAssignment(const std::string &eid, const std::string &vid, const std::string &formula,
                                        bool forceRegenerate) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();
        Event *event = sbmlModel->getEvent(eid);

        if (event == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::addEventAssignment failed, no event " + eid + " existed in the model");
        }

        if (sbmlModel->getCompartment(vid) == NULL && sbmlModel->getSpecies(vid) == NULL &&
            sbmlModel->getParameter(vid) == NULL && sbmlModel->getSpeciesReference(vid) == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::addEventAssignment failed, no variable with ID " + vid + " existed in the model");
        }

        if (sbmlModel->getAssignmentRule(vid) != NULL) {
            throw std::invalid_argument("Roadrunner::addEventAssignment failed, variable " + vid +
                                        " already has a rule existing in the model");
        }


        if (event->getEventAssignment(vid) != NULL) {
            throw std::invalid_argument("Roadrunner::addEventAssignment failed, variable " + vid +
                                        " already has an assignment in the event " + eid);
        }


        rrLog(Logger::LOG_DEBUG) << "Adding event assignment for variable " << vid << " to event " << eid << "..."
                                 << std::endl;
        EventAssignment *assignment = event->createEventAssignment();
        assignment->setVariable(vid);

        ASTNode_t *math = libsbml::SBML_parseL3Formula(formula.c_str());
        if (math == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::addEventAssignment failed, an error occurred in parsing the math formula");
        }
        assignment->setMath(math);
        delete math;

        // model regeneration will throw RuntimeError if the given formula is not valid
        regenerateModel(forceRegenerate, true);
    }


    void RoadRunner::removeEventAssignments(const std::string &eid, const std::string &vid, bool forceRegenerate) {
        libsbml::Event *event = impl->document->getModel()->getEvent(eid);
        if (event == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::removeEventAssignment failed, no event with ID " + eid + " existed in the model");
        }

        libsbml::EventAssignment *toDelete = event->removeEventAssignment(vid);
        if (toDelete == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::removeEventAssignment failed, no event assignment for variable " + vid +
                    " existed in the event " + eid);
        }

        rrLog(Logger::LOG_DEBUG) << "Removing event assignment for variable" << vid << " in event " << eid << "..."
                                 << std::endl;
        delete toDelete;

        regenerateModel(forceRegenerate, true);

    }


    void RoadRunner::removeEvent(const std::string &eid, bool forceRegenerate) {
        libsbml::Event *toDelete = impl->document->getModel()->removeEvent(eid);
        if (toDelete == NULL) {
            throw std::invalid_argument(
                    "Roadrunner::removeEvent failed, no event with ID " + eid + " existed in the model");
        }
        rrLog(Logger::LOG_DEBUG) << "Removing event " << eid << "..." << std::endl;
        delete toDelete;
        regenerateModel(forceRegenerate, true);
    }

    void RoadRunner::validateCurrentSBML() {
        // turn off unit validation for now
        // TODO: passing options as parameters
        char *documentSBML = impl->document->toSBML();
        std::string errors = validateSBML(std::string(documentSBML),
                                          VALIDATE_GENERAL | VALIDATE_IDENTIFIER | VALIDATE_MATHML |
                                          VALIDATE_OVERDETERMINED);
        free(documentSBML);
        if (!errors.empty()) {
            throw std::runtime_error(errors.c_str());
        }
    }


    void RoadRunner::checkID(const std::string &functionName, const std::string &sid) {
        if (impl->document->getModel()->getElementBySId(sid) != NULL) {
            throw std::invalid_argument(
                    "Roadrunner::" + functionName + " failed, identifier " + sid + " already existed in the model");
        }
    }


    void RoadRunner::regenerateModel(bool forceRegenerate, bool reset) {
        if (forceRegenerate) {
            rrLog(Logger::LOG_DEBUG) << "Regenerating model..." << std::endl;
            std::unordered_map<std::string, double> indTolerances;

//		bool toleranceVector = (impl->integrator->getType("absolute_tolerance") == Setting::DOUBLEVECTOR);
            Setting absTol;
            if (impl->integrator->hasValue("absolute_tolerance")) {
                absTol = impl->integrator->getValue("absolute_tolerance");
                Setting::TypeId tolType = absTol.type();
            }

            // if absolute_tolerance is a double vector, it holds the rate rule variables
            // followed by the independent floating species
            if (auto v1 = absTol.get_if<std::vector<double>>()) {
                std::vector<std::string> rateRuleSymbols = impl->model->getRateRuleSymbols();
                int numIndSpecies = impl->model->getNumIndFloatingSpecies();
                if (v1->size() == rateRuleSymbols.size() + numIndSpecies) {
                    for (size_t i = 0; i < rateRuleSymbols.size(); i++) {
                        indTolerances.emplace(rateRuleSymbols[i], (*v1)[i]);
                    }
                    for (int i = 0; i < numIndSpecies; i++) {
                        indTolerances.emplace(impl->model->getFloatingSpeciesId(i),
                                              (*v1)[rateRuleSymbols.size() + i]);
                    }
                }
            }

            // regenerate the model
            impl->model.reset(ExecutableModelFactory::regenerateModel(
                    impl->model.get(),
                    impl->document.get(),
                    impl->loadOpt.modelGeneratorOpt));

            impl->syncAllSolversWithModel(impl->model.get());

            if (absTol.get_if<std::vector<double>>()) {
                //Force setIndividualTolerance to construct a std::vector of the correct size
                impl->integrator->setValue("absolute_tolerance",
                                           Setting(Config::getDouble(Config::CVODE_MIN_ABSOLUTE)));
                std::vector<std::string> rateRuleSymbols = impl->model->getRateRuleSymbols();
                int numIndSpecies = impl->model->getNumIndFloatingSpecies();
                for (const auto &p: indTolerances) {
                    int speciesIndex = impl->model->getFloatingSpeciesIndex(p.first);
                    bool isIndSpecies = speciesIndex > -1 && speciesIndex < numIndSpecies;
                    bool hasRateRule = std::find(rateRuleSymbols.begin(), rateRuleSymbols.end(), p.first)
                                       != rateRuleSymbols.end();
                    if (isIndSpecies || hasRateRule)
                        impl->integrator->setIndividualTolerance(p.first, p.second);
                }
            }

            // reset();
            if ((impl->loadOpt.loadFlags & LoadSBMLOptions::NO_DEFAULT_SELECTIONS) == 0) {
                createDefaultSelectionLists();
            }

            // Rules removed without regenerating get their values now, unless the
            // symbol has been given a rule again since.
            std::vector<RoadRunnerImpl::PendingRuleRemoval> pending;
            pending.swap(impl->pendingRuleRemovals);
            for (const auto &removal: pending) {
                if (impl->document->getModel()->getRule(removal.vid) == nullptr) {
                    applyRemovedRuleValues(removal.vid, removal.assignment, removal.useInitialValueAsCurrent);
                }
            }

            if (reset) {
                //we need to reset before we simulate so we can reapply events which might be T0-firing
                if (!impl->simulatedSinceReset) {
                    this->reset();
                }
            }
        }
    }


    void RoadRunner::parseSpecies(const std::string &species, double *stoichiometry, char **sid) {
        const char *input = species.c_str();

        double d = strtod(input, sid);
        if (*input != '\0' && *sid != input) {
            *stoichiometry = d;
        }

    }

    void RoadRunner::removeVariable(const std::string &sid) {
        using namespace libsbml;
        Model *sbmlModel = impl->document->getModel();

        rrLog(Logger::LOG_DEBUG) << "Removing reactions related to " << sid << "..." << std::endl;

        SBase *toDelete = nullptr;
        int index = 0;
        int num = sbmlModel->getNumReactions();
        for (uint i = 0; i < num; i++) {
            Reaction *reaction = sbmlModel->getReaction(index);

            if (impl->document->getLevel() == 2) {
                // only Level 2 support StoichiometryMath
                const ListOfSpeciesReferences *reactants = reaction->getListOfReactants();
                for (uint j = 0; j < reactants->size(); j++) {
                    // TODO: better way to cast?
                    SpeciesReference *reactant = (SpeciesReference *) reactants->get(j);
                    if (reactant->getStoichiometryMath() != NULL) {
                        if (hasVariable(reactant->getStoichiometryMath()->getMath(), sid)) {
                            toDelete = sbmlModel->removeReaction(index);
                            break;
                        }
                    }

                }

                if (toDelete != nullptr) {
                    delete toDelete;
                    // no need to check anymore
                    continue;
                }

                const libsbml::ListOfSpeciesReferences *products = reaction->getListOfProducts();
                for (uint j = 0; j < products->size(); j++) {
                    SpeciesReference *product = (SpeciesReference *) products->get(j);
                    if (product->getStoichiometryMath() != NULL) {
                        if (hasVariable(product->getStoichiometryMath()->getMath(), sid)) {
                            toDelete = sbmlModel->removeReaction(index);
                            break;
                        }
                    }

                }

                if (toDelete != nullptr) {
                    delete toDelete;
                    // no need to check anymore
                    continue;
                }

            }

            // TODO: check if getMath work with level 1
            if (reaction->getKineticLaw() && hasVariable(reaction->getKineticLaw()->getMath(), sid)) {
                sbmlModel->getReaction(i)->unsetKineticLaw();
            }

            // not remove this reaction
            index++;
        }

        rrLog(Logger::LOG_DEBUG) << "Removing rules related to " << sid << "..." << std::endl;
        // remove all rules that use this as variable
        toDelete = sbmlModel->removeRule(sid);
        while (toDelete != NULL) {
            delete toDelete;
            toDelete = sbmlModel->removeRule(sid);
        }

        // check for other rules that use this variable in math formula
        index = 0;
        num = sbmlModel->getNumRules();
        for (uint i = 0; i < num; i++) {
            // TODO: check if getMath work with level 1
            if (hasVariable(sbmlModel->getRule(index)->getMath(), sid)) {
                toDelete = sbmlModel->removeRule(index);
                delete toDelete;
            } else {
                index++;
            }
        }

        rrLog(Logger::LOG_DEBUG) << "Removing function definitions related to " << sid << "..." << std::endl;
        index = 0;
        num = sbmlModel->getNumFunctionDefinitions();
        for (uint i = 0; i < num; i++) {
            if (hasVariable(sbmlModel->getFunctionDefinition(index)->getMath(), sid)) {
                toDelete = sbmlModel->removeFunctionDefinition(index);
                delete toDelete;
            } else {
                index++;
            }
        }

        rrLog(Logger::LOG_DEBUG) << "Removing constraints related to " << sid << "..." << std::endl;
        index = 0;
        num = sbmlModel->getNumConstraints();
        for (uint i = 0; i < num; i++) {
            if (hasVariable(sbmlModel->getConstraint(index)->getMath(), sid)) {
                toDelete = sbmlModel->removeConstraint(index);
                delete toDelete;
            } else {
                index++;
            }
        }

        rrLog(Logger::LOG_DEBUG) << "Removing initial assignments related to " << sid << "..." << std::endl;
        // fisrt remove initial assignment that use this variable as symbol
        toDelete = sbmlModel->removeInitialAssignment(sid);
        while (toDelete != NULL) {
            delete toDelete;
            toDelete = sbmlModel->removeInitialAssignment(sid);
        }

        // also other assignments using this variable in the math formula
        index = 0;
        num = sbmlModel->getNumInitialAssignments();
        for (uint i = 0; i < num; i++) {
            if (hasVariable(sbmlModel->getInitialAssignment(index)->getMath(), sid)) {
                toDelete = sbmlModel->removeInitialAssignment(index);
                delete toDelete;
            } else {
                index++;
            }
        }


        rrLog(Logger::LOG_DEBUG) << "Removing event elements related to " << sid << "..." << std::endl;
        index = 0;
        num = sbmlModel->getNumEvents();
        for (uint i = 0; i < num; i++) {
            Event *event = sbmlModel->getListOfEvents()->get(index);
            // check for trigger
            if (hasVariable(event->getTrigger()->getMath(), sid)) {
                // LLVMModelDataSymbol require trigger for event, so we have to delete the event
                toDelete = sbmlModel->removeEvent(index);
                delete toDelete;
                // continue to the next event
                continue;
            }

            // check for priority
            if (event->getPriority()) {
                if (hasVariable(event->getPriority()->getMath(), sid)) {
                    event->unsetPriority();
                }
            }

            // check for delay
            if (event->getDelay()) {
                if (hasVariable(event->getDelay()->getMath(), sid)) {
                    event->unsetDelay();
                }
            }


            // check for event assignment
            toDelete = event->removeEventAssignment(sid);
            while (toDelete != NULL) {
                delete toDelete;
                toDelete = event->removeEventAssignment(sid);
            }
            // look for other assignments that have a math formula using this variable
            int assignmentIndex = 0;
            int numAssign = event->getNumEventAssignments();
            for (uint j = 0; j < numAssign; j++) {
                EventAssignment *assignment = event->getListOfEventAssignments()->get(assignmentIndex);
                if (hasVariable(assignment->getMath(), sid)) {
                    toDelete = event->removeEventAssignment(assignmentIndex);
                    delete toDelete;
                } else {
                    assignmentIndex++;
                }

            }
            // not remove this event
            index++;
        }
    }

    void RoadRunner::getAllVariables(const libsbml::ASTNode *node, std::set<std::string> &ids) {
        if (node == NULL) return;
        if (!node->isOperator() && !node->isNumber()) {
            ids.insert(std::string(node->getName()));
        }
        for (uint i = 0; i < node->getNumChildren(); i++) {
            getAllVariables(node->getChild(i), ids);
        }
    }

    bool RoadRunner::hasVariable(const libsbml::ASTNode *node, const std::string &sid) {
        // DFS
        // TODO: faster wrappers to iterate all childeren node?
        if (node == NULL) return false;
        const char *temp = node->getName();
        if (!node->isOperator() && !node->isNumber() && sid.compare(node->getName()) == 0) {
            return true;
        }
        for (uint i = 0; i < node->getNumChildren(); i++) {
            if (hasVariable(node->getChild(i), sid)) {
                return true;
            }
        }
        return false;
    }


    void RoadRunner::getSpeciesIdsFromAST(const libsbml::ASTNode *node, std::vector<std::string> &species) {
        libsbml::ListOfSpecies *sbmlSpecies = impl->document->getModel()->getListOfSpecies();
        std::vector<std::string> speciesNames;
        for (int i = 0; i < sbmlSpecies->size(); i++) {
            speciesNames.push_back(sbmlSpecies->get(i)->getId());
        }
        getSpeciesIdsFromAST(node, species, speciesNames);
    }

    void RoadRunner::getSpeciesIdsFromAST(const libsbml::ASTNode *node, std::vector<std::string> &species,
                                          std::vector<std::string> &instanceSpeciesNames) {
        if (node == NULL) return;
        if (!node->isOperator() && !node->isNumber()) {
            if (std::find(instanceSpeciesNames.begin(), instanceSpeciesNames.end(), node->getName()) !=
                instanceSpeciesNames.end()) {
                species.push_back(node->getName());
            }
        }
        for (uint i = 0; i < node->getNumChildren(); i++) {
            getSpeciesIdsFromAST(node->getChild(i), species, instanceSpeciesNames);
        }
    }

    void RoadRunner::setSeed(std::int64_t seed, bool resetModel) {
        Config::setValue(Config::RANDOM_SEED, seed);
        impl->model->setRandomSeed(seed);
        for (auto integrator : impl->integrators) {
            if (integrator->getName() == "gillespie")
                integrator->setValue("seed", Setting(seed));
        }
        if (resetModel) {
            // after reseeding, so that the initial assignments are drawn with the new seed
            reset(static_cast<int>(SelectionRecord::ALL));
        }
    }

    int64_t RoadRunner::getSeed(const std::string &integratorName) {
        if (integratorName.empty()) {
            return impl->model->getRandomSeed();
        }
        else if (integratorName == "gillespie") {
            for (auto integrator : impl->integrators) {
                if (integrator->getName() == integratorName) {
                    return integrator->getValue("seed").getAs<int64_t>();
                }
            }
        }
        throw std::invalid_argument(integratorName + " is not set as the current integrator.");
    }

    void RoadRunner::resetSeed() {
        if (Config::getValue(Config::RANDOM_SEED).getAs<std::int64_t>() != -1)
            setSeed(-1);
        else {
            for (auto integrator : impl->integrators) {
                if (integrator->getName() == "gillespie")
                    integrator->setValue("seed", Setting(-1));
            }
        }
    }

    void writeDoubleVectorListToStream(std::ostream &out, const DoubleVectorList &results) {
        for (const std::vector<double> &row: results) {
            out << row[0];
            for (int i = 1; i < row.size(); i++) {
                out << "," << row[i];
            }
            out << "\n";
        }
        // clear buffer
        out.flush();
    }

    void writeDoubleMatrixToStream(std::ostream &out, const ls::DoubleMatrix &results, int nrows) {
        for (int row = 0; row < nrows; row++) {
            const double *prow = results[row];
            out << prow[0];
            for (int col = 1; col < results.numCols(); col++) {
                out << "," << prow[col];
            }
            out << "\n";
        }
        // clear buffer
        out.flush();
    }

} //namespace

#if defined(_WIN32)
#pragma comment(lib, "IPHLPAPI.lib") //Becuase of poco needing this
#endif
