/*
 * rrConfig.h
 *
 *  Created on: Mar 24, 2014
 *      Author: andy
 */

#ifndef RRCONFIG_H_
#define RRCONFIG_H_

#include <string>
#include "rrExporter.h"
#include "Setting.h"
#include <vector>

namespace rr {

/**
 * read or store default values.
 *
 * Many of RoadRunner classes use a number of configuration parameters. Most of these can be set
 * using the Config class. The values stored in the Config class only determine the default values of
 * parameters.
 *
 * The Config class will look in the following locations for the config file, and will load the
 * values from the first config file it finds. If it does not find a config file in one of the
 * following locations, a default set of configuration parameters are used. The search locations of
 * the config file are:
 *
 * #1: the ROADRUNNER_CONFIG environment variable
 *
 * #2: try the user's home directory for roadrunner.conf, i.e.:
 *
 * /Users/andy/roadrunner.conf
 *
 * #3: try the user's home directory for .roadrunner.conf, i.e.:
 *
 * /Users/andy/.roadrunner.conf
 *
 * #4: try the same directory as the roadrunner shared library, this
 * will be the same directory as the python _roadrunner.pyd python extension module, i.e.:
 *
 * /Users/andy/local/lib/roadrunner.conf
 *
 * #5: try one directory up from the where the shared library or program is at, i.e.:
 *
 * /Users/andy/local/roadrunner.conf
 *
 * The conf file is just a plain text file of where each line may
 * be key / value std::pair separated by a :", i.e.
 *
 * KEY_NAME : Value Any line that does not match this format is ignored, and keys that are not found
 * are also ignored. Therefore, any line that does not start w* ith a word character is considered a
 * comment.
 *
 * All of the configuration managment functions are static method of the Config class, and all of
 * the configuration keys are static attributes * of the Config class, these are documented in the
 * Configuration Functions section.
 *
 * As all of the Config class methods are static, one never instantiates the Config class.
 */
    class RR_DECLSPEC Config {
    public:

        enum Keys {
            /**
             * perform conservation analysis.
             *
             * This causes a re-ordering of the species, so results generated
             * with this flag enabled can not be compared index wise to results
             * generated otherwise.
             *
             * currently only implemented with the C code generating model
             */
            LOADSBMLOPTIONS_CONSERVED_MOIETIES = 0,

            /**
             * Should the model be recompiled?
             * The LLVM ModelGenerator maintins a hash table of currently running
             * models. If this flag is NOT set, then the generator will look to see
             * if there is already a running instance of the given model and
             * use the generated code from that one.
             *
             * If only a single instance of a model is run, there is no
             * need to cache the models, and this can safetly be enabled,
             * realizing some performance gains.
             */
            LOADSBMLOPTIONS_RECOMPILE,

            /**
             * If this is set, then a read-only model is generated. A read-only
             * model can be simulated, but no code is generated to set model
             * values, i.e. parameters, amounts, values, etc...
             *
             * It takes a finite amount of time to generate the model value setting
             * functions, and if they are not needed, one may see some performance
             * gains, especially in very large models.
             *
             * A read-only model has no mutable initial conditions: when this is set,
             * LOADSBMLOPTIONS_MUTABLE_INITIAL_CONDITIONS is ignored.
             */
            LOADSBMLOPTIONS_READ_ONLY,

            /**
             * Generate accessor functions to allow changing of initial
             * conditions.
             */
            LOADSBMLOPTIONS_MUTABLE_INITIAL_CONDITIONS,

            /**
             * GVN - This pass performs global value numbering and redundant load
             * elimination cotemporaneously.
             */
            LOADSBMLOPTIONS_OPTIMIZE_GVN,

            /**
             * CFGSimplification - Merge basic blocks, eliminate unreachable blocks,
             * simplify terminator instructions, etc...
             */
            LOADSBMLOPTIONS_OPTIMIZE_CFG_SIMPLIFICATION,

            /**
             * InstructionCombining - Combine instructions to form fewer, simple
             * instructions. This pass does not modify the CFG, and has a tendency to make
             * instructions dead, so a subsequent DCE pass is useful.
             */
            LOADSBMLOPTIONS_OPTIMIZE_INSTRUCTION_COMBINING,

            /**
             * DeadInstElimination - This pass quickly removes trivially dead instructions
             * without modifying the CFG of the function.  It is a BasicBlockPass, so it
             * runs efficiently when queued next to other BasicBlockPass's.
             */
            LOADSBMLOPTIONS_OPTIMIZE_DEAD_INST_ELIMINATION,

            /**
             * DeadCodeElimination - This pass is more powerful than DeadInstElimination,
             * because it is worklist driven that can potentially revisit instructions when
             * their other instructions become dead, to eliminate chains of dead
             * computations.
             */
            LOADSBMLOPTIONS_OPTIMIZE_DEAD_CODE_ELIMINATION,

            /**
             * InstructionSimplifier - Remove redundant instructions.
             */
            LOADSBMLOPTIONS_OPTIMIZE_INSTRUCTION_SIMPLIFIER,

            /**
             * Use the LLVM MCJIT JIT engine.
             *
             * Defaults to false.
             *
             * The MCJIT is the new LLVM JIT engine, it is not as well tested as the
             * original JIT engine. Does NOT work on LLVM 3.1
             */
            LOADSBMLOPTIONS_USE_MCJIT,


            /**
             * The number of steps at which the output is sampled. The samples are evenly spaced.
             * When a simulation system calculates the data points to record, it will typically
             * divide the duration by the number of time steps. Thus, for X steps, the output
             * will have X+1 data rows.
             * see SimulateOptions::steps

             */

            SIMULATEOPTIONS_STEPS,

            /**
             * see SimulateOptions::duration
             */
            SIMULATEOPTIONS_DURATION,

            /**
             * see SimulateOptions::absolute
             */
            SIMULATEOPTIONS_ABSOLUTE,

            /**
             * see SimulateOptions::relative
             */
            SIMULATEOPTIONS_RELATIVE,

            /**
             * see SimulateOptions::STRUCTURED_RESULT
             */
            SIMULATEOPTIONS_STRUCTURED_RESULT,

            /**
             * Is the model a stiff system? setting this to stiff causes
             * RoadRunner to load a stiff solver which could potentially be
             * extremly slow
             * see SimulateOptions::STIFF
             */
            SIMULATEOPTIONS_STIFF,

            /**
             * The MULTI_STEP option tells the solver to take a series of internal steps
             * and then return the solution at the point reached by that step.
             *
             * In simulate, this option will likely be slower than normal mode,
             * but may be useful to monitor solutions as they are integrated.
             *
             * This is intended to be used in combination with the
             * IntegratorListener. It this option is set, and there is a
             * IntegratorListener set, RoadRunner::integrate will run the
             * integrator in a series of internal steps, and the listner
             * will by notified at each step.
             *
             * Highly Experimental!!!
             * see SimulateOptions::MULTI_STEP
             */
            SIMULATEOPTIONS_MULTI_STEP,

            /**
             * Do variable time step integration when using a deterministic
             * integrator
             */
            SIMULATEOPTIONS_DETERMINISTIC_VARIABLE_STEP,


            /**
             * Do variable time step integration when using stochastic
             * integrators.
             */
            SIMULATEOPTIONS_STOCHASTIC_VARIABLE_STEP,

            /**
             * Default integrator to use, currently supports a std::string of "CVODE" or "Gillespie",
             * default is "CVODE"
             */
            SIMULATEOPTIONS_INTEGRATOR,

            /**
             * A user specified initial time step. If this is <=  0, the integrator
             * will attempt to determine a safe initial time stpe.
             *
             * Note, for each number of steps given to RoadRunner::simulate or RoadRunner::oneStep,
             * the internal integrator may take many many steps to reach one of the external time
             * steps. This value specifies an initial value for the internal integrator
             * time step.
             * see SimulateOptions::initialTimeStep
             */
            SIMULATEOPTIONS_INITIAL_TIMESTEP,

            /**
             * Specfify The Minimum Time Step That The Internal Integrator
             * Will Use. Uses Integrator Estimated Value If <= 0.
             * see SimulateOptions::minumumTimeStep
             */
            SIMULATEOPTIONS_MINIMUM_TIMESTEP,

            /**
             * Specify The Maximum Time Step Size That The Internal Integrator
             * Will Use. Uses Integrator Estimated Value If <= 0.
             * see SimulateOptions::maximumTimeStep
             */
            SIMULATEOPTIONS_MAXIMUM_TIMESTEP,

            /**
             * Specify The Maximum Number Of Steps The Internal Integrator Will Use
             * Before Reaching The User Specified Time Span. Uses The Integrator
             * Default Value If <= 0.
             * see SimulateOptions::maximumNumSteps
             */
            SIMULATEOPTIONS_MAXIMUM_NUM_STEPS,

            /**
             * Disable SBML conserved moiety warnings.
             *
             * this disables warnings based on the following bitfields:
             *
             * ROADRUNNER_DISABLE_WARNINGS_STEADYSTATE: disable the warning in
             * RoadRunner::steadyState about possible singular jacobian.
             *
             * ROADRUNNER_DISABLE_WARNINGS_CONSERVED_MOIETY: disable the
             * conserved moieties warning if enabled when loading a sbml document.
             */
            ROADRUNNER_DISABLE_WARNINGS,

            /**
             * RoadRunner by default dynamically generates accessor properties
             * for all sbml symbol names on the model object when it is retrieved
             * in Python. This feature is very nice for interactive use, but
             * can slow things down. If this feature is not needed, it
             * can be disabled here.
             */
            ROADRUNNER_DISABLE_PYTHON_DYNAMIC_PROPERTIES,


            /**
             * a hex value consisting of a combination of the following values:
             *
             * IdCheckON         0x01
             * IdCheckOFF        0xfe
             * SBMLCheckON       0x02
             * SBMLCheckOFF      0xfd
             * SBOCheckON        0x04
             * SBOCheckOFF       0xfb
             * MathCheckON       0x08
             * MathCheckOFF      0xf7
             * UnitsCheckON      0x10
             * UnitsCheckOFF     0xef
             * OverdeterCheckON  0x20
             * OverdeterCheckOFF 0xdf
             * PracticeCheckON   0x40
             * PracticeCheckOFF  0xbf
             * AllChecksON       0x7f
             *
             * The default value is AllChecksON & UnitsCheckOFF
             */
            SBML_APPLICABLEVALIDATORS,

            /**
             * default step size for Jabobian finite differece calculations
             */
            ROADRUNNER_JACOBIAN_STEP_SIZE,

            /**
             * A bitfield (unsigned integer) consisting of the values in
             * SelectionRecord::SelectionType.
             *
             * This value determines which values of the model are reset
             * to their current initial values.
             *
             * Current valid values can be a combination of:
             *
             * SelectionRecord::SelectionType::TIME,
             * SelectionRecord::SelectionType::RATE,
             * SelectionRecord::SelectionType::BOUNDARY,
             * SelectionRecord::SelectionType::FLOATING,
             * SelectionRecord::SelectionType::GLOBAL_PARAMETER,
             * SelectionRecord::SelectionType::CONSREVED_MOIETY,
             * SelectionRecord::SelectionType::COMPARTMENT,
             * SelectionRecord::SelectionType::ALL.
             *
             * Note, if RATE is specified, this will cause all global parameters
             * defined by rate rules to be reset, even if GLOBAL_PARAMETER is NOT
             * specified.
             *
             * The default value is TIME | RATE | FLOATING
             */
            MODEL_RESET,

            /**
             * The minumum absolute error that the CVODE integrator supports
             * in order to to pass the sbml test suite using the default integtator.
             *
             * If a test suite config file is loaded, and the relative error is
             * higher than CVODE_MIN_ABSOLUTE, it should be lowered to CVODE_MIN_ABSOLUTE.
             */
            CVODE_MIN_ABSOLUTE,

            /**
             * The minumum relative error that the CVODE integrator supports
             * in order to to pass the sbml test suite using the default integtator.
             *
             * If a test suite config file is loaded, and the relative error is
             * higher than CVODE_MIN_RELATIVE, it should be lowered to CVODE_MIN_RELATIVE.
             */
            CVODE_MIN_RELATIVE,

            /**
             * make a copy of the simulation result in Python.
             */
            SIMULATEOPTIONS_COPY_RESULT,

            /**
             * Flag for starting steady state analysis with simulation.
             */
            STEADYSTATE_PRESIMULATION,

            /**
             * Maximum number of steps that can be taken for presimulation before steady state analysis.
             */
            STEADYSTATE_PRESIMULATION_MAX_STEPS,

            /**
             * End time for presimulation steady state analysis.
             */
            STEADYSTATE_PRESIMULATION_TIME,

            /**
             * Flag for using steady state approximation routine when steady state solver fails.
             */
            STEADYSTATE_APPROX,

            /**
             * Tolerance for steady state approximation routine.
             */
            STEADYSTATE_APPROX_TOL,

            /**
             * Maximum number of steps that can be taken for steady state approximation routine.
             */
            STEADYSTATE_APPROX_MAX_STEPS,

            /**
             * End time for steady state approximation routine.
             */
            STEADYSTATE_APPROX_TIME,

            /**
             * Specifies the relative tolerance.
             */
            STEADYSTATE_RELATIVE,

            /**
             * Maximum number of steps for steady state solvers.
             */
            STEADYSTATE_MAXIMUM_NUM_STEPS,

            /**
             * Minimum damping factor for steady state solvers.
             */
            STEADYSTATE_MINIMUM_DAMPING,

            /**
             * Switches on Broyden method.
             */
            STEADYSTATE_BROYDEN,

            /**
             * Specifies linearity of the problem.
             */
            STEADYSTATE_LINEARITY,

            /**
             * Determines the mode that the RoadRunner Jacobian calculations will be
             * be performed in.  The Jacobian can be calculated either with respect to
             * amounts or concentrations. Default is concentrations.
             *
             * This can be either ROADRUNNER_JACOBIAN_MODE_AMOUNTS or
             * ROADRUNNER_JACOBIAN_MODE_CONCENTRATIONS.
             */
            ROADRUNNER_JACOBIAN_MODE,

            /**
             * Directory path where roadrunner should store temp files. If empty, the
             * system specified temp dir is used. Paths may have enviormnent variables, i.e.
             * ${HOME}/tmp
             *
             * May have environment variables contained in the path.
             * On Unix, a tilde as first character in the path is
             * replaced with the path to user's home directory.
             */
            TEMP_DIR_PATH,

            /**
             * Path to where the logger should write a roadrunner log file. If no path
             * is specified, the log file will be written as a "roadrunner.log" in the
             * temp dir.
             *
             * May have environment variables contained in the path.
             * On Unix, a tilde as first character in the path is
             * replaced with the path to user's home directory.
             */
            LOGGER_LOG_FILE_PATH,


            /**
             * Seed for random numbers, should be a integer.
             *
             * If this value is negative, then the system time is used
             * for the random seed.
             */
            RANDOM_SEED,
            /**
             * use new numpy arrays with row/column names
             * experimental
             */
            PYTHON_ENABLE_NAMED_MATRIX,


            /**
             * cache llvm symbols durring sbml compilation.
             */
            LLVM_SYMBOL_CACHE,


            /**
             * optimize reaction rate selection durring integration.
             */
            OPTIMIZE_REACTION_RATE_SELECTION,


            /**
             * Relax SBML restrictions.
             *
             * Allows some idiosyncrasies of e.g. JDesigner that libSBML does not
             * officially support. See:
             * https://groups.google.com/forum/#!topic/sbml-discuss/u3NK14RUHvE
             *
             * Specifics: allows use time in user-defined functions, allows use of
             * booleans in scalars
             */
            LOADSBMLOPTIONS_PERMISSIVE,


            /**
             * Set the maximum number of rows in the output matrix.
             *
             * When simulate is called with variable stepping and tight
             * tolerances the resulting output matrix will be very large.
             * This setting cuts off the computation after a certain number
             * of rows are reached.
             */
            MAX_OUTPUT_ROWS,


            /**
             * Enable or disable steady state calculations when a model contains events
             *
             * If true, steady state calculations will be carried out irrespective of
             * whether events are present or not.
             *
             * If false, steady state calculations will not be carried out in the
             * presence of events.
             */
            ALLOW_EVENTS_IN_STEADY_STATE_CALCULATIONS,


           /**
            * Set the max number of events that can fire in a single timestep
            *
            * It is possible for events at a single time step to trigger even more events.
            * This is usually due to a botched design that leads to an infinite loop, so
            * this setting cuts that off after a reasonable number of loops.
            * 
            * However, if you have a model that is actually supposed to cascade for an
            * indefinite number of loops, set this value to -1, and the events will
            * be allowed to cascade indefinitely.
            */
            MAX_EVENT_CASCADE,


           /*
            * Turn on SBML file validation during model regeneration after model editing
            *
            */
            VALIDATION_IN_REGENERATION,

            /*
            * If outputting to a file in simulate(), write to the output every k rows of data
            * is generated. Increase this for better speed and decrease to save memory.
            */
            K_ROWS_PER_WRITE,

            /**
             * An enum value that indicates which
             * llvm JIT compiler is being used.
             */
            LLVM_BACKEND,

            /**
             * Optimization level when using LLJit.
             * Either NONE, LESS, DEFAULT or AGGRESSIVE.
             * Defaults to NONE.
             * In our tests, non-NONE optimization levels roughly doubled the model compilation time, with zero simulation speedup in most situations.  In some cases, Gillespie runs were slightly faster, but not enough to warrant a higher default optimization level.
             */
            LLJIT_OPTIMIZATION_LEVEL,

            /**
             * How many threads to use when building
             * models with LLJit. 0 compiles on the calling thread
             * without a thread pool.
             * Defaults to 0.
             * Roadrunner's current architecture uses exactly one LLVM 'IR module', which are the elements used in LLJIT's parallelization when this value is >1.  '0' means 'compile on the calling thread', and in our tests, this was 5-35% faster than splitting this off to a separate thread, which happens when LLJIT_NUM_THREADS is 1 or more.
             */
            LLJIT_NUM_THREADS,

            /**
             * The flux threshold when calculating the scaled control coefficients of fluxes.
             */
            METABOLIC_CONTROL_ANALYSIS_FLUX_THRESHOLD,

            /**
             * The differential step size when calculating the scaled control coefficients of fluxes.
             */
            METABOLIC_CONTROL_ANALYSIS_DIFFERENTIAL_STEP_SIZE,

            /**
             * The differential step size when calculating the scaled control coefficients of fluxes.
             */
            METABOLIC_CONTROL_ANALYSIS_STEADY_STATE_THRESHOLD,

            /**
             * Return freed heap memory to the operating system after a model
             * has been compiled, by calling malloc_trim(0).
             * Only has an effect with glibc, and is ignored elsewhere.
             * It is a setting of the whole process, and it takes time that
             * grows with the size of the heap, so it is off (false) by default.
             */
            MALLOC_TRIM_AFTER_LOAD,

            /**
             * The largest formulas that may be written to solve algebraic rules
             * that have to be solved together and have a coefficient that can
             * change (such as a parameter), counted as the number of nodes:
             * every number, symbol and operator. Such rules are solved with
             * Cramer's rule, whose formulas can grow with the factorial of the
             * number of rules, and a model whose formulas would be bigger is
             * refused when it loads. Rules whose coefficients are all plain
             * numbers are never limited. Bigger formulas take longer to load
             * and to simulate. 0 means no limit.
             */
            ALGEBRAIC_RULE_MAX_FORMULA_SIZE,

            /**
             * The absolute step of the finite differences of the metabolic
             * control analysis where the value differentiated by is zero, or
             * so close to it that the relative step (diffStepSize times the
             * value) is below 1e-12. It should be small compared to the scale
             * on which the rates change with that value, and large enough
             * that the change in the rates is not lost to roundoff. Must be a
             * positive, finite, normal number, and other values are refused.
             * A step that is too small for the model is accepted, and can give
             * a wrong derivative, often zero, without any warning. 1.5e-8 by
             * default.
             */
            METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE,

            /**
             * Needs to be the last item in the enum, no mater how many
             * other items are added, this is used internally to create
             * a static array.
             */
            CONFIG_END
        };

        enum LLVM_BACKEND_VALUES {
            MCJIT = 0,
            LLJIT,
//        LAZYJIT = (0x1 << 0),
        };

        // maps to
        enum LLJIT_OPTIMIZATION_LEVELS {
            NONE = 0,
            LESS,
            DEFAULT,
            AGGRESSIVE
        };

        enum ROADRUNNER_DISABLE_WARNINGS_VALUES {
            ROADRUNNER_DISABLE_WARNINGS_STEADYSTATE = (0x1 << 0),  // => 0b00000001
            ROADRUNNER_DISABLE_WARNINGS_CONSERVED_MOIETY = (0x1 << 1)   // => 0b00000010
        };


        enum ROADRUNNER_JACOBIAN_MODE_VALUES {
            ROADRUNNER_JACOBIAN_MODE_AMOUNTS = 0,
            ROADRUNNER_JACOBIAN_MODE_CONCENTRATIONS
        };

        /**
         * read the config value as a std::string.
         */
        static std::string getString(Keys);

        /**
         * read the config value as an integer.
         */
        static int getInt(Keys);

        static bool getBool(Keys);

        /**
         * read the config value as a double.
         */
        static double getDouble(Keys);

        /**
         * If a config file was found in one of the above locations, its full path is returned here.
         * Otherwise, if no file was found, an empty std::string is returned.
         */
        static std::string getConfigFilePath();

        /**
         * set the value of a config key.
         * note, this value is only used in any new objects created after it has been set.
         */

        static void setValue(Keys, Setting value);

        //static void setValues(const std::vector<Keys> keys, const std::vector<Setting> values);

        static Setting getValue(Keys);

        /**
         * Reset every key to its compiled-in default value. The configuration file
         * is not read again, now or later.
         */
        static void resetToDefaults();

        /**
         * Read all of the values stored in a configuration file and set all the keys
         * to these values.
         */
        static void readConfigFile(const std::string &path);

        /**
         * write the currently set configuration values to a config file. The contents of the
         * file are cleared and the new values written.
         */
        static void writeConfigFile(const std::string &path);

        static Keys stringToKey(const std::string &key);

        static std::vector<std::string> getKeyList();

    };

} /* namespace rr */

#endif /* RRCONFIG_H_ */
