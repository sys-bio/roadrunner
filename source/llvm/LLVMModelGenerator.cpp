/*
 * LLVMModelGenerator.cpp
 *
 * Created on: Jun 3, 2013
 *
 * Author: Andy Somogyi,
 *     email decode: V1 = "."; V2 = "@"; V3 = V1;
 *     andy V1 somogyi V2 gmail V3 com
 */
#pragma hdrstop

#define NOMINMAX

#include "LLVMModelGenerator.h"
#include "LLVMExecutableModel.h"
#include "ModelGeneratorContext.h"
#include "LLVMIncludes.h"
#include "JitFactory.h"
#include "ModelResources.h"
#include "Random.h"
#include "JacobianSparsity.h"
#include <chrono>
#include <algorithm>
#include <limits>
#include <rrLogger.h>
#include <rrUtils.h>
#include <Poco/Mutex.h>
#include <rrConfig.h>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

#ifdef _MSC_VER
#pragma warning(disable: 4146)
#pragma warning(disable: 4141)
#pragma warning(disable: 4267)
#pragma warning(disable: 4624)
#endif

#include "llvm/Object/ObjectFile.h"
#include "llvm/LLVMExecutableModel.h"
#include "llvm/MCJit.h"

#include "llvm/LLJit.h"


#ifdef _MSC_VER
#pragma warning(default: 4146)
#pragma warning(default: 4141)
#pragma warning(default: 4267)
#pragma warning(default: 4624)
#endif


using rr::Logger;
using rr::getLogger;
using rr::ExecutableModel;
using rr::LoadSBMLOptions;
using rr::Compiler;
using llvm::Function;

namespace rrllvm {

    typedef std::weak_ptr<ModelResources> WeakModelResourcesPtr;
    typedef std::shared_ptr<ModelResources> SharedModelResourcesPtr;
    typedef std::unordered_map<std::string, WeakModelResourcesPtr> ModelResourcesPtrMap;

    static Poco::Mutex cachedModelsMutex;
    static ModelResourcesPtrMap cachedModelResources;

    /**
     * Calls malloc_trim(0) when it goes out of scope, if Config::MALLOC_TRIM_AFTER_LOAD
     * is set. Declare it before the ModelGeneratorContext, so that it runs after the
     * context has been destroyed. Does nothing unless the C library is glibc.
     */
    struct TrimHeapOnExit {
        ~TrimHeapOnExit() {
#if defined(__linux__) && defined(__GLIBC__)
            if (rr::Config::getValue(rr::Config::MALLOC_TRIM_AFTER_LOAD).getAs<bool>()) {
                malloc_trim(0);
            }
#endif
        }
    };

    inline void codeGeneration(ModelGeneratorContext& context, std::uint32_t options);

    inline ModelGeneratorContext
        createModelGeneratorContext(const libsbml::SBMLDocument* sbml, std::uint32_t options);

    inline LLVMModelData* codeGenAddModuleAndMakeModelData(
        ModelGeneratorContext* modelGeneratorContext,
        std::shared_ptr<ModelResources>& modelResources,
        std::uint32_t options);
    /**
     * copy the cached model fields between a cached model, and a
     * executable model.
     *
     * We don't want to have ExecutableModel inherit from CahcedModel
     * because they do compleltly different things, and have completly
     * differnt deletion semantics
     */
     // this is not used anywhere -- delete??.
    template<typename a_type, typename b_type>
    void copyCachedModel(a_type* src, b_type* dst) {
        dst->symbols = src->symbols;
        dst->context = src->context;
        dst->executionEngine = src->executionEngine;
        dst->errStr = src->errStr;

        dst->evalInitialConditionsPtr = src->evalInitialConditionsPtr;
        dst->evalReactionRatesPtr = src->evalReactionRatesPtr;
        dst->getBoundarySpeciesAmountPtr = src->getBoundarySpeciesAmountPtr;
        dst->getFloatingSpeciesAmountPtr = src->getFloatingSpeciesAmountPtr;
        dst->getBoundarySpeciesConcentrationPtr = src->getBoundarySpeciesConcentrationPtr;
        dst->getFloatingSpeciesConcentrationPtr = src->getFloatingSpeciesConcentrationPtr;
        dst->getCompartmentVolumePtr = src->getCompartmentVolumePtr;
        dst->getGlobalParameterPtr = src->getGlobalParameterPtr;
        dst->evalRateRuleRatesPtr = src->evalRateRuleRatesPtr;
        dst->getEventTriggerPtr = src->getEventTriggerPtr;
        dst->getEventPriorityPtr = src->getEventPriorityPtr;
        dst->getEventDelayPtr = src->getEventDelayPtr;
        dst->eventTriggerPtr = src->eventTriggerPtr;
        dst->eventAssignPtr = src->eventAssignPtr;
        dst->getPiecewiseTriggerPtr = src->getPiecewiseTriggerPtr;
        dst->getBooleanLeafPtr = src->getBooleanLeafPtr;
        dst->getBooleanLeafDifferencePtr = src->getBooleanLeafDifferencePtr;
        dst->evalVolatileStoichPtr = src->evalVolatileStoichPtr;
        dst->resetRateRuleStoichPtr = src->resetRateRuleStoichPtr;
        dst->evalConversionFactorPtr = src->evalConversionFactorPtr;
    }

    inline void codeGeneration(ModelGeneratorContext& context, std::uint32_t options) {
        EvalInitialConditionsCodeGen(context).createFunction();
        EvalReactionRatesCodeGen(context).createFunction();
        GetBoundarySpeciesAmountCodeGen(context).createFunction();
        GetFloatingSpeciesAmountCodeGen(context).createFunction();
        GetBoundarySpeciesConcentrationCodeGen(context).createFunction();
        GetFloatingSpeciesConcentrationCodeGen(context).createFunction();
        GetCompartmentVolumeCodeGen(context).createFunction();
        GetGlobalParameterCodeGen(context).createFunction();
        EvalRateRuleRatesCodeGen(context).createFunction();
        GetEventTriggerCodeGen(context).createFunction();
        GetEventPriorityCodeGen(context).createFunction();
        GetEventDelayCodeGen(context).createFunction();
        EventTriggerCodeGen(context).createFunction();
        EventAssignCodeGen(context).createFunction();
        GetPiecewiseTriggerCodeGen(context).createFunction();
        GetBooleanLeafCodeGen(context).createFunction();
        GetBooleanLeafDifferenceCodeGen(context).createFunction();
        EvalVolatileStoichCodeGen(context).createFunction();
        ResetRateRuleStoichCodeGen(context).createFunction();
        EvalConversionFactorCodeGen(context).createFunction();

        Function* setBoundarySpeciesAmountIR = nullptr;
        Function* setBoundarySpeciesConcentrationIR;
        Function* setFloatingSpeciesConcentrationIR = nullptr;
        Function* setCompartmentVolumeIR = nullptr;
        Function* setFloatingSpeciesAmountIR = nullptr;
        Function* setGlobalParameterIR = nullptr;
        Function* getFloatingSpeciesInitConcentrationsIR = nullptr;
        Function* setFloatingSpeciesInitConcentrationsIR = nullptr;
        Function* getFloatingSpeciesInitAmountsIR = nullptr;
        Function* setFloatingSpeciesInitAmountsIR = nullptr;
        Function* getBoundarySpeciesInitConcentrationsIR = nullptr;
        Function* setBoundarySpeciesInitConcentrationsIR = nullptr;
        Function* getBoundarySpeciesInitAmountsIR = nullptr;
        Function* setBoundarySpeciesInitAmountsIR = nullptr;
        Function* getCompartmentInitVolumesIR = nullptr;
        Function* setCompartmentInitVolumesIR = nullptr;
        Function* getGlobalParameterInitValueIR = nullptr;
        Function* setGlobalParameterInitValueIR = nullptr;
        if (options & LoadSBMLOptions::READ_ONLY) {
            setBoundarySpeciesAmountIR = nullptr;
            setBoundarySpeciesConcentrationIR = nullptr;
            setFloatingSpeciesConcentrationIR = nullptr;
            setCompartmentVolumeIR = nullptr;
            setFloatingSpeciesAmountIR = nullptr;
            setGlobalParameterIR = nullptr;
        }
        else {
            setBoundarySpeciesAmountIR =
                SetBoundarySpeciesAmountCodeGen(context).createFunction();

            setBoundarySpeciesConcentrationIR =
                SetBoundarySpeciesConcentrationCodeGen(context).createFunction();

            setFloatingSpeciesConcentrationIR =
                SetFloatingSpeciesConcentrationCodeGen(context).createFunction();

            setCompartmentVolumeIR =
                SetCompartmentVolumeCodeGen(context).createFunction();

            setFloatingSpeciesAmountIR =
                SetFloatingSpeciesAmountCodeGen(context).createFunction();

            setGlobalParameterIR =
                SetGlobalParameterCodeGen(context).createFunction();
        }

        if (options & LoadSBMLOptions::MUTABLE_INITIAL_CONDITIONS) {
            getFloatingSpeciesInitConcentrationsIR =
                GetFloatingSpeciesInitConcentrationCodeGen(context).createFunction();
            setFloatingSpeciesInitConcentrationsIR =
                SetFloatingSpeciesInitConcentrationCodeGen(context).createFunction();

            getFloatingSpeciesInitAmountsIR =
                GetFloatingSpeciesInitAmountCodeGen(context).createFunction();
            setFloatingSpeciesInitAmountsIR =
                SetFloatingSpeciesInitAmountCodeGen(context).createFunction();

            getBoundarySpeciesInitConcentrationsIR =
                GetBoundarySpeciesInitConcentrationCodeGen(context).createFunction();
            setBoundarySpeciesInitConcentrationsIR =
                SetBoundarySpeciesInitConcentrationCodeGen(context).createFunction();

            getBoundarySpeciesInitAmountsIR =
                GetBoundarySpeciesInitAmountCodeGen(context).createFunction();
            setBoundarySpeciesInitAmountsIR =
                SetBoundarySpeciesInitAmountCodeGen(context).createFunction();

            getCompartmentInitVolumesIR =
                GetCompartmentInitVolumeCodeGen(context).createFunction();
            setCompartmentInitVolumesIR =
                SetCompartmentInitVolumeCodeGen(context).createFunction();

            getGlobalParameterInitValueIR =
                GetGlobalParameterInitValueCodeGen(context).createFunction();
            setGlobalParameterInitValueIR =
                SetGlobalParameterInitValueCodeGen(context).createFunction();
        }
        else {
            getFloatingSpeciesInitConcentrationsIR = nullptr;
            setFloatingSpeciesInitConcentrationsIR = nullptr;
            getFloatingSpeciesInitAmountsIR = nullptr;
            setFloatingSpeciesInitAmountsIR = nullptr;
            getBoundarySpeciesInitConcentrationsIR = nullptr;
            setBoundarySpeciesInitConcentrationsIR = nullptr;
            getBoundarySpeciesInitAmountsIR = nullptr;
            setBoundarySpeciesInitAmountsIR = nullptr;
            setCompartmentInitVolumesIR = nullptr;
            getCompartmentInitVolumesIR = nullptr;
            getGlobalParameterInitValueIR = nullptr;
            setGlobalParameterInitValueIR = nullptr;
        }

    }

    /**
     * @brief collect a few essential calls for creating a model into a function
     * @details these operations are required in multiple places and so they are
     * factored out into a single function.
     */
    LLVMModelData* codeGenAddModuleAndMakeModelData(
        ModelGeneratorContext* modelGeneratorContext,
        std::shared_ptr<ModelResources>& modelResources,
        std::uint32_t options) {

        // Do all code generation here. This populates the IR module representing
        // this sbml model.
        codeGeneration(*modelGeneratorContext, options);

        /**
         * Adds the module and context which is owned by the Jit
         * to the developing LLVM IR module.
         * In some Jit's (MCJit), this also triggers llvm IR optimization
         */
        modelGeneratorContext->getJitNonOwning()->addModule();

        // models made later from these resources (see createModel) need the same number
        modelResources->numPiecewiseTriggers = modelGeneratorContext->getNumPiecewiseTriggers();
        modelResources->numBooleanLeaves = modelGeneratorContext->getNumBooleanLeaves();

        {
            auto start = std::chrono::steady_clock::now();
            modelResources->jacobianStructure = JacobianSparsity::analyze(
                    *modelGeneratorContext->getModel(), modelGeneratorContext->getModelDataSymbols(),
                    options & LoadSBMLOptions::CONSERVED_MOIETIES);
            const JacobianStructure &js = modelResources->jacobianStructure;
            rrLog(Logger::LOG_DEBUG) << "Jacobian structure in "
                                     << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                                     << " s: " << (js.available() ? std::to_string(js.jacobian.nnz()) + " nonzeros, " +
                                                                    std::to_string(js.numColors) + " colors"
                                                                  : js.unavailableReason);
        }

        LLVMModelData* modelData = createModelData(modelGeneratorContext->getModelDataSymbols(),
            modelGeneratorContext->getRandom(), modelResources->numPiecewiseTriggers, modelResources->numBooleanLeaves);

        uint llvmsize = ModelDataIRBuilder::getModelDataSize(
            modelGeneratorContext->getJitNonOwning()->getModuleNonOwning(),
            modelGeneratorContext->getJitNonOwning()->getDataLayout()
        );

        if (llvmsize != modelData->size) {
            std::stringstream s;

            s << "LLVM Model Data size " << llvmsize << " is different from " <<
                "C++ size of LLVM ModelData, " << modelData->size;

            LLVMModelData_free(modelData);

            rrLog(Logger::LOG_FATAL) << s.str();

            throw_llvm_exception(s.str());
        }

        modelGeneratorContext->getJitNonOwning()->mapLLVMGeneratedFunctionsToSymbols(modelResources.get(), options);


        return modelData;

    }

    ExecutableModel*
        LLVMModelGenerator::regenerateModel(rr::ExecutableModel* oldModel, libsbml::SBMLDocument* doc, uint options)
    {
        SharedModelResourcesPtr modelResources = std::make_shared<ModelResources>();

        TrimHeapOnExit trimHeapOnExit;
        ModelGeneratorContext modelGeneratorContext(doc, options, JitFactory::makeJitEngine(options));

        char* docSBML = doc->toSBML();
        std::string sbmlMD5 = rr::getSBMLMD5(std::string((const char*)docSBML), (int)options);
        if (modelResources->sbmlMD5.empty()) {
            modelResources->sbmlMD5 = sbmlMD5;
        }
        modelGeneratorContext.getJitNonOwning()->setModuleIdentifier(sbmlMD5);

        free(docSBML);

        LLVMModelData* modelData = codeGenAddModuleAndMakeModelData(&modelGeneratorContext, modelResources, options);

        // * MOVE * the bits over from the context to the exe model.
        modelGeneratorContext.transferObjectsToResources(modelResources);
        LLVMExecutableModel* newModel = new LLVMExecutableModel(modelResources, modelData);

        if (oldModel) {
            // the stored SBML document only has initial values, not current values,
            // so copy all current values to the new model.

            std::vector<std::string> newSymbols = newModel->getRateRuleSymbols();

            // Species whose value is derived from a conserved-moiety total (see
            // LLVMExecutableModel::setFloatingSpeciesAmounts) must be transferred
            // after every other floating species: setting one of them shifts the
            // conserved total by the difference from its currently derived value,
            // which is only correct once the other species in that conservation
            // law hold their transferred values rather than the new model's
            // freshly-generated init values.
            auto transferFloatingSpecies = [&](int i, const std::string& id) {
                double value = 0;
                oldModel->getFloatingSpeciesAmounts(1, &i, &value);
                try {
                    newModel->setValue(id, value);
                }
                catch (const exception& e) {
                    rrLog(Logger::LOG_WARNING) << "regenerateModel: failed to transfer current "
                        "value for floating species '" << id << "' (value " << value
                        << "): " << e.what();
                }
            };

            std::vector<int> deferredConservedMoietySpecies;

            for (int i = 0; i < oldModel->getNumFloatingSpecies(); i++) {
                std::string id = oldModel->getFloatingSpeciesId(i);
                int index = newModel->getFloatingSpeciesIndex(id);

                if (index >= 0) {
                    // new model has this species
                    bool isCM = newModel->symbols->isConservedMoietySpecies(id);
                    if (isCM) {
                        deferredConservedMoietySpecies.push_back(i);
                        continue;
                    }
                    transferFloatingSpecies(i, id);
                }
            }

            for (int i : deferredConservedMoietySpecies) {
                transferFloatingSpecies(i, oldModel->getFloatingSpeciesId(i));
            }


            for (int i = 0; i < oldModel->getNumBoundarySpecies(); i++) {
                std::string id = oldModel->getBoundarySpeciesId(i);
                int index = newModel->getBoundarySpeciesIndex(id);

                if (index >= 0) {
                    // new model has this species
                    double value = 0;
                    oldModel->getBoundarySpeciesAmounts(1, &i, &value);
                    try {
                        newModel->setValue(id, value);
                    }
                    catch (const exception& e) {
                        rrLog(Logger::LOG_WARNING) << "regenerateModel: failed to transfer current "
                            "value for boundary species '" << id << "' (value " << value
                            << "): " << e.what();
                    }
                }

            }


            for (int i = 0; i < oldModel->getNumCompartments(); i++) {
                std::string id = oldModel->getCompartmentId(i);
                int index = newModel->getCompartmentIndex(id);

                if (index >= 0) {
                    // new model has this compartment
                    double value = 0;
                    oldModel->getCompartmentVolumes(1, &i, &value);
                    try {
                        newModel->setValue(id, value);
                    }
                    catch (const exception& e) {
                        rrLog(Logger::LOG_WARNING) << "regenerateModel: failed to transfer current "
                            "value for compartment '" << id << "' (value " << value
                            << "): " << e.what();
                    }
                }

            }

            for (int i = 0; i < oldModel->getNumGlobalParameters(); i++) {
                std::string id = oldModel->getGlobalParameterId(i);
                int index = newModel->getGlobalParameterIndex(id);

                if (index >= 0 && index < newModel->modelData->numInitGlobalParameters) {
                    // new model has this parameter
                    double value = 0;
                    oldModel->getGlobalParameterValues(1, &i, &value);
                    try {
                        newModel->setValue(id, value);
                    }
                    catch (const exception& e) {
                        rrLog(Logger::LOG_WARNING) << "regenerateModel: failed to transfer current "
                            "value for global parameter '" << id << "' (value " << value
                            << "): " << e.what();
                    }
                }
            }

            //Copy any changed stoichiometries.  Make sure we know if we're in 'conserved moieties' mode.
            for (int r = 0; r < oldModel->getNumReactions(); r++) {
              string rID = oldModel->getReactionId(r);
              int new_r = newModel->getReactionIndex(rID);
              if (new_r < 0) continue;
              int s_max = oldModel->getNumIndFloatingSpecies();
              for (int s = 0; s < s_max; s++) {
                string sID = oldModel->getFloatingSpeciesId(s);
                int new_s = newModel->getFloatingSpeciesIndex(sID);
                if (new_s < 0) continue;
                if (new_s >= newModel->getNumIndFloatingSpecies()) continue;
                int oldIndex = oldModel->getStoichiometryIndex(sID, rID);
                int newIndex = newModel->getStoichiometryIndex(sID, rID);
                if (oldIndex < 0 || newIndex < 0) continue;
                try {
                    double stoich = oldModel->getStoichiometry(oldIndex);
                    newModel->setStoichiometry(newIndex, stoich);
                }
                catch (const exception& e) {
                    rrLog(Logger::LOG_WARNING) << "regenerateModel: failed to transfer current "
                        "stoichiometry value for species '" << sID << "' in reaction '" << rID
                        << "': " << e.what();
                }
              }
            }

            newModel->setTime(oldModel->getTime());
        }

        return newModel;
    }


    ExecutableModel* LLVMModelGenerator::createModel(const libsbml::SBMLDocument* sbml, const std::string& sbmlMD5, std::uint32_t options) {
        bool forceReCompile = options & LoadSBMLOptions::RECOMPILE;

        // if we force recompile, then we don't need to think
        // about locating a previously compiled model
        if (!forceReCompile) {
            // check for a cached copy

            SharedModelResourcesPtr sp;

            cachedModelsMutex.lock();

            // if count == 1, key is in map. Keys are unique so can only be 1 or 0.
            if (cachedModelResources.count(sbmlMD5) == 1) {
                // if key found, lock the weak pointer into shared pointer
                sp = cachedModelResources.at(sbmlMD5).lock();
            }

            cachedModelsMutex.unlock();

            // we could have recieved a bad ptr, a model could have been deleted,
            // in which case, we should have a bad ptr.

            if (sp) {
                rrLog(Logger::LOG_DEBUG) << "found a cached model for \"" << sbmlMD5 << "\"";
                return new LLVMExecutableModel(sp, createModelData(*sp->symbols, sp->random, sp->numPiecewiseTriggers, sp->numBooleanLeaves));
            }
            else {
                rrLog(Logger::LOG_DEBUG) << "no cached model found for " << sbmlMD5
                    << ", creating new one";
            }
        }

        SharedModelResourcesPtr modelResources = std::make_shared<ModelResources>();

        /**
         * The key of the model (see rr::getSBMLMD5) is used as the LLVM module name.
         * This facilitates object caching via SBMLModelObjectCache since
         * the LLVM module name is the key in the object map used to
         * cache the objects.
         */
        modelResources->sbmlMD5 = sbmlMD5;

        TrimHeapOnExit trimHeapOnExit;
        ModelGeneratorContext modelGeneratorContext(sbml, options, JitFactory::makeJitEngine(options));

        // name the llvm module
        modelGeneratorContext.getJitNonOwning()->setModuleIdentifier(sbmlMD5);

        // todo figure out whether the various bigs of codegen can be threadded?
        //  Or do things need to happen in a certain order?
        //
        LLVMModelData* modelData = codeGenAddModuleAndMakeModelData(
            &modelGeneratorContext, modelResources, options
        );

        // if anything up to this point throws an exception, thats OK, because
        // we have not allocated any memory yet that is not taken care of by
        // something else.
        // Now that everything that could have thrown would have thrown, we
        // can now create the model and set its fields.

        // * MOVE * the bits over from the context to the exe model.
        modelGeneratorContext.transferObjectsToResources(modelResources);

        if (!forceReCompile) {
            // check for a chached copy, another thread could have
            // created one while we were making ours...

            ModelResourcesPtrMap::const_iterator i;

            SharedModelResourcesPtr sp;

            cachedModelsMutex.lock();

            // whilst we have it locked, clear any expired ptrs
            for (ModelResourcesPtrMap::const_iterator j = cachedModelResources.begin();
                j != cachedModelResources.end();) {
                if (j->second.expired()) {
                    rrLog(Logger::LOG_DEBUG) <<
                        "removing expired model resource for hash " << sbmlMD5;

                    j = cachedModelResources.erase(j);
                }
                else {
                    ++j;
                }
            }

            if ((i = cachedModelResources.find(sbmlMD5)) == cachedModelResources.end()) {
                rrLog(Logger::LOG_DEBUG) << "could not find existing cached resource "
                    "for hash " << sbmlMD5 <<
                    ", inserting new resources into cache";

                cachedModelResources[sbmlMD5] = modelResources;
            }

            cachedModelsMutex.unlock();
        }

        return new LLVMExecutableModel(modelResources, modelData);
    }



    /************ LLVM Utility Functions, TODO: Move To Separate File ************/

    /**
     * C++ 11 style to_string for LLVM types
     */
    std::string to_string(const llvm::Value* value) {
        std::string str;
        llvm::raw_string_ostream stream(str);
        value->print(stream);
        return str;
    }

    LLVMModelData* createModelData(const rrllvm::LLVMModelDataSymbols& symbols, const Random* random, uint numPiecewiseTriggers, uint numBooleanLeaves) {
        uint modelDataBaseSize = sizeof(LLVMModelData);

        uint numIndCompartments = static_cast<uint>(symbols.getIndependentCompartmentSize());
        uint numIndFloatingSpecies = static_cast<uint>(symbols.getIndependentFloatingSpeciesSize());
        uint numIndBoundarySpecies = static_cast<uint>(symbols.getIndependentBoundarySpeciesSize());
        uint numIndGlobalParameters = static_cast<uint>(symbols.getIndependentGlobalParameterSize());

        uint numInitCompartments = static_cast<uint>(symbols.getInitCompartmentSize());
        uint numInitFloatingSpecies = static_cast<uint>(symbols.getInitFloatingSpeciesSize());
        uint numInitBoundarySpecies = static_cast<uint>(symbols.getInitBoundarySpeciesSize());
        uint numInitGlobalParameters = static_cast<uint>(symbols.getInitGlobalParameterSize());

        // no initial conditions for these
        uint numRateRules = static_cast<uint>(symbols.getRateRuleSize());
        uint numReactions = static_cast<uint>(symbols.getReactionSize());
        uint numMultiSpeciesReferences = static_cast<uint>(symbols.getMultiSpeciesReferenceSize());

        uint modelDataSize = modelDataBaseSize +
            sizeof(double) * (
                numIndCompartments +
                numInitCompartments +
                numInitFloatingSpecies +
                numIndBoundarySpecies +
                numInitBoundarySpecies +
                numIndGlobalParameters +
                numInitGlobalParameters +
                numReactions +
                numRateRules +
                numIndFloatingSpecies +
                numMultiSpeciesReferences +
                numMultiSpeciesReferences // multiSpeciesReferencesInitValues, same size
                );

        LLVMModelData* modelData = (LLVMModelData*)calloc(
            modelDataSize, sizeof(unsigned char));

        modelData->size = modelDataSize;
        modelData->numIndCompartments = numIndCompartments;
        modelData->numIndFloatingSpecies = numIndFloatingSpecies;
        modelData->numIndBoundarySpecies = numIndBoundarySpecies;
        modelData->numIndGlobalParameters = numIndGlobalParameters;

        modelData->numInitCompartments = numInitCompartments;
        modelData->numInitFloatingSpecies = numInitFloatingSpecies;
        modelData->numInitBoundarySpecies = numInitBoundarySpecies;
        modelData->numInitGlobalParameters = numInitGlobalParameters;

        modelData->numRateRules = numRateRules;
        modelData->numReactions = numReactions;
        modelData->numMultiSpeciesReferences = numMultiSpeciesReferences;
        modelData->numEvents = static_cast<uint>(symbols.getEventAttributes().size());
        modelData->numPiecewiseTriggers = numPiecewiseTriggers;
        modelData->numBooleanLeaves = numBooleanLeaves;
        modelData->booleanLeafRootDifferences = (double*)calloc(numBooleanLeaves, sizeof(double));
        std::fill_n(modelData->booleanLeafRootDifferences, numBooleanLeaves, std::numeric_limits<double>::quiet_NaN());

        // set the aliases to the offsets
        uint offset = 0;

        modelData->compartmentVolumesAlias = &modelData->data[offset];
        offset += numIndCompartments;

        modelData->initCompartmentVolumesAlias = &modelData->data[offset];
        offset += numInitCompartments;

        modelData->initFloatingSpeciesAmountsAlias = &modelData->data[offset];
        offset += numInitFloatingSpecies;

        modelData->boundarySpeciesAmountsAlias = &modelData->data[offset];
        offset += numIndBoundarySpecies;

        modelData->initBoundarySpeciesAmountsAlias = &modelData->data[offset];
        offset += numInitBoundarySpecies;

        modelData->globalParametersAlias = &modelData->data[offset];
        offset += numIndGlobalParameters;

        modelData->initGlobalParametersAlias = &modelData->data[offset];
        offset += numInitGlobalParameters;

        modelData->reactionRatesAlias = &modelData->data[offset];
        offset += numReactions;

        modelData->rateRuleValuesAlias = &modelData->data[offset];
        offset += numRateRules;

        modelData->floatingSpeciesAmountsAlias = &modelData->data[offset];
        offset += numIndFloatingSpecies;

        modelData->multiSpeciesReferencesAlias = &modelData->data[offset];
        offset += numMultiSpeciesReferences;

        modelData->multiSpeciesReferencesInitAlias = &modelData->data[offset];
        offset += numMultiSpeciesReferences;

        assert(modelDataBaseSize + offset * sizeof(double) == modelDataSize &&
            "LLVMModelData size not equal to base size + data");

        // allocate the stoichiometry matrix, and a second one with the same
        // sparsity pattern to hold the frozen initial values.
        const std::vector<uint>& stoichRowIndx = symbols.getStoichRowIndx();
        const std::vector<uint>& stoichColIndx = symbols.getStoichColIndx();
        std::vector<double> stoichValues(stoichRowIndx.size(), 0);

        modelData->stoichiometry = rr::csr_matrix_new(numIndFloatingSpecies, numReactions,
            stoichRowIndx, stoichColIndx, stoichValues);

        modelData->initStoichiometry = rr::csr_matrix_new(numIndFloatingSpecies, numReactions,
            stoichRowIndx, stoichColIndx, stoichValues);

        // make a copy of the random object
        modelData->random = random ? new Random(*random) : 0;

        return modelData;
    }

} /* namespace rrllvm */


