/*
 * LLVMModelData.h
 *
 *  Created on: Aug 8, 2013
 *      Author: andy
 */

#ifndef RRLLVMMODELDATA_H_
#define RRLLVMMODELDATA_H_

#include "rrSparse.h"
#include <string>
#include <ostream>

namespace rrllvm
{

#ifdef _MSC_VER
#pragma warning( push )
#pragma warning( disable : 4200 )
#endif

/**
 * A data structure that is that allows data to be exchanged
 * with running SBML models. In the case of CExecutableModels, A pointer to
 * this struct is given to the compiled shared library, and the C code
 * there modifies the buffers of this structure.
 *
 * There are some functions in ExecutableModel.h that manage ModelData
 * memory. These would have made more sense here, but in order to prevent
 * any issues with generated code interacting with them, they were placed
 * there.
 *
 * Basic Nomencalture
 * Compartments: A well stirred compartment which contains one or more species.
 * the volume of a compartment can change durring the course of a simulation.
 *
 * Floating Species: these are chemical species who's values (ammount / concentration)
 * change over time.
 *
 * Boundary Species: chemical species that who's values are fixed to their initial conditions,
 * these function as boundary conditions.
 *
 * @see ExecutableModel.h
 */
struct LLVMModelData
{
    /**
     * sizeof this struct, make sure we use the correct
     * size in LLVM land.
     */
    unsigned                            size;                             // 0

    unsigned                            flags;                            // 1

    /**
     * current time.
     */
    double                              time;                             // 2

    unsigned                            numIndCompartments;               // 3

    /**
     * The total ammounts of the independent floating species that don't have rules, i.e.
     * concentration * compartment volume.
     *
     * Note, the floating species consist of BOTH independent AND dependent
     * species. Indexes [0,numIndpendentSpecies) values are the indenpendent
     * species, other dependent species stored in RateRule block
     */
    unsigned                            numIndFloatingSpecies;            // 4

    /**
     * number of boundary species and boundary species concentrations.
     * units: either
     * Mass Percent = (Mass of Solute) / (Mass of Solution) x 100%
     * Volume Percent= (Volume of Solute) / (Volume of Solution) x 100%
     * Mass/Volume Percent= (Mass of Solute) / (Volume of Solution) x 100%
     */
    unsigned                            numIndBoundarySpecies;            // 5

    /**
     * number of global parameters
     */
    unsigned                            numIndGlobalParameters;           // 6


    /**
     * all rate rules are by definition dependent
     */
    unsigned                            numRateRules;                     // 7

    /**
     * number of reactions, same as ratesSize.
     * These are the calcuated reaction rates, not the
     * species rates.
     */
    unsigned                            numReactions;                     // 8

    unsigned                            numInitCompartments;              // 9
    unsigned                            numInitFloatingSpecies;           // 10
    unsigned                            numInitBoundarySpecies;           // 11
    unsigned                            numInitGlobalParameters;          // 12

    /**
     * stoichiometry matrix
     */
    rr::csr_matrix*                     stoichiometry;                    // 13

    /**
     * The rrllvm::Random class holds a RNG and caches random distributions
     * used by the distrib package.
     */
    class Random*                       random;                           // 14


    //Event stuff
    unsigned                            numEvents;                        // 15

    //Piecewise triggers that get treated like events for rootfinding purposes.
    unsigned                            numPiecewiseTriggers;             // 16

    //Event trigger leaves that get treated like events for rootfinding purposes.
    unsigned                            numBooleanLeaves;             // 16a

    /**
     * number of items in the state std::vector.
     * should be numIndFloatingSpecies + numRateRules
     */
    unsigned                            stateVectorSize;                  // 17

    /**
     * the state std::vector, this is usually a pointer to a block of data
     * owned by the integrator.
     */
    double*                             stateVector;                      // 18

    /**
     * the rate of change of the state std::vector, this is usually a pointer to
     * a block of data owned by the integrator.
     */
    double*                             stateVectorRate;                  // 19

    /**
     * the rate of change of all elements who's dynamics are determined
     * by rate rules.
     *
     * This is just a pointer to a data block
     * owned by the integrator.
     *
     * Normally NULL, only valid durring an evalModel call.
     */
    double*                             rateRuleRates;                    // 20



    /**
     * amount rates of change for floating species.
     *
     * This pointer is ONLY valid during an evalModel call, otherwise it is
     * zero. TODO, this needs be be moved to a parameter.
     */
    double*                             floatingSpeciesAmountRates;       // 21


 
	/** 
	 * ******* Permanent data section *******
	 * 
	 * Ten Alias pointers below point to ten arrays stored continously in data[0] 
	 * at the end of this struct.
	 */

    /**
     * number of compartments, and compartment volumes.
     * units: volume
     */

    double*                             compartmentVolumesAlias;          // 22
    double*                             initCompartmentVolumesAlias;      // 23


    /**
     * conservation
     *
     * length numIndFloatingSpecies
	 *
	 * Note that dependent floating species which have a rate rule will not be stored
	 * in this block, instead, they will be stored in RateRule block
     */
    double*                             initFloatingSpeciesAmountsAlias;  // 24


    double*                             boundarySpeciesAmountsAlias;      // 25
    double*                             initBoundarySpeciesAmountsAlias;  // 26

    double*                             globalParametersAlias;            // 27
    double*                             initGlobalParametersAlias;        // 28

    double*                             reactionRatesAlias;               // 29

    /**
     * All of the elelments which have a rate rule are stored here, including 
	 * the dependent floating species, which will not be stored in the independent
	 * floating species block
     *
     * As the integrator runs, this pointer can simply point to an offset
     * in the integrator's state std::vector.
     *
     * This pointer is part of the state std::vector. When any function is called by
     * CVODE, this is actually a pointer to a CVODE owned memory block.
     * Otherwise, this points to the alocated rateRuleValues block at the end
     * of this struct.
     *
     */
    double*                             rateRuleValuesAlias;              // 30




    /**
     * has length numIndFloatingSpecies
     *
     * This pointer is part of the state std::vector. When any function is called by
     * CVODE, this is actually a pointer to a CVODE owned memory block.
     */
    double*                             floatingSpeciesAmountsAlias;      // 31

    /**
     * number of named stoichiometries whose species is referenced more
     * than once within a single reaction -- whether the colliding
     * reference is itself named or not, e.g. both references in
     * "n A + 2 A -> B" (only "n" named) count, since they cannot share
     * the single stoichiometry-matrix cell for that species/reaction
     * pair. Each such named reference gets its own independent storage slot.
     */
    unsigned                            numMultiSpeciesReferences;        // 32

    /**
     * independent storage for MultiSpeciesReference-typed named
     * stoichiometries, one slot per numMultiSpeciesReference.
     */
    double*                             multiSpeciesReferencesAlias;      // 33

    /**
     * independent init-value storage for MultiSpeciesReference-typed named
     * stoichiometries, one slot per numMultiSpeciesReference, paired with
     * multiSpeciesReferenceAlias the same way initStoichiometry is paired
     * with stoichiometry.
     */
    double*                             multiSpeciesReferencesInitAlias;  // 34

    /**
     * initial stoichiometry matrix. Frozen at the values setInitStoichiometry
     * writes (or, absent an explicit set, whatever evalInitialConditions
     * computed at load time); reset() restores the live stoichiometry
     * matrix from this, independent of the live matrix.
     */
    rr::csr_matrix*                     initStoichiometry;                 // 35

    /**
     * for each boolean leaf, the difference of its sides at the root that is being
     * applied, or NaN.  length numBooleanLeaves, not part of data, not saved.
     */
    double*                             booleanLeafRootDifferences;        // 35a

    /**
	 * binary data layout:
     *
     * compartmentVolumes                [numIndCompartmentVolumes]
     * initCompartmentVolumes            [numInitCompartmentVolumes]
     * initFloatingSpeciesAmounts        [numInitFloatingSpecies]
     * boundarySpeciesAmounts            [numIndBoundarySpecies]
     * initBoundarySpeciesAmounts        [numInitBoundarySpecies]
     * globalParameters                  [numIndGlobalParameters]
     * initGlobalParameters              [numInitGlobalParameters]
     * reactionRates                     [numReactions]
     *
     * rateRuleValues                    [numRateRules]
     * floatingSpeciesAmounts            [numIndFloatingSpecies]
     * multiSpeciesReferenceValues       [numMultiSpeciesReferences]
     * multiSpeciesReferenceInitValues   [numMultiSpeciesReferences]
     */

	 /**
	 * This dynamic-sized array will be allocated while this ModelData is allocated.
	 * Each array in the permanent data section is stored contiously in this chunk.
	 * Size of each array is defined by the unsigned integers above.
	 * Values can be accessed using the alias pointers defined above.
	 *
	 */
    double                              data[0];                          // not listed
};
void LLVMModelData_save(LLVMModelData*, std::ostream&);
LLVMModelData* LLVMModelData_from_save(std::istream&);
void LLVMModelData_free(LLVMModelData*);

#ifdef _MSC_VER
#pragma warning( pop )
#endif



std::ostream& operator <<(std::ostream& os, const LLVMModelData& data);

}



#endif /* RRLLVMMODELDATA_H_ */
