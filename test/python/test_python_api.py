"""Unit test style tests for roadrunner Python API"""

import os
import sys
import unittest
import numpy
import pandas

thisDir = os.path.dirname(os.path.realpath(__file__))
rr_site_packages = os.path.dirname(os.path.dirname(thisDir))

sys.path += [
    rr_site_packages,
]

try:
    from roadrunner.roadrunner import (
        RoadRunner, Integrator, SteadyStateSolver,
        ExecutableModel, RoadRunnerOptions, Config,
        SensitivitySolver,
        BasicNewtonIteration,
        LinesearchNewtonIteration,
        NLEQ1Solver,
        NLEQ2Solver,
        SimulateOptions,
    )


except ImportError:
    from roadrunner import (
        RoadRunner, Integrator, SteadyStateSolver,
        ExecutableModel,
        RoadRunnerOptions,
        Config,
        SensitivitySolver,
        BasicNewtonIteration,
        LinesearchNewtonIteration,
        NLEQ1Solver,
        NLEQ2Solver,
        SimulateOptions,
    )

# note, we can also just import test models directly
#   aka import OpenLinearFlux
# Note: Importing "TestModelFactory" into global namespaces
#  tricks some Python unit testing frameworks (such as nose)
#  into thinking the function TestModelFactory is a test, which will fail.
#  So we import TestModelFactory as an alias.
import roadrunner
import roadrunner.tests.TestModelFactory as tmf

Config.setValue(Config.LLJIT_OPTIMIZATION_LEVEL, Config.NONE)

class RoadRunnerTests(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        # print(getAvailableTestModels())
        self.testModel = tmf.TestModelFactory("SimpleFlux")
        self.rr = RoadRunner(self.testModel.str())

    def tearDown(self) -> None:
        pass

    def checkMatricesAlmostEqual(self, expected, actual, places=7):
        if len(expected) != len(actual):
            raise ValueError("len(expected) != len(actual)")

        if len(expected[0]) != len(actual[0]):
            raise ValueError("len(expected[0]) != len(actual[0])")

        for i in range(len(expected)):
            for j in range(len(expected[0])):
                self.assertAlmostEqual(expected[i][j], actual[i][j], places=places)

    def test_species_attribute(self):
        self.assertEqual(self.rr.S1, 10)

    def test_species_attribute_amount(self):
        self.assertEqual(self.rr.S1_amt, 10)

    def test_species_attribute_conc(self):
        self.assertEqual(self.rr.S1_conc, 10)

    def test_reaction_flux(self):
        self.assertEqual(self.rr._J0, 1)

    def test_attribute_access_protocols_setattr(self):
        self.rr.__setattr__("cheese", 6)
        self.assertTrue(hasattr(self.rr, "cheese"))
        self.assertEqual(getattr(self.rr, "cheese"), 6)

    def test_attribute_access_protocols_getattr(self):
        self.assertEqual(self.rr.__getattr__("S1"), 10)

    def test___dict__(self):
        self.assertEqual(
            ["this", "_dynamicProperties"],
            list(self.rr.__dict__.keys())
        )

    def test___getitem__(self):
        self.assertEqual(self.rr.__getitem__("S1"), 10.0)

    def test___len__(self):
        self.assertEqual(len(self.rr), 62)  # Enumerates all possible rr[x] arguments.

    def test___repr__(self):
        l = repr([self.rr])
        self.assertIn("roadrunner.RoadRunner()", l)

    def test___setitem__fails_when_key_not_exist(self):
        with self.assertRaises(RuntimeError):
            self.rr.__setitem__("five", 5)

    def test___setitem__when_key_exists(self):
        self.rr.__setitem__("S1", 12)
        self.assertEqual(self.rr.__getitem__("S1"), 12)

    # def test___sizeof__(self):
    #     self.assertEqual(32, self.rr.__sizeof__())

    def test___str__(self):
        s = str(self.rr)
        print(s)
        self.assertIn("roadrunner", s)

    def test_getCompartmentIds(self):
        self.assertEqual(self.rr.getModel().getCompartmentIds(), ["default_compartment"])

    def test_addCompartment(self):
        """The rr._addCompartment() method is called by the
        rr.addCompartment() method. The difference, is the
        latter adds the compartment to the __dict__ as an
        attribute.
        """
        self.rr.addCompartment("C1", 1, True)
        self.assertEqual(self.rr.C1, 1)

    def testAddParameter(self):
        self.rr.addParameter("k_new", 25, True)
        self.assertEqual(25, self.rr.k_new)

    def testAddReaction(self):
        self.rr.addReaction("NewReaction", ["S1"], ["S2"], "kf*S1", True)
        self.rr.S1 = 10
        self.assertEqual(self.rr.NewReaction, 1.0)

    def testAddSpeciesConcentrations(self):
        self.rr.addSpeciesConcentration("NewSpecies", "default_compartment", 123.3, False, False, "", True)
        self.assertEqual(self.rr.NewSpecies, 123.3)

    def testAddSpecies(self):
        self.rr.addSpeciesAmount("NewSpecies", "default_compartment", 123.3, False, False, "", True)
        self.assertEqual(self.rr.NewSpecies, 123.3)

    def test_removeInitialAssignment(self):
        self.rr.addParameter("k1", 0.5)
        self.rr.addInitialAssignment("k1", "5/3")
        self.assertAlmostEqual(self.rr.getValue("init(k1)"), 5 / 3)
        self.rr.setValue("k1", 1.1)
        self.rr.removeInitialAssignment("k1")
        self.assertAlmostEqual(self.rr.getValue("init(k1)"), 5 / 3)
        self.assertAlmostEqual(self.rr.getValue("k1"), 5 / 3)

    def test_removeParameter(self):
        self.rr.addParameter("kNew", 2.0)
        self.assertIn("kNew", self.rr.getModel().getGlobalParameterIds())
        self.rr.removeParameter("kNew")
        self.assertNotIn("kNew", self.rr.getModel().getGlobalParameterIds())

    def test_removeReaction(self):
        self.rr.removeReaction("_J1")
        model = self.rr.getModel()
        self.assertEqual(model.getReactionIds(), ["_J0"])
        self.assertIn("kb", model.getGlobalParameterIds())

    def test_removeReaction_can_delete_unused_parameters(self):
        self.rr.removeReaction("_J1", True)
        parameters = self.rr.getModel().getGlobalParameterIds()
        self.assertIn("kf", parameters)
        self.assertNotIn("kb", parameters)

    def test_removeRules(self):
        self.rr.addSpeciesConcentration("SNew", "default_compartment", 2.5, False, True, "", True)
        self.rr.addAssignmentRule("SNew", "S1+5", True)
        self.assertEqual(self.rr["SNew"], 15)
        self.rr.removeRules("SNew")
        self.rr["S1"] = 20
        self.assertNotEqual(self.rr["SNew"], 25)

    def test_removeSpecies(self):
        self.rr.removeSpecies("S2")
        model = self.rr.getModel()
        self.assertEqual(model.getFloatingSpeciesIds(), ["S1"])
        self.assertEqual(model.getReactionIds(), [])

    def test_diffstep_getter(self):
        self.assertEqual(self.rr._diffstep_getter(), 0.02)

    def test_diffstep_stter(self):
        self.rr._diffstep_stter(0.01)
        self.assertEqual(self.rr._diffstep_getter(), 0.01)

    def test_getConservedMoietyAnalysis(self):
        self.assertFalse(self.rr._getConservedMoietyAnalysis())

    def test_setConservedMoietyAnalysis(self):
        self.rr.conservedMoietyAnalysis = True
        self.assertTrue(self.rr._getConservedMoietyAnalysis())

    def test_addAssignmentRule(self):
        self.rr.addSpeciesConcentration("SNew", "default_compartment", 2.5, False, True, "", True)
        self.rr.addAssignmentRule("SNew", "S1+5", True)
        self.assertEqual(self.rr.SNew, 15)

    def test_addDelay(self):
        self.rr.addEvent("E1", True, "S1 < 5", False)
        self.rr.addEventAssignment("E1", "S2", "100", False)
        self.rr.addDelay("E1", "50")
        self.assertIn("<delay", self.rr.getCurrentSBML())
        result = self.rr.simulate(0, 10, 101, ["time", "S2"])
        self.assertLess(result[:, 1].max(), 50)

    def test_addEvent(self):
        self.rr.addEvent("E1", True, "S1 < 5", False)
        self.rr.addEventAssignment("E1", "S2", "100", True)
        self.assertEqual(self.rr.getModel().getEventIds(), ["E1"])
        result = self.rr.simulate(0, 10, 101, ["time", "S2"])
        self.assertGreater(result[:, 1].max(), 50)

    def test_addEventAssignment(self):
        self.rr.addEvent("E1", True, "S1 < 5", False)
        self.rr.addEventAssignment("E1", "S1", "20", False)
        self.rr.addEventAssignment("E1", "S2", "100", True)
        result = self.rr.simulate(0, 10, 101, ["time", "S1", "S2"])
        self.assertGreater(result[:, 1].max(), 15)
        self.assertGreater(result[:, 2].max(), 50)

    def test_addInitialAssignment(self):
        self.rr.addSpeciesConcentration("NewSpec", "default_compartment", 13.3, False, True, "", False)
        self.rr.addInitialAssignment("NewSpec", "S1+S2", True)
        self.assertAlmostEqual(self.rr.getValue("init(NewSpec)"), 11.0)

    def test_addPriority(self):
        self.rr.addEvent("E1", True, "S1 < 5", False)
        self.rr.addEventAssignment("E1", "S2", "100", False)
        self.rr.addPriority("E1", "1")
        self.assertIn("<priority", self.rr.getCurrentSBML())

    def test_addRateRule(self):
        self.rr.addParameter("kRate", 1.0)
        self.rr.addRateRule("kRate", "2")
        result = self.rr.simulate(0, 1, 11, ["time", "kRate"])
        self.assertAlmostEqual(result[-1, 1], 3.0, places=4)

    def test_addTrigger(self):
        self.rr.addEvent("E1", True, "S1 < 5", False)
        self.rr.addEventAssignment("E1", "S2", "100", False)
        self.rr.addTrigger("E1", "S1 < 2")
        result = self.rr.simulate(0, 10, 101, ["time", "S2"])
        self.assertLess(result[:, 1].max(), 50)

    def test_clearModel(self):
        self.assertTrue(self.rr.clearModel())

    def test_createSelection(self):
        amount = self.rr.createSelection("S1")
        self.assertEqual(amount.p1, "S1")
        self.assertEqual(amount.selectionType, roadrunner.SelectionRecord.FLOATING_AMOUNT)
        concentration = self.rr.createSelection("[S1]")
        self.assertEqual(concentration.p1, "S1")
        self.assertEqual(concentration.selectionType, roadrunner.SelectionRecord.FLOATING_CONCENTRATION)

    def test_default_compartment(self):
        self.assertEqual(self.rr.default_compartment, 1)

    def test_diffstep(self):
        self.assertEqual(self.rr.diffstep, 0.02)

    def test_getAvailableIntegrators(self):
        self.assertEqual(self.rr.getAvailableIntegrators(), ("cvode",))

    def test_getBoundarySpeciesAmountsNamedArray(self):
        self.rr.setBoundary("S1", True)
        bs = self.rr.getBoundarySpeciesAmountsNamedArray()
        self.assertEqual(bs["S1"], 10)

    def test_getBoundarySpeciesConcentrationsNamedArray(self):
        self.rr.setBoundary("S1", True)
        self.rr.default_compartment = 0.5
        bs = self.rr.getBoundarySpeciesConcentrationsNamedArray()
        self.assertEqual(bs["S1"], 20)

    def test_getCC(self):
        self.assertAlmostEqual(self.rr.getCC("_J0", "kf"), 0.009090905110435235)

    def test_getCompiler(self):
        compiler_string = str(self.rr.getCompiler())
        self.assertIn("Compiler", compiler_string)

    def test_getConservationMatrix(self):
        rr2 = RoadRunner(tmf.TestModelFactory("Brown2004").str())
        rr2.conservedMoietyAnalysis = True
        print(rr2.getConservationMatrix().shape)
        self.assertEqual(rr2.getConservationMatrix().shape, (15, 28))

    def test_getConservedMoietyIds(self):
        """This mode has no conserved moieties so poor model for testing this feature"""
        rr2 = RoadRunner(tmf.TestModelFactory("Brown2004").str())
        rr2.conservedMoietyAnalysis = True
        expected = tuple([f"_CSUM{i}" for i in range(15)])
        self.assertEqual(rr2.getConservedMoietyIds(), expected)

    def test_getConservedMoietyValues(self):
        """This mode has no conserved moieties so poor model for testing this feature"""
        rr2 = RoadRunner(tmf.TestModelFactory("Brown2004").str())
        rr2.conservedMoietyAnalysis = True
        print(rr2.getConservedMoietyValues())
        expected = sorted([1.2000e+05, 6.0000e+05, 1.2000e+05, 1.2000e+05, 6.0000e+05, 1.2000e+05, 1.0000e+04, 1.2000e+05,
                    1.2000e+05, 4.4600e+05, 1.2000e+05, 1.0002e+07, 1.2000e+05, 1.2000e+05, 8.0000e+04])
        actual = sorted(rr2.getConservedMoietyValues())
        for i in range(len(expected)):
            self.assertAlmostEqual(expected[i], actual[i])

    def test_getCurrentSBML(self):
        self.assertIsInstance(self.rr.getCurrentSBML(), str)

    def test_getDependentFloatingSpeciesIds(self):
        """No dependents in this model"""
        self.assertTrue(callable(self.rr.getDependentFloatingSpeciesIds))

    def test_getDependentRatesOfChange(self):
        """No dependents in this model so we'll just check callable"""
        self.assertTrue(callable(self.rr.getDependentRatesOfChange))

    def test_getDependentRatesOfChangeNamedArray(self):
        """No dependents in this model"""
        self.assertTrue(callable(self.rr.getDependentRatesOfChangeNamedArray))

    def test_getDiffStepSize(self):
        self.assertEqual(0.02, self.rr.getDiffStepSize())

    def test_getEE(self):
        self.assertAlmostEqual(self.rr.getEE("_J0", "kf"), 1.0000000000000024)

    def test_getEigenValueIds(self):
        expected = ('eigen(S1)', 'eigenReal(S1)', 'eigenImag(S1)', 'eigen(S2)', 'eigenReal(S2)', 'eigenImag(S2)')
        self.assertEqual(self.rr.getEigenValueIds(), expected)

    def test_getExistingIntegratorNames(self):
        expected = ('cvode',)
        self.assertEqual(expected, self.rr.getExistingIntegratorNames())

    def test_getExtendedStoichiometryMatrix(self):
        rr2 = RoadRunner(tmf.TestModelFactory("OpenLinearFlux").str())
        mat = rr2.getExtendedStoichiometryMatrix()
        print(mat)
        expected = [
            [1, -1, 0],
            [0, 1, -1],
            [-1, 0, 0],
            [0, 0, 1],
        ]
        # todo implement proper equality operators
        print(mat.shape)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                self.assertEqual(expected[i][j], mat[i][j])

    def test_getFloatingSpeciesAmountsNamedArray(self):
        x = self.rr.getFloatingSpeciesAmountsNamedArray()
        self.assertEqual(x["S2"], 1)

    def test_getFloatingSpeciesConcentrationsNamedArray(self):
        self.rr.default_compartment = 0.33
        x = self.rr.getFloatingSpeciesConcentrationsNamedArray()
        self.assertAlmostEqual(3.0303030303030303, x["S2"][0])

    def test_getFloatingSpeciesInitialConcentrationIds(self):
        x = self.rr.getFloatingSpeciesInitialConcentrationIds()
        self.assertEqual(x, ("init([S1])", "init([S2])",))

    # X0 -> S1 -> X1 with fixed X0 = 2 and k2 = 0.5, so S1 relaxes to k1 * X0 / k2 at rate k2.
    FREQUENCY_RESPONSE_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="linear_chain">
    <listOfCompartments>
      <compartment id="c" spatialDimensions="3" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="X0" compartment="c" initialConcentration="2" hasOnlySubstanceUnits="false" boundaryCondition="true" constant="true"/>
      <species id="S1" compartment="c" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="X1" compartment="c" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="true" constant="true"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k1" value="1" constant="true"/>
      <parameter id="k2" value="0.5" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="J0" reversible="false">
        <listOfReactants><speciesReference species="X0" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="S1" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci> k1 </ci><ci> X0 </ci></apply>
          </math>
        </kineticLaw>
      </reaction>
      <reaction id="J1" reversible="false">
        <listOfReactants><speciesReference species="S1" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="X1" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci> k2 </ci><ci> S1 </ci></apply>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""

    def test_getFrequencyResponse(self):
        rr = RoadRunner(self.FREQUENCY_RESPONSE_SBML)
        result = numpy.asarray(rr.getFrequencyResponse(0.01, 3, 7, "k1", "S1", False, False))
        # columns are frequency (rad/s), gain and phase, one row per point
        self.assertEqual((7, 3), result.shape)
        w = result[:, 0]
        self.assertTrue(numpy.all(numpy.diff(w) > 0))
        # dS1/dk1 obeys dS1/dt = X0 * dk1 - k2 * dS1, a first order low pass filter
        numpy.testing.assert_allclose(result[:, 1], 2.0 / numpy.sqrt(w ** 2 + 0.5 ** 2), rtol=1e-4)

    def test_getFrequencyResponse_in_hz_and_db(self):
        rr = RoadRunner(self.FREQUENCY_RESPONSE_SBML)
        rad = numpy.asarray(rr.getFrequencyResponse(0.01, 3, 7, "k1", "S1", False, False))
        hz = numpy.asarray(rr.getFrequencyResponse(0.01, 3, 7, "k1", "S1", False, True))
        db = numpy.asarray(rr.getFrequencyResponse(0.01, 3, 7, "k1", "S1", True, False))
        numpy.testing.assert_allclose(hz[:, 0] * 2 * numpy.pi, rad[:, 0], rtol=1e-12)
        numpy.testing.assert_allclose(hz[:, 1], rad[:, 1], rtol=1e-12)
        numpy.testing.assert_allclose(db[:, 1], 20 * numpy.log10(rad[:, 1]), rtol=1e-9)

    def test_getFullEigenValues(self):
        print(dir(self.testModel))
        expected = self.testModel.fullEigenValues()
        actual = self.rr.getFullEigenValues()
        print(expected)
        print(actual)
        self.assertAlmostEqual(expected[0], actual[0])
        self.assertAlmostEqual(expected[1], actual[1])

    def test_getFullJacobian(self):
        print(dir(self.testModel))
        expected = self.testModel.fullJacobianAmt()
        actual = self.rr.getFullJacobian()
        for i in range(expected.shape[0]):
            for j in range(expected.shape[1]):
                self.assertAlmostEqual(expected[i][j], actual[i][j])

    def test_getFullJacobianConc(self):
        Config.setValue(Config.ROADRUNNER_JACOBIAN_MODE, Config.ROADRUNNER_JACOBIAN_MODE_CONCENTRATIONS)
        expected = self.testModel.fullJacobianConc()
        actual = self.rr.getFullJacobian()
        for i in range(expected.shape[0]):
            for j in range(expected.shape[1]):
                self.assertAlmostEqual(expected[i][j], actual[i][j])

    def test_getFullJacobianAmt(self):
        expected = self.testModel.fullJacobianAmt()
        Config.setValue(Config.ROADRUNNER_JACOBIAN_MODE, Config.ROADRUNNER_JACOBIAN_MODE_AMOUNTS)
        actual = self.rr.getFullJacobian()
        for i in range(expected.shape[0]):
            for j in range(expected.shape[1]):
                self.assertAlmostEqual(expected[i][j], actual[i][j])

    def test_getFullStoichiometryMatrix(self):
        expected = self.testModel.fullStoicMatrix()
        self.checkMatricesAlmostEqual(expected, self.rr.getFullStoichiometryMatrix())

    def test_getGlobalParameterByName(self):
        self.assertEqual(self.rr.getGlobalParameterByName("kf"), 0.1)
    
    def test_getSetNamedStoichiometries(self):
        rr = RoadRunner("named_stoic_in_kinetic_law.xml")
        self.assertEqual(rr.n, 1)
        self.assertEqual(rr.m, 2)
        self.assertEqual(rr.q, 3)
        self.assertEqual(rr['q'], 3)
        self.assertEqual(rr.model['q'], 3)
        self.assertEqual(rr.getValue('q'), 3)
        rr.n = 3
        rr.m = 5
        rr.q = 7
        self.assertEqual(rr['n'], 3)
        self.assertEqual(rr['m'], 5)
        self.assertEqual(rr['q'], 7)
        self.assertEqual(rr.model['q'], 7)
        self.assertEqual(rr.getValue('q'), 7)

    def test_getIds(self):
        ids = self.rr.getIds()
        for name in ("S1", "S2", "[S1]", "kf", "kb", "_J0"):
            self.assertIn(name, ids)

    def test_getIndependentFloatingSpeciesIds(self):
        self.assertEqual(self.rr.getIndependentFloatingSpeciesIds(), ["S1"])

    def test_getIndependentRatesOfChange(self):
        self.assertEqual(-0.99, self.rr.getIndependentRatesOfChange())

    def test_getIndependentRatesOfChangeNamedArray(self):
        self.assertEqual(
            self.rr.getIndependentRatesOfChangeNamedArray(),
            [[-0.99]]
        )

    def test_getInfo(self):
        self.assertIn(
            "jacobianStepSize",
            self.rr.getInfo(),
        )

    def test_getIntegrator(self):
        self.assertEqual(
            self.rr.getIntegrator().getName(),
            "cvode"
        )

    def test_getIntegratorByName(self):
        self.assertIsInstance(
            self.rr.getIntegratorByName("cvode"),
            Integrator
        )

    def test_getKMatrix(self):
        expected = [[1], [1]]
        self.checkMatricesAlmostEqual(
            expected,
            self.rr.getKMatrix(),
        )

    def test_getKineticLaw(self):
        self.assertEqual(
            self.rr.getKineticLaw("_J0"),
            "kf * S1"
        )

    def test_getL0Matrix(self):
        print(dir(self.testModel))
        expected = self.testModel.L0Matrix()
        actual = self.rr.getL0Matrix()
        self.assertEqual(expected, actual)

    def test_getLinkMatrix(self):
        # roadrunner automatically trasposes column vectors
        # into row vectors
        expected = self.testModel.linkMatrix()
        actual = self.rr.getLinkMatrix().T[0]
        print(expected)
        print(actual)
        self.assertTrue((expected == actual).all())

    def test_getModel(self):
        self.assertIsInstance(
            self.rr.getModel(),
            ExecutableModel
        )

    def test_getNrMatrix(self):
        expected = self.testModel.NrMatrix()
        self.checkMatricesAlmostEqual(
            expected,
            self.rr.getNrMatrix(),
        )

    def test_getParamPromotedSBML(self):
        sbml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">'
        '<model id="m"><listOfCompartments>'
        '<compartment id="c" spatialDimensions="3" size="1" constant="true"/>'
        '</listOfCompartments><listOfSpecies>'
        '<species id="A" compartment="c" initialConcentration="1" hasOnlySubstanceUnits="false" '
        'boundaryCondition="false" constant="false"/>'
        '</listOfSpecies><listOfReactions>'
        '<reaction id="R1" reversible="false" fast="false"><listOfReactants>'
        '<speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>'
        '<kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k</ci><ci>A</ci></apply></math>'
        '<listOfLocalParameters><localParameter id="k" value="0.5"/></listOfLocalParameters>'
        '</kineticLaw></reaction></listOfReactions></model></sbml>'
    )
        promoted = self.rr.getParamPromotedSBML(sbml)
        self.assertIn("<parameter", promoted)
        self.assertNotIn("<localParameter", promoted)

    def test_getRatesOfChange(self):
        print(self.rr.getRatesOfChange())
        self.assertSequenceEqual(
            list(self.rr.getRatesOfChange()),
            [-0.99, 0.99]
        )

    def test_getRatesOfChangeNamedArray(self):
        print(self.rr.getRatesOfChangeNamedArray())
        self.assertSequenceEqual(
            list(self.rr.getRatesOfChangeNamedArray()[0]),
            [-0.99, 0.99]
        )

    def test_getReactionRates(self):
        self.assertEqual(1.0, self.rr.getReactionRates()[0])
        self.assertEqual(0.01, self.rr.getReactionRates()[1])

    def test_getReducedEigenValues(self):
        expected = self.testModel.reducedEigenValues()
        self.rr.conservedMoietyAnalysis = True
        actual = self.rr.getReducedEigenValues()
        print("expected: ", expected)
        print("actual: ", actual)
        self.assertEqual(expected.shape, actual.shape)
        self.assertAlmostEqual(expected[0], actual[0])

    def test_getReducedJacobian(self):
        self.rr.conservedMoietyAnalysis = True
        expected = self.testModel.reducedJacobianConc()
        actual = self.rr.getReducedJacobian()
        print(expected)
        print(actual)

        self.assertAlmostEqual(
            -0.11,
            self.rr.getReducedJacobian()["S1"][0],
        )

    def test_getReducedStoichiometryMatrix(self):
        self.rr.conservedMoietyAnalysis = True
        expected = self.testModel.reducedStoicMatrix()
        self.checkMatricesAlmostEqual(
            expected,
            self.rr.getReducedStoichiometryMatrix(),
        )

    def test_getRegisteredIntegratorNames(self):
        self.assertEqual(
            ('cvode', 'gillespie', 'rk4', 'rk45', 'euler'),
            self.rr.getRegisteredIntegratorNames(),
        )

    def test_getRegisteredSteadyStateSolverNames(self):
        self.assertEqual(
            ('nleq1', 'nleq2', 'newton', "newton_linesearch"),
            self.rr.getRegisteredSteadyStateSolverNames(),
        )

    def test_getRegisteredSensitivitySolverNames(self):
        print(dir(self.rr))
        self.assertEqual(
            ("forward",),
            self.rr.getRegisteredSensitivitySolverNames(),
        )

    def test_getSBML(self):
        self.assertIsInstance(
            self.rr.getSBML(),
            str
        )

    def test_getScaledConcentrationControlCoefficientMatrix(self):
        expected = self.testModel.scaledConcentrationControlCoefficientMatrix()
        actual = self.rr.getScaledConcentrationControlCoefficientMatrix()
        self.checkMatricesAlmostEqual(
            expected, actual, 5
        )

    def test_getScaledElasticityMatrix(self):
        actual = self.rr.getScaledElasticityMatrix()
        expected = self.testModel.scaledElasticityMatrix()
        print(actual)
        self.checkMatricesAlmostEqual(
            expected, actual
        )

    def test_getScaledFloatingSpeciesElasticity(self):
        self.assertAlmostEqual(
            1.0,
            self.rr.getScaledFloatingSpeciesElasticity("_J1", "S2"),
        )

    def test_getScaledFluxControlCoefficientMatrix(self):
        expected = self.testModel.scaledFluxControlCoefficientMatrix()
        actual = self.rr.getScaledFluxControlCoefficientMatrix()
        self.checkMatricesAlmostEqual(
            expected, actual, 5
        )

    def test_getSelectedValues(self):
        self.assertEqual(self.rr.getSelectedValues()[0], 0)
        self.assertEqual(self.rr.getSelectedValues()[1], 10)

    def test_getSimulationData(self):
        self.assertTrue(
            self.rr.getSimulationData().size == 0
        )
        self.rr.simulate(0, 10, 11)
        actual = self.rr.getSimulationData()
        expected = self.testModel.timeSeriesResult()
        self.checkMatricesAlmostEqual(actual, expected, places=4)

    def test_getSteadyStateSelectionStrings(self):
        self.assertEqual(
            self.rr.getSteadyStateSelectionStrings(),
            ("[S1]", "[S2]")
        )

    def test_getSteadyStateSolver(self):
        solver = self.rr.getSteadyStateSolver()
        self.assertEqual("nleq2", solver.getName())

    def test_getSteadyStateThreshold(self):
        self.assertEqual(
            self.rr.getSteadyStateThreshold(),
            0.01
        )

    def test_getSteadyStateValues(self):
        expected = self.testModel.steadyState()
        actual = self.rr.getSteadyStateValues()
        print(expected)
        print(actual)
        self.assertEqual(expected["S1"], actual[0])
        self.assertEqual(expected["S2"], actual[1])

    def test_getSteadyStateValuesNamedArray(self):
        expected = self.testModel.steadyState()
        actual = self.rr.getSteadyStateValuesNamedArray()
        print(expected)
        self.assertAlmostEqual(expected["S1"], actual[0, 0])
        self.assertAlmostEqual(expected["S2"], actual[0, 1])

    def test_getSensitivitySolver(self):
        self.assertEqual(
            "forward",
            self.rr.getSensitivitySolver().getName()
        )

    def test_getUnscaledConcentrationControlCoefficientMatrix(self):
        expected = self.testModel.unscaledConcentrationControlCoefficientMatrix()
        actual = self.rr.getUnscaledConcentrationControlCoefficientMatrix()
        self.checkMatricesAlmostEqual(
            expected, actual, 5
        )

    def test_getUnscaledElasticityMatrix(self):
        expected = self.testModel.unscaledElasticityMatrix()
        actual = self.rr.getUnscaledElasticityMatrix()
        self.checkMatricesAlmostEqual(
            expected, actual, 5
        )

    def test_getUnscaledFluxControlCoefficientMatrix(self):
        expected = self.testModel.unscaledFluxControlCoefficientMatrix()
        actual = self.rr.getUnscaledFluxControlCoefficientMatrix()
        self.checkMatricesAlmostEqual(
            expected, actual, 5
        )

    def test_getUnscaledParameterElasticity(self):
        self.assertAlmostEqual(
            10,
            self.rr.getUnscaledParameterElasticity("_J0", "kf"),
        )

    def test_getUnscaledSpeciesElasticity(self):
        self.assertEqual(
            0.10000000000000007,
            self.rr.getUnscaledSpeciesElasticity(0, 0),
        )

    def test_getValue(self):
        self.assertEqual(
            self.rr.getValue("kb"),
            0.01
        )

    def test_getuCC(self):
        self.assertAlmostEqual(
            0.09090905110435235,
            self.rr.getuCC("_J0", "kf"),
        )

    def test_getuEE(self):
        self.assertAlmostEqual(
            self.rr.getuEE("_J0", "kf"),
            10
        )

    def test_integrator(self):
        self.assertIsInstance(
            self.rr.integrator,
            Integrator
        )

    def test_integratorExists(self):
        self.assertTrue(
            self.rr.integratorExists("cvode"),
        )

    def test_internalOneStep(self):
        before = self.rr.S2
        self.rr.internalOneStep(0, 10)
        after = self.rr.S2
        self.assertNotEqual(before, after)

    def test_isModelLoaded(self):
        self.assertTrue(
            self.rr.isModelLoaded(),
        )

    def test_items(self):
        expected = [('S1', 10.0),
                    ('S2', 1.0),
                    ('[S1]', 10.0),
                    ('[S2]', 1.0),
                    ('default_compartment', 1.0),
                    ('kf', 0.1),
                    ('kb', 0.01),
                    ('_J0', 1.0),
                    ('_J1', 0.01),
                    ('init([S1])', 10.0),
                    ('init([S2])', 1.0),
                    ('init(S1)', 10.0),
                    ('init(S2)', 1.0),
                    ('init(default_compartment)', 1.0),
                    ('init(kf)', 0.1),
                    ('init(kb)', 0.01),
                    ("S1'", -0.99),
                    ("S2'", 0.99),
                    ("[S1]'", -0.99),
                    ("[S2]'", 0.99),
                    ('stoich(S1, _J0)', -1.0),
                    ('stoich(S2, _J0)', 1.0),
                    ('stoich(S2, _J1)', -1.0),
                    ('stoich(S1, _J1)', 1.0),
                    ('uec(_J0, S1)', 0.100000),
                    ('uec(_J0, S2)', 0.0),
                    ('uec(_J0, kf)', 10.000000),
                    ('uec(_J0, kb)', 0.0),
                    ('uec(_J1, S1)', 0.0),
                    ('uec(_J1, S2)', 0.009999),
                    ('uec(_J1, kf)', 0.0),
                    ('uec(_J1, kb)', 1.000000),
                    ('ec(_J0, S1)', 1.000000),
                    ('ec(_J0, S2)', 0.0),
                    ('ec(_J0, kf)', 1.000000),
                    ('ec(_J0, kb)', 0.0),
                    ('ec(_J1, S1)', 0.0),
                    ('ec(_J1, S2)', 0.999999),
                    ('ec(_J1, kf)', 0.0),
                    ('ec(_J1, kb)', 1.000000),
                    ('ucc(_J0, kf)', 0.090909),
                    ('ucc(_J0, kb)', 9.090909),
                    ('ucc(_J1, kf)', 0.090909),
                    ('ucc(_J1, kb)', 9.090909),
                    ('ucc(S1, kf)', -9.090905),
                    ('ucc(S1, kb)', 90.909090),
                    ('ucc(S2, kf)', 9.090905),
                    ('ucc(S2, kb)', -90.909090),
                    ('cc(_J0, kf)', 0.009090),
                    ('cc(_J0, kb)', 0.090909),
                    ('cc(_J1, kf)', 0.909090),
                    ('cc(_J1, kb)', 9.090909),
                    ('cc(S1, kf)', -0.090909),
                    ('cc(S1, kb)', 0.090909),
                    ('cc(S2, kf)', 0.909090),
                    ('cc(S2, kb)', -0.909090),
                    ('eigen(S1)', (-0.110000+0j)),
                    ('eigenReal(S1)', -0.110000),
                    ('eigenImag(S1)', 0.0),
                    ('eigen(S2)', 0j),
                    ('eigenReal(S2)', 0.0),
                    ('eigenImag(S2)', 0.0)]
        items = self.rr.items()
        for item_index in range(len(expected)):
            self.assertEqual(expected[item_index][0], items[item_index][0])
            self.assertAlmostEqual(expected[item_index][1], items[item_index][1], None, "", 1e-6)

    def test_iteritems(self):

        working_iterator = False
        for i in self.rr.iteritems():
            working_iterator = True
        self.assertTrue(working_iterator)

    def test_iterkeys(self):

        working_iterator = False
        for i in self.rr.iterkeys():
            working_iterator = True
        self.assertTrue(working_iterator)

    def test_itervalues(self):

        working_iterator = False
        for i in self.rr.itervalues():
            working_iterator = True
        self.assertTrue(working_iterator)

    def test_parameter_value(self):
        self.assertEqual(
            self.rr.kf,
            0.1
        )

    def test_keys(self):

        expected = ['S1',
                    'S2',
                    '[S1]',
                    '[S2]',
                    'default_compartment',
                    'kf',
                    'kb',
                    '_J0',
                    '_J1',
                    'init([S1])',
                    'init([S2])',
                    'init(S1)',
                    'init(S2)',
                    'init(default_compartment)',
                    'init(kf)',
                    'init(kb)',
                    "S1'",
                    "S2'",
                    "[S1]'",
                    "[S2]'",
                    'stoich(S1, _J0)',
                    'stoich(S2, _J0)',
                    'stoich(S2, _J1)',
                    'stoich(S1, _J1)',
                    'uec(_J0, S1)',
                    'uec(_J0, S2)',
                    'uec(_J0, kf)',
                    'uec(_J0, kb)',
                    'uec(_J1, S1)',
                    'uec(_J1, S2)',
                    'uec(_J1, kf)',
                    'uec(_J1, kb)',
                    'ec(_J0, S1)',
                    'ec(_J0, S2)',
                    'ec(_J0, kf)',
                    'ec(_J0, kb)',
                    'ec(_J1, S1)',
                    'ec(_J1, S2)',
                    'ec(_J1, kf)',
                    'ec(_J1, kb)',
                    'ucc(_J0, kf)',
                    'ucc(_J0, kb)',
                    'ucc(_J1, kf)',
                    'ucc(_J1, kb)',
                    'ucc(S1, kf)',
                    'ucc(S1, kb)',
                    'ucc(S2, kf)',
                    'ucc(S2, kb)',
                    'cc(_J0, kf)',
                    'cc(_J0, kb)',
                    'cc(_J1, kf)',
                    'cc(_J1, kb)',
                    'cc(S1, kf)',
                    'cc(S1, kb)',
                    'cc(S2, kf)',
                    'cc(S2, kb)',
                    'eigen(S1)',
                    'eigenReal(S1)',
                    'eigenImag(S1)',
                    'eigen(S2)',
                    'eigenReal(S2)',
                    'eigenImag(S2)',]
        self.assertEqual(
            expected,
            self.rr.keys(),
        )

    def test_load(self):
        self.rr.load(self.testModel.str()),
        self.assertTrue(self.rr.isModelLoaded())

    def test_loadState(self):
        this_dir = os.path.dirname(__file__)
        fname = os.path.join(this_dir, "roadrunner_state.rr")
        self.rr.saveState(fname)
        self.assertTrue(os.path.isfile(fname))
        self.rr.loadState(fname)
        self.assertTrue(self.rr.isModelLoaded())
        os.remove(fname)

    def test_loadStateS(self):
        x = self.rr.saveStateS()
        rr2 = RoadRunner()
        rr2.loadStateS(x)
        data = rr2.simulate(0, 10, 11)
        print(data)
        self.assertEqual((11, 3), data.shape)

    @unittest.skipUnless(sys.platform.startswith("linux"), "reads the resident memory from /proc")
    def test_loadStateS_does_not_leak_when_loading_fails(self):
        """loadStateS takes ownership of the state; it must be freed even when
        the state is rejected."""

        def resident_mb():
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
            self.fail("VmRSS not found in /proc/self/status")

        bad_state = bytes(len(self.rr.saveStateS()))  # wrong magic number
        rr2 = RoadRunner()
        for _ in range(100):  # warm up allocator caches before measuring
            with self.assertRaises(Exception):
                rr2.loadStateS(bad_state)

        before = resident_mb()
        for _ in range(1000):
            with self.assertRaises(Exception):
                rr2.loadStateS(bad_state)
        growth = resident_mb() - before
        self.assertLess(growth, 5.0, "failed loadStateS leaked %.1f MB over 1000 calls" % growth)

    @unittest.skipUnless(sys.platform.startswith("linux"), "reads the resident memory from /proc")
    def test_saveStateS_does_not_leak(self):
        """saveStateS hands ownership of the serialized state to the caller;
        the wrapper must free it once it has been copied into bytes."""

        def resident_mb():
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
            self.fail("VmRSS not found in /proc/self/status")

        self.rr.simulate(0, 10, 11)
        state = self.rr.saveStateS()
        self.assertIsInstance(state, bytes)

        # warm up allocator caches before measuring
        for _ in range(100):
            self.rr.saveStateS()

        before = resident_mb()
        for _ in range(1000):
            self.rr.saveStateS()
        growth = resident_mb() - before
        self.assertLess(growth, 5.0, "saveStateS leaked %.1f MB over 1000 calls" % growth)

    def test_makeIntegrator(self):
        integrator = self.rr.makeIntegrator("gillespie")
        self.assertIsInstance(
            integrator,
            Integrator
        )

    def test_mcaSteadyState(self):
        self.assertAlmostEqual(
            self.rr.mcaSteadyState(),
            1.3877787807814457e-17
        )

    def test_model(self):
        self.assertIsInstance(
            self.rr.model,
            ExecutableModel
        )

    def test_oneStep(self):
        before = self.rr.S2
        self.rr.internalOneStep(0, 10)
        after = self.rr.S2
        self.assertNotEqual(before, after)

    def test_options(self):
        self.assertIsInstance(
            self.rr.options,
            RoadRunnerOptions
        )

    def test_regenerateModel(self):
        self.rr.regenerateModel()
        self.assertTrue(self.rr.isModelLoaded())

    def test_removeCompartment(self):
        self.rr.addCompartment("c2", 2.0)
        self.assertIn("c2", self.rr.getModel().getCompartmentIds())
        self.rr.removeCompartment("c2")
        self.assertEqual(self.rr.getModel().getCompartmentIds(), ["default_compartment"])

    def test_removeEvent(self):
        self.rr.addEvent("E1", True, "S1 < 5", False)
        self.rr.addEventAssignment("E1", "S2", "100", True)
        self.assertEqual(self.rr.getModel().getNumEvents(), 1)
        self.rr.removeEvent("E1")
        self.assertEqual(self.rr.getModel().getNumEvents(), 0)

    def test_removeEventAssignments(self):
        self.rr.addEvent("E1", True, "S1 < 5", False)
        self.rr.addEventAssignment("E1", "S1", "20", False)
        self.rr.addEventAssignment("E1", "S2", "100", True)
        self.rr.removeEventAssignments("E1", "S2")
        sbml = self.rr.getCurrentSBML()
        self.assertIn('variable="S1"', sbml)
        self.assertNotIn('variable="S2"', sbml)

    def test_reset(self):
        self.rr.reset()
        self.assertTrue(
            self.rr.isModelLoaded()
        )

    def test_resetAll(self):
        """difference between reset and resetAll?"""
        self.rr.resetAll()
        self.assertTrue(
            self.rr.isModelLoaded()
        )

    def test_resetParameter(self):
        self.assertEqual(self.rr.kf, 0.1)  # starting value
        self.rr.kf = 15  # uses setattr
        self.assertEqual(self.rr.kf, 15)  # starting value
        self.rr.resetParameter()
        self.assertEqual(self.rr.kf, 0.1)

    def test_resetSelectionLists(self):
        self.rr.selections = ["[S2]"]
        self.rr.resetSelectionLists()
        self.assertEqual(
            ['time', "[S1]", '[S2]'],
            self.rr.selections,
        )

    def test_resetToOrigin(self):
        self.kf = 16
        self.rr.resetToOrigin()
        self.assertEqual(
            self.rr.kf, 0.1
        )

    def test_getCurrentTime(self):
        self.assertEqual(0, self.rr.getCurrentTime())
        self.rr.simulate(0, 100, 101)
        self.assertEqual(100, self.rr.getCurrentTime())

    def test_selections(self):
        self.assertEqual(
            self.rr.selections,
            ['time', '[S1]', '[S2]']
        )

    def test_setBoundary(self):
        self.rr.setBoundary("S1", False)
        self.assertEqual(0, self.rr.getBoundarySpeciesAmountsNamedArray().size)
        self.assertFalse(self.rr.getBoundary("S1"))
        self.rr.setBoundary("S1", True)
        self.assertEqual(1, self.rr.getBoundarySpeciesAmountsNamedArray().size)
        self.assertTrue(self.rr.getBoundary("S1"))
        with self.assertRaises(RuntimeError):
            self.rr.getBoundary("missing")
        with self.assertRaises(RuntimeError):
            self.rr.getBoundary("kf")

    def test_setConstant(self):
        self.assertTrue(self.rr.getConstant("kf"))
        self.rr.setConstant("kf", False)
        self.assertFalse(self.rr.getConstant("kf"))
        self.assertTrue(self.rr.getConstant("default_compartment"))
        self.rr.setConstant("default_compartment", False)
        self.assertFalse(self.rr.getConstant("default_compartment"))
        self.assertFalse(self.rr.getConstant("S1"))
        with self.assertRaises((RuntimeError, ValueError)):
            self.rr.getConstant("missing")

    def test_setDiffStepSize(self):
        self.rr.setDiffStepSize(1e-6)
        self.assertEqual(
            self.rr.getDiffStepSize(),
            1e-6
        )

    def test_setGlobalParameterByName(self):
        self.rr.setGlobalParameterByName("kf", 6),
        self.assertEqual(
            self.rr.kf, 6
        )

    def test_setHasOnlySubstanceUnits(self):
        self.assertFalse(self.rr.getHasOnlySubstanceUnits("S1"))
        self.rr.setHasOnlySubstanceUnits("S1", True)
        self.assertTrue(self.rr.getHasOnlySubstanceUnits("S1"))
        self.rr.setHasOnlySubstanceUnits("S1", False)
        self.assertFalse(self.rr.getHasOnlySubstanceUnits("S1"))

    def test_setInitAmount(self):
        self.rr.setInitAmount("S1", 45.6)
        self.assertAlmostEqual(self.rr.getValue("init(S1)"), 45.6)
        self.assertAlmostEqual(self.rr.S1, 45.6)

    def test_setInitConcentration(self):
        self.rr.setInitConcentration("S1", 45.6)
        self.assertAlmostEqual(self.rr.getValue("init(S1)"), 45.6)
        self.assertAlmostEqual(self.rr.S1, 45.6)

    def test_setIntegrator(self):
        self.rr.setIntegrator("gillespie")
        self.assertEqual(
            "gillespie",
            self.rr.integrator.getName()
        )

    def test_setIntegratorSetting(self):
        self.assertTrue(
            self.rr.integrator.getValue("stiff")
        )

    def test_setKineticLaw(self):
        self.rr.setKineticLaw("_J0", "1+2+3+4+5")
        self.assertEqual(
            self.rr.getKineticLaw("_J0"),
            "1 + 2 + 3 + 4 + 5"
        )

    def test_setOptions(self):
        opt = RoadRunnerOptions()
        opt.jacobianStepSize = 0.123
        opt.steadyStateThreshold = 0.456
        self.rr.setOptions(opt)
        self.assertEqual(0.123, self.rr.options.jacobianStepSize)
        self.assertEqual(0.456, self.rr.options.steadyStateThreshold)
        # the options are copied, not shared
        opt.jacobianStepSize = 0.789
        self.assertEqual(0.123, self.rr.options.jacobianStepSize)

    def test_setPersistent(self):
        self.rr.addEvent("E1", True, "S1 < 5", False)
        self.rr.addEventAssignment("E1", "S2", "100", True)
        self.rr.setPersistent("E1", True)
        self.assertTrue(self.rr.getPersistent("E1"))
        self.rr.setPersistent("E1", False)
        self.assertFalse(self.rr.getPersistent("E1"))

    def test_setReversible(self):
        self.assertFalse(self.rr.getReversible("_J0"))
        self.rr.setReversible("_J0", True)
        self.assertTrue(self.rr.getReversible("_J0"))
        self.rr.setReversible("_J0", False)
        self.assertFalse(self.rr.getReversible("_J0"))
        with self.assertRaises((RuntimeError, ValueError)):
            self.rr.getReversible("missing")

    def test_setSteadyStateSolver(self):
        self.rr.setSteadyStateSolver("newton")
        solver = self.rr.getSteadyStateSolver()
        print(solver, type(solver))
        self.assertEqual(
            solver.getName(),
            "newton"
        )

    def test_setSteadyStateThreshold(self):
        self.rr.setSteadyStateThreshold(6)
        self.assertEqual(
            self.rr.getSteadyStateThreshold(), 6
        )

    def test_setTriggerInitialValue(self):
        self.rr.addEvent("E1", True, "S1 < 5", False)
        self.rr.addEventAssignment("E1", "S2", "100", True)
        self.rr.setTriggerInitialValue("E1", True)
        self.assertTrue(self.rr.getTriggerInitialValue("E1"))
        self.rr.setTriggerInitialValue("E1", False)
        self.assertFalse(self.rr.getTriggerInitialValue("E1"))

    def test_setValue(self):
        self.rr.setValue("S1", 5.5)
        self.assertEqual(5.5, self.rr.getValue("S1"))
        self.rr.setValue("kb", 0.25)
        self.assertEqual(0.25, self.rr.getValue("kb"))
        self.rr.setValue("init(S2)", 3.0)
        self.assertEqual(3.0, self.rr.getValue("init(S2)"))

    def test_simulate(self):
        expected = self.testModel.timeSeriesResult()
        settings = self.testModel.timeSeriesSettings()
        start = settings["start"]
        duration = settings["duration"]
        steps = settings["steps"]
        num = steps + 1
        self.rr.simulate(start, duration, num)
        print(expected)
        actual = self.rr.getSimulationData()
        print(actual)
        self.checkMatricesAlmostEqual(expected, actual, 4)

    def test_steadyState(self):
        expected = self.testModel.steadyState()
        self.rr.steadyState()
        actual = self.rr.getFloatingSpeciesAmountsNamedArray()
        print(expected)
        print(actual)
        self.assertAlmostEqual(expected["S1"], actual[0][0])
        self.assertAlmostEqual(expected["S2"], actual[0][1])

    def test_steadyStateNamedArray(self):
        expected = self.testModel.steadyState()
        self.rr.steadyState()
        actual = self.rr.steadyStateNamedArray()
        print(expected)
        print(actual)
        self.assertAlmostEqual(expected["S1"], actual[0][0])
        self.assertAlmostEqual(expected["S2"], actual[0][1])

    def test_steadyStateSelections(self):
        self.assertEqual(
            self.rr.steadyStateSelections,
            ["[S1]", "[S2]"]
        )

    def test_steadyStateSolver(self):
        self.assertIsInstance(
            self.rr.steadyStateSolver,
            SteadyStateSolver
        )

    def test_steadyStateSolverExists(self):
        self.assertTrue(self.rr.steadyStateSolverExists("nleq2"))
        self.assertFalse(self.rr.steadyStateSolverExists("newton"))  # not instantiated yet

    def test_steadyStateThresh(self):
        self.assertEqual(
            self.rr.steadyStateThresh,
            0.01
        )

    def test_timeCourseSelections(self):
        self.assertEqual(
            self.rr.timeCourseSelections,
            ['time', "[S1]", '[S2]']
        )

    def test_validateCurrentSBML(self):
        self.assertIsNone(self.rr.validateCurrentSBML())

    def test_load_model_with_large_recursion_limit(self):
        """
        This was a fun one. Tellurium crashed with version roadrunner 2.0.6
        because it imports plotly. Plotly imports Ipython.display, which
        imports jedi which changes the recursion depth with sys.setrecursionlimit.
        This caused roadrunner to crash. Here we write a test to resolve this problem.
        :return:
        """

        """
        Okay, so we can't call getIds() inside __getattr__. Why not? 
        No, actually - we can't call *anything. infinite recursion
        """
        import sys
        sys.setrecursionlimit(3000)
        m = RoadRunner(self.testModel.str())
        self.assertIsInstance(m, RoadRunner)

    def test_getitem_when_exists(self):
        import sys
        sys.setrecursionlimit(3000)
        m = RoadRunner(self.testModel.str())
        self.assertEqual(10.0, m["S1"])

    def test_getitem_when_not_exists(self):
        import sys
        sys.setrecursionlimit(3000)
        m = RoadRunner(self.testModel.str())
        with self.assertRaises(RuntimeError):
            s = m["S100"]

    def test_getitem_when_created_after_instantiation(self):
        import sys
        sys.setrecursionlimit(3000)
        m = RoadRunner(self.testModel.str())
        m.addSpeciesConcentration("S100", "default_compartment", 123.3, False, False, "", True)
        val = m["S100"]
        self.assertAlmostEqual(val, 123.3)

    def test_getitem_when_created_after_instantiation_dot_notation(self):
        import sys
        sys.setrecursionlimit(3000)
        m = RoadRunner(self.testModel.str())
        m.addSpeciesConcentration("S100", "default_compartment", 123.3, False, False, "", True)
        m._makeProperties()
        self.assertAlmostEqual(m.S100, 123.3)

    def test_simulateWithTimes(self):
        self.rr.resetToOrigin()
        self.rr.simulate(times = [0, 1, 5, 10])
        result = self.rr.getSimulationData()
        self.assertEqual(list(result[:,0]), [0, 1, 5, 10])

    def test_simulateWithNumpyIntTimes(self):
        self.rr.resetToOrigin()
        numpy_intvec = numpy.array([0, 1, 5, 10])

        self.rr.simulate(times = numpy_intvec)
        result = self.rr.getSimulationData()
        self.assertEqual(list(result[:,0]), [0, 1, 5, 10])

    # https://github.com/sys-bio/roadrunner/issues/1339
    # SimulateOptions is a long-lived object that gets mutated field-by-field
    # across repeated simulations, both from the C API and here, where 'opt'
    # is reused across two _simulate(opt) calls exactly like the C API reuses
    # its persistent options object. Setting 'opt.start'/'opt.end'/'opt.steps'
    # or 'opt.times' should each clear whichever of the other is now stale,
    # so times-mode and steps-mode are always freely interleavable regardless
    # of what a previous call left set on 'opt'.

    def test_simulateOptions_timesAfterSteps(self):
        opt = SimulateOptions()
        opt.start = 0
        opt.end = 9
        opt.steps = 3
        self.rr._simulate(opt)
        self.rr.reset()

        times = [0, 1, 2, 9]
        opt.times = times
        result = self.rr._simulate(opt)
        self.assertEqual(list(result[:, 0]), times)

    def test_simulateOptions_stepsAfterTimes(self):
        opt = SimulateOptions()
        opt.times = [0, 1, 5, 10, 20]
        self.rr._simulate(opt)
        self.rr.reset()

        opt.start = 0
        opt.end = 6
        opt.steps = 3
        result = self.rr._simulate(opt)
        self.assertEqual(list(result[:, 0]), [0, 2, 4, 6])

    def test_simulateOptions_largerTimesAfterTimes(self):
        opt = SimulateOptions()
        opt.times = [0, 5, 10]
        self.rr._simulate(opt)
        self.rr.reset()

        times2 = [0, 1, 2, 3, 10]
        opt.times = times2
        result = self.rr._simulate(opt)
        self.assertEqual(list(result[:, 0]), times2)

    def test_simulateOptions_smallerTimesAfterTimes(self):
        opt = SimulateOptions()
        opt.times = [0, 1, 2, 3, 10]
        self.rr._simulate(opt)
        self.rr.reset()

        times2 = [0, 5, 10]
        opt.times = times2
        result = self.rr._simulate(opt)
        self.assertEqual(list(result[:, 0]), times2)


def _sbml_with_param(param_id, species_id="S0"):
    return """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m">
<listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
<listOfSpecies><species id="{1}" compartment="c" initialAmount="10" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
<listOfParameters><parameter id="{0}" value="0.1" constant="true"/></listOfParameters>
<listOfReactions><reaction id="J0" reversible="false"><listOfReactants><speciesReference species="{1}" stoichiometry="1" constant="true"/></listOfReactants>
<kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>{0}</ci><ci>{1}</ci></apply></math></kineticLaw></reaction></listOfReactions>
</model></sbml>""".format(param_id, species_id)


class DynamicPropertyTests(unittest.TestCase):
    """Model ids exposed as attributes (r.k, r.S0_amt) must be per instance and
    must never replace attributes defined by the RoadRunner class."""

    def test_model_ids_readable_and_writable(self):
        r = RoadRunner(_sbml_with_param("k"))
        self.assertAlmostEqual(r.k, 0.1)
        self.assertAlmostEqual(r.S0_amt, 10)
        self.assertAlmostEqual(r.S0_conc, 10)
        self.assertAlmostEqual(r.S0, 10)
        self.assertAlmostEqual(r.c, 1)
        self.assertAlmostEqual(r.J0, 1.0)

        r.k = 0.5
        self.assertAlmostEqual(r["k"], 0.5)
        r.S0_amt = 4
        self.assertAlmostEqual(r["S0"], 4)

    def test_model_ids_in_dir(self):
        r = RoadRunner(_sbml_with_param("k"))
        names = dir(r)
        for n in ("k", "S0", "S0_amt", "S0_conc", "c", "J0", "reset"):
            self.assertIn(n, names)

    def test_id_named_like_method_does_not_shadow_it(self):
        # consequence 1: the id replaced the method on the class
        names = ["reset", "simulate", "model", "integrator", "selections", "load", "keys"]
        for name in names:
            with self.subTest(name=name):
                original = getattr(RoadRunner, name)
                with self.assertWarns(UserWarning):
                    r = RoadRunner(_sbml_with_param(name))
                self.assertIs(getattr(RoadRunner, name), original)
                self.assertAlmostEqual(r[name], 0.1)

    def test_reset_still_callable_when_id_is_reset(self):
        with self.assertWarns(UserWarning):
            r = RoadRunner(_sbml_with_param("reset"))
        r.reset()
        self.assertAlmostEqual(r["reset"], 0.1)

    def test_method_survives_loading_other_models(self):
        # consequence 2: the next load deleted the name from the class
        with self.assertWarns(UserWarning):
            r = RoadRunner(_sbml_with_param("reset"))
        r.load(_sbml_with_param("k"))
        other = RoadRunner(_sbml_with_param("k"))

        self.assertTrue(hasattr(RoadRunner, "reset"))
        r.reset()
        other.reset()

    def test_instances_do_not_share_properties(self):
        # consequence 3: properties came from the last loaded model
        a = RoadRunner(_sbml_with_param("ka"))
        b = RoadRunner(_sbml_with_param("kb"))

        self.assertAlmostEqual(a.ka, 0.1)
        self.assertAlmostEqual(b.kb, 0.1)
        self.assertFalse(hasattr(a, "kb"))
        self.assertFalse(hasattr(b, "ka"))
        self.assertNotIn("kb", dir(a))
        self.assertFalse(hasattr(RoadRunner, "ka"))
        self.assertFalse(hasattr(RoadRunner, "kb"))

        a.ka = 0.7
        self.assertAlmostEqual(a.ka, 0.7)
        self.assertAlmostEqual(b.kb, 0.1)

        # loading into one instance leaves the other untouched
        b.load(_sbml_with_param("kc"))
        self.assertAlmostEqual(a.ka, 0.7)
        self.assertAlmostEqual(b.kc, 0.1)
        self.assertFalse(hasattr(b, "kb"))

    def test_id_shared_with_other_instance_reset_sequence(self):
        # sequence from issue 1415
        a = RoadRunner(_sbml_with_param("k"))
        a.reset()
        with self.assertWarns(UserWarning):
            b = RoadRunner(_sbml_with_param("reset"))
        b.reset()
        a.reset()
        c = RoadRunner(_sbml_with_param("k"))
        c.reset()
        a.reset()
        self.assertTrue(hasattr(RoadRunner, "reset"))

    def test_disable_dynamic_properties(self):
        old = Config.getValue(Config.ROADRUNNER_DISABLE_PYTHON_DYNAMIC_PROPERTIES)
        self.addCleanup(Config.setValue, Config.ROADRUNNER_DISABLE_PYTHON_DYNAMIC_PROPERTIES, old)
        Config.setValue(Config.ROADRUNNER_DISABLE_PYTHON_DYNAMIC_PROPERTIES, True)

        r = RoadRunner(_sbml_with_param("reset"))
        r.reset()
        self.assertAlmostEqual(r["reset"], 0.1)
        self.assertFalse(hasattr(r, "S0_amt"))

    def test_non_model_attributes_still_settable(self):
        r = RoadRunner(_sbml_with_param("k"))
        r.myAttribute = 3
        self.assertEqual(r.myAttribute, 3)
        r.selections = ["time", "S0"]
        self.assertEqual(r.selections, ["time", "S0"])

    def test_pickle_restores_properties(self):
        import pickle
        r = RoadRunner(_sbml_with_param("k"))
        r2 = pickle.loads(pickle.dumps(r))
        self.assertAlmostEqual(r2.k, 0.1)
        self.assertAlmostEqual(r2.S0_amt, 10)

    def test_loadState_refreshes_properties(self):
        import tempfile
        a = RoadRunner(_sbml_with_param("ka", "SA"))
        b = RoadRunner(_sbml_with_param("kb", "SB"))
        self.assertAlmostEqual(b.SB_amt, 10)

        with tempfile.TemporaryDirectory() as d:
            fname = os.path.join(d, "state.rr")
            a.saveState(fname)
            b.loadState(fname)

        self.assertAlmostEqual(b.ka, 0.1)
        self.assertAlmostEqual(b.SA_amt, 10)
        self.assertAlmostEqual(b.SA_conc, 10)
        self.assertFalse(hasattr(b, "SB_amt"))
        self.assertFalse(hasattr(b, "kb"))
        self.assertNotIn("SB_amt", dir(b))
        self.assertIn("SA_amt", dir(b))

        b.SA_amt = 3
        self.assertAlmostEqual(b["SA"], 3)
        self.assertAlmostEqual(a.SA_amt, 10)

    def test_loadStateS_refreshes_properties(self):
        a = RoadRunner(_sbml_with_param("ka", "SA"))
        b = RoadRunner(_sbml_with_param("kb", "SB"))
        b.loadStateS(a.saveStateS())

        self.assertAlmostEqual(b.ka, 0.1)
        self.assertAlmostEqual(b.SA_amt, 10)
        self.assertFalse(hasattr(b, "SB_amt"))
        self.assertFalse(hasattr(b, "kb"))
        # the source instance is unaffected
        self.assertAlmostEqual(a.SA_amt, 10)
        self.assertFalse(hasattr(a, "SB_amt"))

    def test_loadStateS_into_empty_instance(self):
        a = RoadRunner(_sbml_with_param("ka", "SA"))
        b = RoadRunner()
        b.loadStateS(a.saveStateS())
        self.assertAlmostEqual(b.ka, 0.1)
        self.assertAlmostEqual(b.SA_amt, 10)

    def test_failed_loadStateS_keeps_properties(self):
        b = RoadRunner(_sbml_with_param("kb", "SB"))
        with self.assertRaises(Exception):
            b.loadStateS(bytes(100))
        self.assertAlmostEqual(b.kb, 0.1)
        self.assertAlmostEqual(b.SB_amt, 10)

    def test_failed_loadState_keeps_properties(self):
        b = RoadRunner(_sbml_with_param("kb", "SB"))
        with self.assertRaises(Exception):
            b.loadState(os.path.join(thisDir, "no_such_state_file.rr"))
        self.assertAlmostEqual(b.kb, 0.1)
        self.assertAlmostEqual(b.SB_amt, 10)

    def test_loadStateS_with_id_named_like_method(self):
        with self.assertWarns(UserWarning):
            a = RoadRunner(_sbml_with_param("reset", "SA"))
        state = a.saveStateS()
        b = RoadRunner(_sbml_with_param("kb", "SB"))
        with self.assertWarns(UserWarning):
            b.loadStateS(state)

        b.reset()
        self.assertAlmostEqual(b["reset"], 0.1)
        self.assertAlmostEqual(b.SA_amt, 10)
        self.assertTrue(hasattr(RoadRunner, "reset"))

    def test_pickle_restores_instance_specific_properties(self):
        import pickle
        a = RoadRunner(_sbml_with_param("ka", "SA"))
        b = RoadRunner(_sbml_with_param("kb", "SB"))
        a2 = pickle.loads(pickle.dumps(a))
        b2 = pickle.loads(pickle.dumps(b))

        self.assertAlmostEqual(a2.SA_amt, 10)
        self.assertAlmostEqual(b2.SB_amt, 10)
        self.assertFalse(hasattr(a2, "SB_amt"))
        self.assertFalse(hasattr(b2, "SA_amt"))
        self.assertAlmostEqual(a.SA_amt, 10)
        self.assertAlmostEqual(b.SB_amt, 10)

    def test_copy_has_independent_properties(self):
        import copy
        a = RoadRunner(_sbml_with_param("ka", "SA"))
        a2 = copy.deepcopy(a)
        a2.ka = 0.9
        self.assertAlmostEqual(a2.ka, 0.9)
        self.assertAlmostEqual(a.ka, 0.1)


class WrapperArgumentTypeTests(unittest.TestCase):
    """Calls with arguments of the wrong type fail, and ordinary calls still work.

    The type stub (roadrunner_typing.i and roadrunner_typing_overloads.i) declares these
    argument types. If a test here changes, change the stub to match.
    """

    def setUp(self) -> None:
        self.rr = RoadRunner(tmf.TestModelFactory("OpenLinearFlux").str())
        self.model = self.rr.getModel()

    def test_uint_parameter_is_an_integer(self):
        # uint parameters take Python ints; a negative value does not fit.
        with self.assertRaises(OverflowError):
            roadrunner.ExecutableModelFactory.regenerateModel(None, None, -1)
        with self.assertRaises(TypeError):
            roadrunner.ExecutableModelFactory.regenerateModel(None, None, "0")

    def test_create_model_from_a_stream_cannot_be_called_from_python(self):
        # No Python object converts to std::istream&, so neither overload matches.
        with self.assertRaises(TypeError):
            roadrunner.ExecutableModelFactory.createModel(None, 0)

    def test_fix_missing_stoich_takes_a_document_not_a_string(self):
        with self.assertRaises(TypeError):
            roadrunner.fixMissingStoichAndMath("<sbml/>")

    def test_wrong_argument_types_raise_type_error(self):
        calls = {
            "index given as a string": lambda: self.model.getFloatingSpeciesId("S1"),
            "thread count given as a string": lambda: roadrunner.RoadRunnerMap().setNumThreads("two"),
            "setting name given as an int": lambda: self.rr.getIntegrator().hasValue(7),
            "misspelled keyword": lambda: self.rr.simulate(pionts=10),
        }
        for name, call in calls.items():
            with self.subTest(name):
                with self.assertRaises(TypeError):
                    call()

    def test_abstract_classes_cannot_be_constructed(self):
        for cls in (
            roadrunner.Solver,
            roadrunner.Integrator,
            roadrunner.SteadyStateSolver,
            roadrunner.ExecutableModel,
        ):
            with self.subTest(cls.__name__):
                with self.assertRaises(AttributeError):
                    cls()

    def test_dictionary_vector_elements_are_pointers(self):
        vec = roadrunner.DictionaryVector()
        vec.push_back(None)
        self.assertEqual(len(vec), 1)
        self.assertIsNone(vec.front())
        self.assertIsNone(vec.back())
        # A dict is not converted to a Dictionary here, unlike in the other APIs.
        with self.assertRaises(TypeError):
            vec.push_back({"a": 1})

    def test_forward_sensitivity_solver_members(self):
        solver = roadrunner.ForwardSensitivitySolver(self.model)
        self.assertIsInstance(solver.whichParameters, tuple)
        # p, pbar and globalParameterMap read as opaque native pointers but are set
        # from Python sequences and dicts.
        for name in ("p", "pbar", "globalParameterMap"):
            with self.subTest(name):
                self.assertNotIsInstance(getattr(solver, name), (list, numpy.ndarray, dict))
        solver.p = [1.0] * 4
        solver.pbar = [1.0] * 4
        solver.globalParameterMap = {"kin": 1.0}
        solver.whichParameters = ["kin"]

    def test_state_is_saved_as_bytes(self):
        self.assertIsInstance(self.rr.saveStateS(), bytes)

    def test_default_arguments_still_work(self):
        roadrunner.Logger.setLevel()
        self.assertIsInstance(self.rr.getSeed(), int)
        self.assertIsInstance(roadrunner.getVersionStr(), str)

    def test_overloaded_constructors_still_work(self):
        self.assertIsNotNone(RoadRunner())
        self.assertIsNotNone(RoadRunner(3, 2))
        self.assertIsNotNone(RoadRunner(tmf.TestModelFactory("SimpleFlux").str()))
        self.assertEqual(list(roadrunner.IntVector([1, 2, 3])), [1, 2, 3])
        self.assertEqual(len(roadrunner.IntVector(4)), 4)


class NumpyArgumentTests(unittest.TestCase):
    """numpy scalars and arrays are accepted wherever the equivalent Python value is."""

    def setUp(self):
        self.rr = RoadRunner(tmf.TestModelFactory("OpenLinearFlux").str())
        self.model = self.rr.getModel()
        self.integrator = self.rr.getIntegrator()

    def test_numpy_integers_are_accepted_as_ints(self):
        expected = self.model.getFloatingSpeciesId(0)
        self.assertEqual(self.model.getFloatingSpeciesId(numpy.int64(0)), expected)
        self.assertEqual(self.model.getFloatingSpeciesId(numpy.int32(0)), expected)

    def test_numpy_floats_are_accepted_as_doubles(self):
        self.integrator.setValue("relative_tolerance", numpy.float32(0.5))
        self.assertEqual(self.integrator.getValue("relative_tolerance"), 0.5)
        self.integrator.setValue("relative_tolerance", numpy.float64(0.25))
        self.assertEqual(self.integrator.getValue("relative_tolerance"), 0.25)

    def test_numpy_scalars_are_accepted_as_settings(self):
        self.integrator.setValue("maximum_num_steps", numpy.int64(1000))
        self.assertEqual(self.integrator.getValue("maximum_num_steps"), 1000)
        self.integrator.setValue("stiff", numpy.bool_(False))
        self.assertFalse(self.integrator.getValue("stiff"))
        self.integrator.setValue("stiff", numpy.bool_(True))
        self.assertTrue(self.integrator.getValue("stiff"))

    def test_sequences_are_accepted_as_vector_settings(self):
        count = len(self.integrator.getAbsoluteToleranceVector())
        values = [1e-10 * (i + 1) for i in range(count)]
        for sequence in (
            values,
            tuple(values),
            numpy.array(values),
            numpy.array(values, dtype=numpy.float32),
        ):
            self.integrator.setValue("absolute_tolerance", sequence)
            # a float32 array holds the float32 rounding of the values
            expected = numpy.asarray(sequence, dtype=float).tolist()
            self.assertEqual(list(self.integrator.getValue("absolute_tolerance")), expected)

    def test_boolean_lists_are_accepted_as_vector_settings(self):
        count = len(self.integrator.getAbsoluteToleranceVector())
        self.integrator.setValue("absolute_tolerance", [True] + [False] * (count - 1))
        self.assertEqual(list(self.integrator.getValue("absolute_tolerance")), [1.0] + [0.0] * (count - 1))

    def test_float32_nan_and_inf_elements_are_kept(self):
        count = len(self.integrator.getAbsoluteToleranceVector())
        values = numpy.array([numpy.nan, numpy.inf] + [1.0] * (count - 2), dtype=numpy.float32)
        self.integrator.setValue("absolute_tolerance", values)
        result = list(self.integrator.getValue("absolute_tolerance"))
        self.assertTrue(numpy.isnan(result[0]))
        self.assertEqual(result[1:], values[1:].astype(float).tolist())

    def test_int64_array_elements_beyond_32_bits_are_kept(self):
        count = len(self.integrator.getAbsoluteToleranceVector())
        values = numpy.arange(count, dtype=numpy.int64) + 2**40
        self.integrator.setValue("absolute_tolerance", values)
        self.assertEqual(list(self.integrator.getValue("absolute_tolerance")), [float(v) for v in values])

    def test_pandas_series_are_accepted_as_vector_settings(self):
        count = len(self.integrator.getAbsoluteToleranceVector())
        values = [1e-10 * (i + 1) for i in range(count)]
        # a Series indexes by label, so the labels must not be used as positions
        for index in (range(5, 5 + count), [f"s{i}" for i in range(count)], range(count - 1, -1, -1)):
            self.integrator.setValue("absolute_tolerance", pandas.Series(values, index=index))
            self.assertEqual(list(self.integrator.getValue("absolute_tolerance")), values)

    def test_integer_arrays_are_accepted_as_vector_settings(self):
        count = len(self.integrator.getAbsoluteToleranceVector())
        self.integrator.setValue("absolute_tolerance", numpy.arange(1, count + 1, dtype=numpy.int32))
        self.assertEqual(list(self.integrator.getValue("absolute_tolerance")), [float(i) for i in range(1, count + 1)])

    def test_zero_dimensional_arrays_are_accepted_as_scalars(self):
        self.integrator.setValue("relative_tolerance", numpy.array(0.125))
        self.assertEqual(self.integrator.getValue("relative_tolerance"), 0.125)
        self.integrator.setValue("maximum_num_steps", numpy.array(1234))
        self.assertEqual(self.integrator.getValue("maximum_num_steps"), 1234)

    def test_vector_settings_of_the_wrong_length_are_rejected(self):
        count = len(self.integrator.getAbsoluteToleranceVector())
        for length in (count + 1, 0):
            with self.assertRaises(RuntimeError):
                self.integrator.setValue("absolute_tolerance", numpy.ones(length))

    def test_non_numeric_sequence_elements_are_rejected(self):
        count = len(self.integrator.getAbsoluteToleranceVector())
        for sequence in (["a"] * count, [None] * count, numpy.array(["a"] * count)):
            with self.assertRaises(RuntimeError):
                self.integrator.setValue("absolute_tolerance", sequence)

    def test_arrays_with_more_than_one_dimension_are_rejected(self):
        count = len(self.integrator.getAbsoluteToleranceVector())
        for shape in ((count, 1), (1, count), (count, count)):
            with self.assertRaises(RuntimeError):
                self.integrator.setValue("absolute_tolerance", numpy.ones(shape))

    def test_bytes_are_not_vector_settings(self):
        with self.assertRaises(RuntimeError):
            self.integrator.setValue("absolute_tolerance", b"ab")

    def test_integral_floats_are_accepted_as_ints(self):
        expected = self.model.getFloatingSpeciesId(0)
        self.assertEqual(self.model.getFloatingSpeciesId(0.0), expected)
        self.assertEqual(self.model.getFloatingSpeciesId(numpy.float64(0.0)), expected)

    def test_simulate_accepts_numpy_arguments(self):
        selections = self.rr.timeCourseSelections[:2]
        result = self.rr.simulate(0, 10, numpy.int64(11), numpy.array(selections))
        self.assertEqual(result.shape, (11, 2))
        result = self.rr.simulate(selections=numpy.array(selections), start=numpy.float32(0), end=numpy.int64(5))
        self.assertEqual(result.shape[1], 2)
        result = self.rr.simulate(times=numpy.array([0, 1, 2], dtype=numpy.float32))
        self.assertEqual(result.shape[0], 3)

    def test_simulate_options_times_accepts_numpy_arrays(self):
        options = roadrunner.SimulateOptions()
        options.times = numpy.array([0.0, 1.0, 2.0], dtype=numpy.float32)
        self.assertEqual(list(options.times), [0.0, 1.0, 2.0])

    def test_wrong_types_are_still_rejected(self):
        with self.assertRaises(TypeError):
            self.model.getFloatingSpeciesId("0")
        with self.assertRaises(TypeError):
            self.model.getFloatingSpeciesId(0.5)
        with self.assertRaises(TypeError):
            self.model.getFloatingSpeciesId(numpy.float64(0.5))


class SolverWithoutNativeObjectTests(unittest.TestCase):
    """A solver proxy that was never given its native object fails cleanly."""

    def test_missing_attributes_are_attribute_errors(self):
        for cls in (roadrunner.Solver, roadrunner.Integrator, roadrunner.SteadyStateSolver):
            with self.subTest(cls.__name__):
                solver = cls.__new__(cls)
                self.assertFalse(hasattr(solver, "no_such_attribute"))
                self.assertFalse(hasattr(solver, "this"))


if __name__ == "__main__":
    unittest.main()
