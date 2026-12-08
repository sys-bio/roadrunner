//
// Created by Ciaran on 26/05/2021.
//

#include "gtest/gtest.h"
#include "rrConfig.h"
#include "rrLogger.h"
#include "Poco/Path.h" // for Poco::Path::home, which is used in rrConfig.cpp
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <limits>

using namespace rr;

class ConfigTests : public ::testing::Test {
public:
    std::filesystem::path fname;

    ConfigTests() {
        Config::resetToDefaults();
        const ::testing::TestInfo *info = ::testing::UnitTest::GetInstance()->current_test_info();
        fname = std::filesystem::temp_directory_path() /
                (std::string("rr.config.") + info->test_suite_name() + "." + info->name());
        std::ofstream of(fname);
        of << "LOADSBMLOPTIONS_OPTIMIZE_GVN: true" << std::endl;
        of << "SIMULATEOPTIONS_MINIMUM_TIMESTEP: 1e-4" << std::endl;
        of << "STEADYSTATE_APPROX: true" << std::endl;
        of.close();
    }

    ~ConfigTests() {
        if (std::filesystem::exists(fname)) {
            std::filesystem::remove(fname);
        }
    }
};

TEST_F(ConfigTests, getString) {
    std::filesystem::path fname = std::filesystem::current_path() / "here.log";
    Config::setValue(Config::LOGGER_LOG_FILE_PATH, fname.string());
    std::string stringRep = Config::getString(Config::LOGGER_LOG_FILE_PATH);
    ASSERT_STREQ(("'" + fname.string() + "'").c_str(), stringRep.c_str());
}

TEST_F(ConfigTests, getInt) {
    int x = Config::getInt(Config::STEADYSTATE_APPROX_MAX_STEPS);
    ASSERT_EQ(x, 10000);
}

TEST_F(ConfigTests, getBool) {
    bool validate = Config::getBool(Config::VALIDATION_IN_REGENERATION);
    ASSERT_TRUE(validate);
}

TEST_F(ConfigTests, getDouble) {
    double value = Config::getDouble(Config::STEADYSTATE_MINIMUM_DAMPING);
    ASSERT_NEAR(1e-20, value, 1e-16);
}

// not cross platform
//TEST_F(ConfigTests, getConfigFilePathFromEnvVariable) {
//    putenv(("ROADRUNNER_CONFIG=" + fname.string()).c_str());
//    std::string fp = Config::getConfigFilePath();
//    ASSERT_STREQ(fname.string().c_str(), fp.c_str());
//}

TEST_F(ConfigTests, getConfigFilePathFromHOME) {
    std::filesystem::path conf = Poco::Path::home(); // get home directory. There is no standard C++ for this
    conf = conf / "roadrunner.conf";
    // if this file already exists on disk, we don't want to overwrite or delete it
    const bool created = !std::filesystem::exists(conf);
    if (created) {
        std::ofstream of(conf); // write empty file so it exists
        of.close(); // make sure file is closed
    }
    std::string fp = Config::getConfigFilePath();
    ASSERT_STREQ(fp.c_str(), conf.string().c_str());
    if (created) {
        std::filesystem::remove(conf);
    }
}

TEST_F(ConfigTests, getAndSetValue) {
    Config::setValue(Config::ROADRUNNER_JACOBIAN_STEP_SIZE, 0.1);
    ASSERT_NEAR(0.1, Config::getValue(Config::ROADRUNNER_JACOBIAN_STEP_SIZE), 1e-7);
}

TEST_F(ConfigTests, readConfigFile) {
    Config::readConfigFile(fname.string());
    ASSERT_TRUE((bool) Config::getValue(Config::LOADSBMLOPTIONS_OPTIMIZE_GVN));
    ASSERT_NEAR(Config::getValue(Config::SIMULATEOPTIONS_MINIMUM_TIMESTEP), 1e-4, 1e-3);
    ASSERT_TRUE((bool) Config::getValue(Config::STEADYSTATE_APPROX));
}

TEST_F(ConfigTests, writeConfigFile) {
    std::filesystem::path config = std::filesystem::current_path() / "roadrunner.conf";
    Config::setValue(Config::STEADYSTATE_APPROX_TIME, 50.5);
    Config::writeConfigFile(config.string());
    ASSERT_TRUE(std::filesystem::exists(config));
    // now read the config
    std::ifstream inStream(config);
    if (!inStream) {
        throw std::logic_error("No file found at " + config.string());
    }
    bool found = false;
    std::string line;
    while (std::getline(inStream, line)) {
        if (line.find("STEADYSTATE_APPROX_TIME: 50.5") != std::string::npos){
            found = true;
        }
    }
    ASSERT_TRUE(found);
    inStream.close();
    // clean up after ourselves.
    if(std::filesystem::exists(config)){
        std::filesystem::remove(config);
    }
}

TEST_F(ConfigTests, stringToKey){
    ASSERT_EQ(0, Config::stringToKey("LOADSBMLOPTIONS_CONSERVED_MOIETIES"));
}

TEST_F(ConfigTests, ResetToDefaults) {
    Config::setValue(Config::LLVM_BACKEND, Config::LLVM_BACKEND_VALUES::MCJIT);
    Config::setValue(Config::STEADYSTATE_APPROX_MAX_STEPS, 5);
    Config::resetToDefaults();
    ASSERT_EQ(Config::LLVM_BACKEND_VALUES::LLJIT, Config::getValue(Config::LLVM_BACKEND).getAs<int>());
    ASSERT_EQ(10000, Config::getInt(Config::STEADYSTATE_APPROX_MAX_STEPS));
}

TEST_F(ConfigTests, DefaultLLVMBackendIsLLJit) {
    ASSERT_EQ(Config::LLVM_BACKEND_VALUES::LLJIT, Config::getValue(Config::LLVM_BACKEND).getAs<int>());
}

TEST_F(ConfigTests, DefaultLLJitOptLevelIsNone) {
    ASSERT_EQ(Config::LLJIT_OPTIMIZATION_LEVELS::NONE,
              Config::getValue(Config::LLJIT_OPTIMIZATION_LEVEL).getAs<int>());
}

TEST_F(ConfigTests, DefaultLLJitNumThreadsIs0) {
    ASSERT_EQ(0, Config::getValue(Config::LLJIT_NUM_THREADS).getAs<int>());
}

TEST_F(ConfigTests, DefaultMallocTrimAfterLoadIsOff) {
    ASSERT_FALSE(Config::getValue(Config::MALLOC_TRIM_AFTER_LOAD).getAs<bool>());
}

TEST_F(ConfigTests, SetMallocTrimAfterLoad) {
    Config::setValue(Config::MALLOC_TRIM_AFTER_LOAD, true);
    ASSERT_TRUE(Config::getValue(Config::MALLOC_TRIM_AFTER_LOAD).getAs<bool>());
    Config::setValue(Config::MALLOC_TRIM_AFTER_LOAD, false);
    ASSERT_FALSE(Config::getValue(Config::MALLOC_TRIM_AFTER_LOAD).getAs<bool>());
}

TEST_F(ConfigTests, DefaultAlgebraicRuleMaxFormulaSizeIsOneMillion) {
    ASSERT_EQ(1000000, Config::getValue(Config::ALGEBRAIC_RULE_MAX_FORMULA_SIZE).getAs<std::int64_t>());
}

TEST_F(ConfigTests, SetAlgebraicRuleMaxFormulaSizeByName) {
    ASSERT_EQ(Config::ALGEBRAIC_RULE_MAX_FORMULA_SIZE, Config::stringToKey("ALGEBRAIC_RULE_MAX_FORMULA_SIZE"));
    Config::setValue(Config::ALGEBRAIC_RULE_MAX_FORMULA_SIZE, Setting(std::int64_t(5000)));
    ASSERT_EQ(5000, Config::getValue(Config::ALGEBRAIC_RULE_MAX_FORMULA_SIZE).getAs<std::int64_t>());
    Config::setValue(Config::ALGEBRAIC_RULE_MAX_FORMULA_SIZE, Setting(std::int64_t(1000000)));
}

TEST_F(ConfigTests, ReadConfigFileLLVMBackendKeys) {
    std::filesystem::path conf = std::filesystem::current_path() / "rr_llvm_keys.config";
    {
        std::ofstream of(conf);
        of << "LLVM_BACKEND: 0" << std::endl;
        of << "LLJIT_OPTIMIZATION_LEVEL: 1" << std::endl;
        of << "LLJIT_NUM_THREADS: 3" << std::endl;
    }
    Config::readConfigFile(conf.string());
    std::filesystem::remove(conf);
    ASSERT_EQ(Config::LLVM_BACKEND_VALUES::MCJIT, Config::getValue(Config::LLVM_BACKEND).getAs<int>());
    ASSERT_EQ(Config::LLJIT_OPTIMIZATION_LEVELS::LESS,
              Config::getValue(Config::LLJIT_OPTIMIZATION_LEVEL).getAs<int>());
    ASSERT_EQ(3, Config::getValue(Config::LLJIT_NUM_THREADS).getAs<int>());
}

TEST_F(ConfigTests, WriteConfigFileLLVMBackendKeys) {
    std::filesystem::path conf = std::filesystem::current_path() / "rr_llvm_keys_out.config";
    Config::setValue(Config::LLVM_BACKEND, Config::LLVM_BACKEND_VALUES::MCJIT);
    Config::setValue(Config::LLJIT_OPTIMIZATION_LEVEL, Config::LLJIT_OPTIMIZATION_LEVELS::LESS);
    Config::setValue(Config::LLJIT_NUM_THREADS, 3);
    Config::writeConfigFile(conf.string());
    std::ifstream inStream(conf);
    ASSERT_TRUE(inStream.good());
    bool foundBackend = false;
    bool foundOptLevel = false;
    bool foundNumThreads = false;
    std::string line;
    while (std::getline(inStream, line)) {
        if (line.find("LLVM_BACKEND: 0") != std::string::npos) foundBackend = true;
        if (line.find("LLJIT_OPTIMIZATION_LEVEL: 1") != std::string::npos) foundOptLevel = true;
        if (line.find("LLJIT_NUM_THREADS: 3") != std::string::npos) foundNumThreads = true;
    }
    inStream.close();
    std::filesystem::remove(conf);
    ASSERT_TRUE(foundBackend);
    ASSERT_TRUE(foundOptLevel);
    ASSERT_TRUE(foundNumThreads);
}

TEST_F(ConfigTests, SetLLVMBackendToLLJit){
    Config::setValue(Config::LLVM_BACKEND, Config::LLVM_BACKEND_VALUES::LLJIT);
    int llvmBackendValue = Config::getValue(Config::LLVM_BACKEND).getAs<int>();
    ASSERT_EQ(1, llvmBackendValue);
}

TEST_F(ConfigTests, SetLLVMBackendToMCJit){
    Config::setValue(Config::LLVM_BACKEND, Config::LLVM_BACKEND_VALUES::MCJIT);
    int llvmBackendValue = Config::getValue(Config::LLVM_BACKEND).getAs<int>();
    ASSERT_EQ(0, llvmBackendValue);
}

TEST_F(ConfigTests, SetLLJitOptLevelToNone){
    Config::setValue(Config::LLJIT_OPTIMIZATION_LEVEL, Config::LLJIT_OPTIMIZATION_LEVELS::NONE);
    int llvmOptLevel = Config::getValue(Config::LLJIT_OPTIMIZATION_LEVEL).getAs<int>();
    ASSERT_EQ(0, llvmOptLevel);
}

TEST_F(ConfigTests, SetLLJitOptLevelToLess){
    Config::setValue(Config::LLJIT_OPTIMIZATION_LEVEL, Config::LLJIT_OPTIMIZATION_LEVELS::LESS);
    int llvmOptLevel = Config::getValue(Config::LLJIT_OPTIMIZATION_LEVEL).getAs<int>();
    ASSERT_EQ(1, llvmOptLevel);
}

TEST_F(ConfigTests, SetLLJitOptLevelToDefault){
    Config::setValue(Config::LLJIT_OPTIMIZATION_LEVEL, Config::LLJIT_OPTIMIZATION_LEVELS::DEFAULT);
    int llvmOptLevel = Config::getValue(Config::LLJIT_OPTIMIZATION_LEVEL).getAs<int>();
    ASSERT_EQ(2, llvmOptLevel);
}

TEST_F(ConfigTests, SetLLJitOptLevelToAggressive){
    Config::setValue(Config::LLJIT_OPTIMIZATION_LEVEL, Config::LLJIT_OPTIMIZATION_LEVELS::AGGRESSIVE);
    int llvmOptLevel = Config::getValue(Config::LLJIT_OPTIMIZATION_LEVEL).getAs<int>();
    ASSERT_EQ(3, llvmOptLevel);
}

TEST_F(ConfigTests, SetLLJitNumThreadsTo7){
    // only print out the default value, which will
    // be different on different machines ==> bad test
    Config::setValue(Config::LLJIT_NUM_THREADS, 7);
    int numThreads = Config::getValue(Config::LLJIT_NUM_THREADS);
    ASSERT_EQ(7, numThreads);
}

TEST_F(ConfigTests, SetSeedToNighMaxValues) {
    uint64_t seedval = (std::numeric_limits<uint64_t>::max)() - 5;
    Config::setValue(Config::RANDOM_SEED, seedval);
    rr::Setting seed_as_setting = Config::getValue(Config::RANDOM_SEED);
    uint64_t seed = seed_as_setting.getAs<uint64_t>();
    ASSERT_EQ(seedval, seed);

    ASSERT_THROW(seed_as_setting.getAs<int64_t>(), std::invalid_argument);
    ASSERT_THROW(seed_as_setting.getAs<unsigned int>(), std::invalid_argument);
    ASSERT_THROW(seed_as_setting.getAs<int>(), std::invalid_argument);
    ASSERT_THROW(seed_as_setting.getAs<string>(), std::invalid_argument);
    string seedstr = seed_as_setting.toString();

    seedval = (std::numeric_limits<int64_t>::max)() - 5;
    Config::setValue(Config::RANDOM_SEED, seedval);
    seed_as_setting = Config::getValue(Config::RANDOM_SEED);
    seed = seed_as_setting.getAs<uint64_t>();
    ASSERT_EQ(seedval, seed);
    seed = seed_as_setting.getAs<int64_t>();
    ASSERT_EQ(seedval, seed);
    ASSERT_THROW(seed_as_setting.getAs<unsigned int>(), std::invalid_argument);
    ASSERT_THROW(seed_as_setting.getAs<int>(), std::invalid_argument);
    ASSERT_THROW(seed_as_setting.getAs<string>(), std::invalid_argument);
    seedstr = seed_as_setting.toString();

    seedval = (std::numeric_limits<unsigned int>::max)() - 5;
    Config::setValue(Config::RANDOM_SEED, seedval);
    seed_as_setting = Config::getValue(Config::RANDOM_SEED);
    seed = seed_as_setting.getAs<uint64_t>();
    ASSERT_EQ(seedval, seed);
    seed = seed_as_setting.getAs<int64_t>();
    ASSERT_EQ(seedval, seed);
    seed = seed_as_setting.getAs<unsigned int>();
    ASSERT_EQ(seedval, seed);
    ASSERT_THROW(seed_as_setting.getAs<int>(), std::invalid_argument);
    ASSERT_THROW(seed_as_setting.getAs<string>(), std::invalid_argument);
    seedstr = seed_as_setting.toString();

    seedval = (std::numeric_limits<int>::max)() - 5;
    Config::setValue(Config::RANDOM_SEED, seedval);
    seed_as_setting = Config::getValue(Config::RANDOM_SEED);
    seed = seed_as_setting.getAs<uint64_t>();
    ASSERT_EQ(seedval, seed);
    seed = seed_as_setting.getAs<int64_t>();
    ASSERT_EQ(seedval, seed);
    seed = seed_as_setting.getAs<unsigned int>();
    ASSERT_EQ(seedval, seed);
    seed = seed_as_setting.getAs<int>();
    ASSERT_EQ(seedval, seed);
    ASSERT_THROW(seed_as_setting.getAs<string>(), std::invalid_argument);
    seedstr = seed_as_setting.toString();
}


TEST_F(ConfigTests, NearZeroStepSizeByName) {
    ASSERT_EQ(Config::METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE,
              Config::stringToKey("METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE"));
    ASSERT_DOUBLE_EQ(1.5e-8, Config::getDouble(Config::METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE));
}

TEST_F(ConfigTests, NearZeroStepSizeAcceptsPositiveNumbers) {
    Config::setValue(Config::METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE, 1e-30);
    EXPECT_DOUBLE_EQ(1e-30, Config::getDouble(Config::METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE));
    // a whole number is stored as a double
    Config::setValue(Config::METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE, 1);
    EXPECT_DOUBLE_EQ(1.0, Config::getDouble(Config::METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE));
}

TEST_F(ConfigTests, NearZeroStepSizeRefusesOtherValues) {
    const Config::Keys key = Config::METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE;
    const double refused[] = {0.0, -1e-8, std::numeric_limits<double>::denorm_min(),
                              std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()};
    for (double value : refused) {
        EXPECT_THROW(Config::setValue(key, value), std::invalid_argument) << value;
    }
    EXPECT_THROW(Config::setValue(key, 0), std::invalid_argument);
    EXPECT_THROW(Config::setValue(key, true), std::invalid_argument);
    EXPECT_THROW(Config::setValue(key, "small"), std::invalid_argument);
    EXPECT_DOUBLE_EQ(1.5e-8, Config::getDouble(key));
}

TEST_F(ConfigTests, ReadConfigFileNearZeroStepSize) {
    const Config::Keys key = Config::METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE;
    {
        std::ofstream of(fname);
        of << "METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE: 0" << std::endl;
        of << "LLJIT_NUM_THREADS: 3" << std::endl;
    }
    // a refused value is skipped, and the rest of the file is still read
    Config::readConfigFile(fname.string());
    EXPECT_DOUBLE_EQ(1.5e-8, Config::getDouble(key));
    EXPECT_EQ(3, Config::getValue(Config::LLJIT_NUM_THREADS).getAs<int>());
    {
        std::ofstream of(fname);
        of << "METABOLIC_CONTROL_ANALYSIS_NEAR_ZERO_STEP_SIZE: 2e-9" << std::endl;
    }
    Config::readConfigFile(fname.string());
    EXPECT_DOUBLE_EQ(2e-9, Config::getDouble(key));
}

TEST_F(ConfigTests, ReadConfigFileAtInformationLogLevel) {
    {
        std::ofstream of(fname);
        of << "STEADYSTATE_APPROX_MAX_STEPS: 77" << std::endl;
        of << "SIMULATEOPTIONS_MINIMUM_TIMESTEP: 1e-4" << std::endl;
        of << "STEADYSTATE_APPROX: true" << std::endl;
        of << "LLJIT_NUM_THREADS: 3" << std::endl;
    }
    // each value read is logged at this level
    const int level = Logger::getLevel();
    Logger::setLevel(Logger::LOG_INFORMATION);
    EXPECT_NO_THROW(Config::readConfigFile(fname.string()));
    Logger::setLevel(level);
    EXPECT_EQ(77, Config::getInt(Config::STEADYSTATE_APPROX_MAX_STEPS));
    EXPECT_DOUBLE_EQ(1e-4, Config::getDouble(Config::SIMULATEOPTIONS_MINIMUM_TIMESTEP));
    EXPECT_TRUE(Config::getBool(Config::STEADYSTATE_APPROX));
    EXPECT_EQ(3, Config::getValue(Config::LLJIT_NUM_THREADS).getAs<int>());
}

// The first access to Config reads the configuration file.  That happens once
// in a process, so it is checked in a new one.
TEST(ConfigStartupDeathTest, ReadsConfigFileOnFirstAccess) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    const std::filesystem::path conf = std::filesystem::temp_directory_path() / "rr.config.startup";
    {
        std::ofstream of(conf);
        of << "LLJIT_NUM_THREADS: 3" << std::endl;
    }
    // the new process inherits the environment
#ifdef _WIN32
    _putenv_s("ROADRUNNER_CONFIG", conf.string().c_str());
#else
    setenv("ROADRUNNER_CONFIG", conf.string().c_str(), 1);
#endif
    EXPECT_EXIT(std::exit(Config::getValue(Config::LLJIT_NUM_THREADS).getAs<int>()),
                ::testing::ExitedWithCode(3), "");
#ifdef _WIN32
    _putenv_s("ROADRUNNER_CONFIG", "");
#else
    unsetenv("ROADRUNNER_CONFIG");
#endif
    std::filesystem::remove(conf);
}
