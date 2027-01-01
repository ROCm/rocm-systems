/*
Copyright (c) 2024 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include "hip_test_params.hh"
#include "hip_test_parameters.hh"
#include "hip_test_context.hh"

void TestParameterStore::initialize() {
    // Load all level parameters from generated compile-time constants
    auto allParams = TestParameters::initializeLevelParameters();
    
    for (const auto& [levelName, params] : allParams) {
        levelMemorySizes[levelName] = params.memory_sizes;
        levelBlockSizes[levelName] = params.block_sizes;
        levelAtomicsIterations[levelName] = params.atomics_iterations;
        levelThreadfenceIterations[levelName] = params.threadfence_iterations;
        levelPerfIterations[levelName] = params.perf_iterations;
        levelPerfWarmups[levelName] = params.perf_warmups;
        levelCgIterations[levelName] = params.cg_iterations;
        levelMathAccuracyIterations[levelName] = params.math_accuracy_iterations;
        levelMathAccuracyMaxMemoryPercentage[levelName] = params.math_accuracy_max_memory_percentage;
        levelMathMaxMemory[levelName] = params.math_max_memory;
        levelMathReductionFactor[levelName] = params.math_reduction_factor;
        LogPrintf("[TestParameterStore] %s: %zu memory sizes, %zu block sizes\n",
                  levelName.c_str(), params.memory_sizes.size(), 
                  params.block_sizes.size());
    }
    
    LogPrintf("[TestParameterStore] Initialization complete - %zu levels loaded\n", allParams.size());
}

void TestParameterStore::loadLevelConfig(const std::string& level) {
    currentTestLevel = level;
    
    if (levelMemorySizes.count(level)) {
        const auto& memSizes = levelMemorySizes.at(level);
        const auto& blkSizes = levelBlockSizes.at(level);
        
        LogPrintf("[TestParameterStore] Activating level: %s\n", level.c_str());
        
        // Safely print memory sizes range
        if (!memSizes.empty()) {
            LogPrintf("[TestParameterStore]   Memory sizes: %zu (%zu bytes to %zu bytes)\n",
                      memSizes.size(), memSizes.front(), memSizes.back());
        } else {
            LogPrintf("[TestParameterStore]   Memory sizes: 0 (empty)\n%s", "");
        }
        
        // Safely print block sizes range
        if (!blkSizes.empty()) {
            LogPrintf("[TestParameterStore]   Block sizes: %zu (%d to %d)\n",
                      blkSizes.size(), blkSizes.front(), blkSizes.back());
        } else {
            LogPrintf("[TestParameterStore]   Block sizes: 0 (empty)\n%s", "");
        }
        
        LogPrintf("[TestParameterStore]   Iterations: atomics %d, threadfence %d, perf %d (warmups %d)\n",
                  getAtomicsIterationsForCurrentLevel(), getThreadfenceIterationsForCurrentLevel(),
                  getPerfIterationsForCurrentLevel(), getPerfWarmupsForCurrentLevel());
    } else {
        LogPrintf("[TestParameterStore] Warning: Level '%s' not found, using defaults\n", level.c_str());
    }
}

void TestParameterStore::clear() {
    currentTestLevel.clear();
    levelMemorySizes.clear();
    levelBlockSizes.clear();
    levelAtomicsIterations.clear();
    levelThreadfenceIterations.clear();
    levelPerfIterations.clear();
    levelPerfWarmups.clear();
    levelCgIterations.clear();
    levelMathAccuracyIterations.clear();
    levelMathAccuracyMaxMemoryPercentage.clear();
    levelMathMaxMemory.clear();
    levelMathReductionFactor.clear();
}
