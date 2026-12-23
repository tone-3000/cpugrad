// SPDX-FileCopyrightText: 2026 Majkey25
// SPDX-License-Identifier: MIT

// Checks validation on the GPU (ModelTrainerT::SetValidateOnMiniBatchTrainer()): the same training run, validated on the
// CPU and on the GPU, has to report the same losses and keep the same epoch. Covers validation sections that are shorter
// than a training window, exactly one, that end within one, and that need more than one mini-batch of windows.

#include <cmath>
#include <iostream>

#include "GpuTestModel.h"

using namespace cpugrad;

static constexpr int Channels = 4;

using GpuTrainer = gpugrad::GpuMiniBatchTrainerT<GpuTestModelT<gpugrad::GpuBackend, Channels>>;

struct Results
{
	std::vector<double> Losses;	// by epoch
	std::vector<float> BestWeights;
	size_t BestEpoch = 0;
};

static Results Train(bool validateOnGpu, size_t numThreads, const std::vector<float>& input, std::vector<float>& target, size_t numValidationSamples)
{
	GpuTestTrainerT<Channels> trainer(numThreads, std::mt19937(123));

	Results results;

	trainer.SetLoss(ParseLossSpec("mse:1,mrstft:0.0005"));
	trainer.SetMiniBatchTrainer(MakeGpuTestTrainer(trainer));
	trainer.SetValidateOnMiniBatchTrainer(validateOnGpu);
	trainer.SetMaxEpochs(4);

	trainer.SetEpochCallback([&](size_t epoch, double loss)
		{
			(void)epoch;

			results.Losses.push_back(loss);

			return true;
		});

	const size_t numTrainingSamples = input.size() - numValidationSamples;

	trainer.TrainModel(input.data(), target.data(), numTrainingSamples, input.data() + numTrainingSamples, target.data() + numTrainingSamples, numValidationSamples);

	results.BestWeights = trainer.GetBestWeights();
	results.BestEpoch = trainer.GetBestEpoch();

	return results;
}

static bool Check(size_t numThreads, size_t numValidationSamples)
{
	std::vector<float> input;
	std::vector<float> target;

	MakeGpuTestSignals((20 * 8192) + numValidationSamples, input, target);

	const Results cpu = Train(false, numThreads, input, target, numValidationSamples);
	const Results gpu = Train(true, numThreads, input, target, numValidationSamples);

	double difference = (cpu.Losses.size() == gpu.Losses.size()) ? 0 : INFINITY;

	for (size_t i = 0; std::isfinite(difference) && (i < cpu.Losses.size()); i++)
		difference = std::max(difference, std::abs(gpu.Losses[i] - cpu.Losses[i]) / cpu.Losses[i]);

	// Where validation runs doesn't change training, so the weights are the same to the last bit
	const bool passed = (difference < 1e-5) && (cpu.BestEpoch == gpu.BestEpoch) && (cpu.BestWeights == gpu.BestWeights);

	std::cout << (passed ? "PASS  " : "FAIL  ") << numValidationSamples << " validation samples, " << (numThreads ? std::to_string(numThreads) : "all") << " threads: losses differ by "
		<< difference << " (relative), best epoch " << cpu.BestEpoch << " and " << gpu.BestEpoch << std::endl;

	return passed;
}

// Whether the GPU says it can validate on this many samples: training falls back to the CPU without a word if not
static bool CheckSupport(size_t numValidationSamples, bool expected)
{
	GpuTestTrainerT<Channels> trainer;

	const std::vector<float> input(numValidationSamples);

	const bool passed = (MakeGpuTestTrainer(trainer)->SetValidationData(input.data(), input.size()) == expected);

	std::cout << (passed ? "PASS  " : "FAIL  ") << numValidationSamples << " validation samples " << (expected ? "run" : "don't run") << " on the GPU" << std::endl;

	return passed;
}

int main()
{
	size_t windowSamples = 0;

	try
	{
		GpuTestTrainerT<Channels> trainer;

		windowSamples = trainer.GetTrainingSize() + trainer.GetReceptiveField();

		std::cout << MakeGpuTestTrainer(trainer)->GetDescription() << std::endl;
	}
	catch (const std::exception& e)
	{
		std::cout << "Skipped, no usable GPU: " << e.what() << std::endl;

		return 0;
	}

	bool passed = CheckSupport(windowSamples - 1, false);

	passed &= CheckSupport(windowSamples, true);

	for (const size_t numThreads : { 0, 1 })
	{
		for (const size_t numSamples : { windowSamples - 1, windowSamples, windowSamples + 1, windowSamples + (17 * 8192) + 1000 })
			passed &= Check(numThreads, numSamples);
	}

	std::cout << (passed ? "All passed" : "FAILED") << std::endl;

	return passed ? 0 : 1;
}
