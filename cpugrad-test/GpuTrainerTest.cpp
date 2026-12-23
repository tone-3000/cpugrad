// SPDX-FileCopyrightText: 2026 Majkey25
// SPDX-License-Identifier: MIT

// Checks a mini-batch's weight gradients on the GPU against the CPU's: the convolution kernels for each number of
// channels, and the training losses

#include <iostream>
#include <string>

#include "GpuTestModel.h"

using namespace cpugrad;

static std::vector<float> input;
static std::vector<float> target;

template <int Channels>
bool Check(const std::string& loss)
{
	// Rounding, and for the losses, float FFTs
	constexpr double MaxModelDifference = 1e-5;
	constexpr double MaxLossDifference = 1e-3;

	GpuTestTrainerT<Channels> trainer(0, std::mt19937(123));

	trainer.SetLoss(ParseLossSpec(loss));
	trainer.SetMiniBatchTrainer(MakeGpuTestTrainer(trainer));

	const MiniBatchCheck check = trainer.CheckMiniBatchTrainer(input.data(), target.data(), input.size());
	const bool passed = (check.ModelDifference <= MaxModelDifference) && (check.LossDifference <= MaxLossDifference);

	std::cout << (passed ? "PASS  " : "FAIL  ") << Channels << " channels, " << loss << ": gradients differ by " << check.ModelDifference << " with MSE, "
		<< check.LossDifference << " with the loss (relative)" << std::endl;

	return passed;
}

int main()
{
	try
	{
		gpugrad::GpuDevice device;

		std::cout << device.GetName() << std::endl;
	}
	catch (const std::exception& e)
	{
		std::cout << "Skipped, no usable GPU: " << e.what() << std::endl;

		return 0;
	}

	MakeGpuTestSignals(20 * 8192, input, target);

	bool passed = true;

	const std::string defaultLoss = "mse:1,mrstft:0.0005";

	passed &= Check<1>(defaultLoss);
	passed &= Check<2>(defaultLoss);
	passed &= Check<3>(defaultLoss);
	passed &= Check<4>(defaultLoss);
	passed &= Check<8>(defaultLoss);
	passed &= Check<16>(defaultLoss);
	passed &= Check<96>(defaultLoss);	// more outputs than a workgroup has threads

	for (const std::string loss : { "mrstft:1", "mrstft:1:sc=1", "mrstft:1:sc=1:logmag=0", "mse:1,mrstft:0.0005:sc=1:floor=-60", "esr" })
		passed &= Check<4>(loss);

	std::cout << (passed ? "All passed" : "FAILED") << std::endl;

	return passed ? 0 : 1;
}
