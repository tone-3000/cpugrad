// SPDX-FileCopyrightText: 2026 Majkey25
// SPDX-License-Identifier: MIT

#pragma once

// A small model for the GPU tests, written once for both backends: a dense layer to Channels channels, a dilated
// convolution, a LeakyReLU and a dense layer back to one channel

#include <memory>
#include <random>
#include <vector>

#include "CpuBackend.h"
#include "GpuBackend.h"
#include "GpuMiniBatchTrainer.h"
#include "ModelTrainer.h"

template <typename Backend, int Channels>
class GpuTestModelT : public Backend::template Model<1, 1>
{
	using Backend::template Model<1, 1>::trainingContext;

	template <int NumChannels>
	using Span = typename Backend::template Span<NumChannels>;

public:
	void Forward(const Span<1>& input, const Span<1>& output) override
	{
		auto& arena = trainingContext->GetBufferArena();

		arena.template GetBuffer<Channels>(rechannelOut, input.GetNumCols());
		arena.template GetBuffer<Channels>(hidden, output.GetNumCols());

		rechannel.Forward(input, rechannelOut);

		hidden.SetZero();	// convolutions add to their output
		conv.Forward(rechannelOut, hidden);

		activation.Forward(hidden, hidden);

		dense.Forward(hidden, output);
	}

	void Backward(const Span<1>& input, const Span<1>& dOutput, const Span<1>& dInput) override
	{
		(void)dInput;

		auto& arena = trainingContext->GetBufferArena();

		auto dHidden = arena.template GetScratchBuffer<Channels>(dOutput.GetNumCols());

		dense.Backward(hidden, dOutput, dHidden);

		activation.BackwardFromOutput(hidden, dHidden, dHidden);

		auto dRechannelOut = arena.template GetScratchBuffer<Channels>(input.GetNumCols());

		dRechannelOut.SetZero();
		conv.Backward(rechannelOut, dHidden, dRechannelOut);

		rechannel.BackwardNoDInput(input, dRechannelOut);

		arena.FreeScratchBuffer(dRechannelOut);
		arena.FreeScratchBuffer(dHidden);
	}

	size_t GetReceptiveField() override
	{
		return conv.GetReceptiveField();
	}

	// The CPU's backward pass keeps two buffers of up to the input's size in scratch memory
	size_t GetMaxScratchBufferSize(size_t inputBufferSize) override
	{
		return 2 * Channels * (inputBufferSize + GetReceptiveField() + 16);
	}

	size_t GetNumWeights() override
	{
		return rechannel.GetNumWeights() + conv.GetNumWeights() + dense.GetNumWeights();
	}

	void RandomizeWeights(std::mt19937& rand) override
	{
		rechannel.RandomizeWeights(rand);
		conv.RandomizeWeights(rand);
		dense.RandomizeWeights(rand);
	}

	void SetWeights(std::vector<float>::iterator& inWeights) override
	{
		rechannel.SetWeights(inWeights);
		conv.SetWeights(inWeights);
		dense.SetWeights(inWeights);
	}

	void GetWeights(std::vector<float>::iterator& outWeights) override
	{
		rechannel.GetWeights(outWeights);
		conv.GetWeights(outWeights);
		dense.GetWeights(outWeights);
	}

	void SetTrainingContext(typename Backend::Context* context) override
	{
		Backend::template Model<1, 1>::SetTrainingContext(context);

		rechannel.SetTrainingContext(context);
		conv.SetTrainingContext(context);
		activation.SetTrainingContext(context);
		dense.SetTrainingContext(context);
	}

private:
	typename Backend::template Dense<1, Channels, true> rechannel;
	typename Backend::template Conv1D<Channels, Channels, 6, true, 7> conv;
	typename Backend::template Activation<Channels> activation{ cpugrad::ActivationType::LeakyReLU };
	typename Backend::template Dense<Channels, 1, true> dense;

	typename Backend::template Buffer<Channels> rechannelOut;
	typename Backend::template Buffer<Channels> hidden;
};

template <int Channels>
using GpuTestTrainerT = cpugrad::ModelTrainerT<float, GpuTestModelT<cpugrad::CpuBackendT<float>, Channels>>;

// Trains mini-batches of the CPU trainer's model on the GPU. Throws std::runtime_error if there's no usable GPU.
template <int Channels>
auto MakeGpuTestTrainer(GpuTestTrainerT<Channels>& trainer)
{
	using GpuModel = GpuTestModelT<gpugrad::GpuBackend, Channels>;

	const size_t windowSamples = trainer.GetTrainingSize() + trainer.GetReceptiveField();
	const size_t floatsPerWindow = 5 * Channels * (windowSamples + 16);	// more than this model's buffers

	return std::make_unique<gpugrad::GpuMiniBatchTrainerT<GpuModel>>(std::make_unique<GpuModel>(), trainer.GetMiniBatchSize(), windowSamples, floatsPerWindow);
}

// Noise, softly clipped with a little of its own noise for the target
inline void MakeGpuTestSignals(size_t numSamples, std::vector<float>& input, std::vector<float>& target)
{
	std::mt19937 rand(123);
	std::normal_distribution<float> noise(0, 0.3f);

	input.resize(numSamples);
	target.resize(numSamples);

	for (size_t i = 0; i < numSamples; i++)
	{
		input[i] = noise(rand);
		target[i] = (0.4f * std::tanh(3 * input[i])) + (0.05f * noise(rand));
	}
}
