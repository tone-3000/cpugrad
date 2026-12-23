// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

// A complex FFT of size M (a power of 2, at most MAX_FFT_M) in shared memory, by one workgroup: radix-4 Stockham, after
// one radix-2 pass if log2 M is odd, so the result is in natural order. The twiddle factors come from a table in the
// arena: TABLE_N complex values exp(-2 pi i j / TABLE_N), computed in double on the CPU and rounded once, which keeps
// float FFT error low.
//
// Include after common.glsl, with M, TABLE_N and "uint twiddleTable" (the table's arena offset) defined. The arrays
// have room for M + 1 values, so a kernel can keep a real FFT's N / 2 + 1 bins in one.

#define MAX_FFT_M 1024

shared vec2 fftA[MAX_FFT_M + 1];
shared vec2 fftB[MAX_FFT_M + 1];

vec2 ComplexMul(vec2 a, vec2 b)
{
	return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// exp(-2 pi i index / TABLE_N)
vec2 Twiddle(uint index)
{
	return vec2(arena[twiddleTable + 2 * index], arena[twiddleTable + 2 * index + 1]);
}

// Transforms fftA in place (the passes alternate between fftA and fftB; an odd number ends with a copy back). Starts
// and ends with a barrier, so fftA can be written before and read after.
void ComplexFft()
{
	const uint lane = gl_LocalInvocationIndex;
	const uint quarter = M / 4;

	barrier();

	bool inA = true;
	uint ns = 1;

	// An odd power of 2 starts with a radix-2 pass, which needs no twiddles
	if ((findMSB(M) & 1) != 0)
	{
		const uint half_ = M / 2;

		for (uint j = lane; j < half_; j += LOCAL_SIZE)
		{
			const vec2 v0 = fftA[j];
			const vec2 v1 = fftA[j + half_];

			fftB[2 * j] = v0 + v1;
			fftB[2 * j + 1] = v0 - v1;
		}

		inA = false;
		ns = 2;

		barrier();
	}

	for (; ns < M; ns *= 4)
	{
		for (uint j = lane; j < quarter; j += LOCAL_SIZE)
		{
			vec2 v0 = inA ? fftA[j] : fftB[j];
			vec2 v1 = inA ? fftA[j + quarter] : fftB[j + quarter];
			vec2 v2 = inA ? fftA[j + 2 * quarter] : fftB[j + 2 * quarter];
			vec2 v3 = inA ? fftA[j + 3 * quarter] : fftB[j + 3 * quarter];

			const uint k = j & (ns - 1);

			if (ns > 1)
			{
				const uint step = k * (TABLE_N / (4 * ns));

				v1 = ComplexMul(v1, Twiddle(step));
				v2 = ComplexMul(v2, Twiddle(2 * step));
				v3 = ComplexMul(v3, Twiddle(3 * step));
			}

			const vec2 a0 = v0 + v2;
			const vec2 a1 = v0 - v2;
			const vec2 a2 = v1 + v3;
			const vec2 a3 = vec2(v1.y - v3.y, v3.x - v1.x);	// -i (v1 - v3)

			const uint d = ((j - k) * 4) + k;	// (j / ns) * 4 ns + k

			if (inA)
			{
				fftB[d] = a0 + a2;
				fftB[d + ns] = a1 + a3;
				fftB[d + 2 * ns] = a0 - a2;
				fftB[d + 3 * ns] = a1 - a3;
			}
			else
			{
				fftA[d] = a0 + a2;
				fftA[d + ns] = a1 + a3;
				fftA[d + 2 * ns] = a0 - a2;
				fftA[d + 3 * ns] = a1 - a3;
			}
		}

		inA = !inA;

		barrier();
	}

	if (!inA)
	{
		for (uint n = lane; n < M; n += LOCAL_SIZE)
			fftA[n] = fftB[n];

		barrier();
	}
}
