#include "TexEncoders.h"
#include <math.h>
#include <string.h>
#include <algorithm>

namespace
{
	struct Color
	{
		float v[4];
	};

	// Fits a pair of endpoints to a set of texels.
	template <typename Quantize>
	float fitLine(Color const* texels, unsigned numTexels, unsigned numChannels,
		float const* weights, unsigned numWeights, Quantize quantize,
		Color& outLo, Color& outHi, uint8_t* outIndices)
	{
		Color mean = {};
		for (unsigned i = 0; i < numTexels; i ++)
			for (unsigned c = 0; c < numChannels; c ++)
				mean.v[c] += texels[i].v[c] / numTexels;

		// Find the principal axis of the texels by power iteration on their covariance matrix
		float cov[4][4] = {};
		for (unsigned i = 0; i < numTexels; i ++)
			for (unsigned a = 0; a < numChannels; a ++)
				for (unsigned b = 0; b < numChannels; b ++)
					cov[a][b] += (texels[i].v[a] - mean.v[a]) * (texels[i].v[b] - mean.v[b]);

		unsigned widest = 0;
		for (unsigned c = 1; c < numChannels; c ++)
			if (cov[c][c] > cov[widest][widest])
				widest = c;

		float axis[4] = {};
		for (unsigned c = 0; c < numChannels; c ++)
			axis[c] = cov[widest][c];

		for (unsigned iter = 0; iter < 8; iter ++)
		{
			float next[4] = {}, len = 0.0f;
			for (unsigned a = 0; a < numChannels; a ++)
			{
				for (unsigned b = 0; b < numChannels; b ++)
					next[a] += cov[a][b] * axis[b];
				len = std::max(len, fabsf(next[a]));
			}
			if (len < 1e-6f)
				break;
			for (unsigned a = 0; a < numChannels; a ++)
				axis[a] = next[a] / len;
		}

		float axisLen = 0.0f;
		for (unsigned c = 0; c < numChannels; c ++)
			axisLen += axis[c]*axis[c];

		float tmin = 0.0f, tmax = 0.0f;
		if (axisLen > 1e-6f)
		{
			for (unsigned i = 0; i < numTexels; i ++)
			{
				float t = 0.0f;
				for (unsigned c = 0; c < numChannels; c ++)
					t += (texels[i].v[c] - mean.v[c]) * axis[c];
				t /= axisLen;
				tmin = std::min(tmin, t);
				tmax = std::max(tmax, t);
			}
		}

		Color lo = {}, hi = {};
		for (unsigned c = 0; c < numChannels; c ++)
		{
			lo.v[c] = mean.v[c] + axis[c]*tmin;
			hi.v[c] = mean.v[c] + axis[c]*tmax;
		}

		float bestError = INFINITY;
		for (unsigned iter = 0; iter < 4; iter ++)
		{
			Color qlo = quantize(lo), qhi = quantize(hi);

			uint8_t indices[16];
			float error = 0.0f;
			for (unsigned i = 0; i < numTexels; i ++)
			{
				float best = INFINITY;
				for (unsigned j = 0; j < numWeights; j ++)
				{
					float e = 0.0f;
					for (unsigned c = 0; c < numChannels; c ++)
					{
						float d = qlo.v[c] + (qhi.v[c] - qlo.v[c])*weights[j] - texels[i].v[c];
						e += d*d;
					}
					if (e < best)
					{
						best = e;
						indices[i] = j;
					}
				}
				error += best;
			}

			if (error < bestError)
			{
				bestError = error;
				outLo = qlo;
				outHi = qhi;
				memcpy(outIndices, indices, numTexels);
			}

			float aa = 0.0f, ab = 0.0f, bb = 0.0f;
			Color ax = {}, bx = {};
			for (unsigned i = 0; i < numTexels; i ++)
			{
				float b = weights[indices[i]], a = 1.0f - b;
				aa += a*a;
				ab += a*b;
				bb += b*b;
				for (unsigned c = 0; c < numChannels; c ++)
				{
					ax.v[c] += a*texels[i].v[c];
					bx.v[c] += b*texels[i].v[c];
				}
			}

			float det = aa*bb - ab*ab;
			if (fabsf(det) < 1e-6f)
				break;

			for (unsigned c = 0; c < numChannels; c ++)
			{
				lo.v[c] = std::min(255.0f, std::max(0.0f, (ax.v[c]*bb - bx.v[c]*ab) / det));
				hi.v[c] = std::min(255.0f, std::max(0.0f, (bx.v[c]*aa - ax.v[c]*ab) / det));
			}
		}

		return bestError;
	}

	void loadColors(const uint8_t texels[64], Color out[16])
	{
		for (unsigned i = 0; i < 16; i ++)
			for (unsigned c = 0; c < 4; c ++)
				out[i].v[c] = texels[i*4+c];
	}

	unsigned quantizeBits(float x, unsigned bits)
	{
		unsigned max = (1U << bits) - 1;
		return std::min(max, unsigned(std::max(0.0f, x * max / 255.0f + 0.5f)));
	}

	uint16_t pack565(Color const& c)
	{
		return (quantizeBits(c.v[0], 5) << 11) | (quantizeBits(c.v[1], 6) << 5) | quantizeBits(c.v[2], 5);
	}

	Color round565(Color const& c)
	{
		unsigned r = quantizeBits(c.v[0], 5), g = quantizeBits(c.v[1], 6), b = quantizeBits(c.v[2], 5);
		return {{ float((r << 3) | (r >> 2)), float((g << 2) | (g >> 4)), float((b << 3) | (b >> 2)), 255.0f }};
	}

	// Color part of BC1/BC2/BC3 blocks
	void encodeColorBlock(const uint8_t texels[64], uint8_t out[8], bool punchThrough)
	{
		Color colors[16], opaque[16];
		loadColors(texels, colors);

		unsigned numOpaque = 0;
		for (unsigned i = 0; i < 16; i ++)
			if (!punchThrough || texels[i*4+3] >= 128)
				opaque[numOpaque++] = colors[i];

		bool transparent = numOpaque < 16;
		static const float fourColor[]  = { 0.0f, 1.0f, 1.0f/3.0f, 2.0f/3.0f };
		static const float threeColor[] = { 0.0f, 1.0f, 0.5f };

		Color lo = {}, hi = {};
		uint8_t indices[16] = {};
		if (numOpaque)
			fitLine(opaque, numOpaque, 3, transparent ? threeColor : fourColor, transparent ? 3 : 4,
				round565, lo, hi, indices);

		uint16_t c0 = pack565(lo), c1 = pack565(hi);

		// The order of the endpoints selects between the four and three color modes
		bool swap = transparent ? c0 > c1 : c0 < c1;
		if (swap)
			std::swap(c0, c1);

		uint32_t bits = 0;
		for (unsigned i = 0, j = 0; i < 16; i ++)
		{
			unsigned index = 3;
			if (!punchThrough || texels[i*4+3] >= 128)
			{
				index = indices[j++];
				if (swap && (!transparent || index < 2))
					index ^= 1;
				if (c0 == c1 && !transparent)
					index = 0;
			}
			bits |= index << (2*i);
		}

		memcpy(out+0, &c0, 2);
		memcpy(out+2, &c1, 2);
		memcpy(out+4, &bits, 4);
	}

	// Single channel block
	void encodeChannelBlock(const uint8_t texels[64], unsigned channel, uint8_t out[8])
	{
		Color values[16] = {};
		for (unsigned i = 0; i < 16; i ++)
			values[i].v[0] = texels[i*4+channel];

		static const float weights[] = { 0.0f, 1.0f, 1.0f/7, 2.0f/7, 3.0f/7, 4.0f/7, 5.0f/7, 6.0f/7 };
		Color lo = {}, hi = {};
		uint8_t indices[16] = {};
		fitLine(values, 16, 1, weights, 8, [](Color c) { c.v[0] = floorf(c.v[0] + 0.5f); return c; }, lo, hi, indices);

		uint8_t a0 = lo.v[0], a1 = hi.v[0];
		bool swap = a0 < a1;
		if (swap)
			std::swap(a0, a1);

		uint64_t bits = 0;
		for (unsigned i = 0; i < 16; i ++)
		{
			unsigned index = indices[i];
			if (swap)
				index = index < 2 ? index ^ 1 : 9 - index;
			if (a0 == a1)
				index = 0;
			bits |= uint64_t(index) << (3*i);
		}

		out[0] = a0;
		out[1] = a1;
		for (unsigned i = 0; i < 6; i ++)
			out[2+i] = bits >> (8*i);
	}

	struct BitWriter
	{
		uint8_t* out;
		unsigned pos;

		void put(uint32_t value, unsigned count)
		{
			for (unsigned i = 0; i < count; i ++, pos ++)
				out[pos/8] |= ((value >> i) & 1) << (pos%8);
		}
	};

	// BC7 mode 6 endpoints have seven bits per channel plus a least significant bit
	Color roundBc7Endpoint(Color const& c)
	{
		Color best = {};
		float bestError = INFINITY;
		for (unsigned p = 0; p < 2; p ++)
		{
			Color q;
			float error = 0.0f;
			for (unsigned i = 0; i < 4; i ++)
			{
				int v = std::min(127, std::max(0, int(floorf((c.v[i] - p) / 2.0f + 0.5f))));
				q.v[i] = float(v*2 + p);
				error += (q.v[i] - c.v[i]) * (q.v[i] - c.v[i]);
			}
			if (error < bestError)
			{
				bestError = error;
				best = q;
			}
		}
		return best;
	}
}

void encodeBc1(const uint8_t texels[64], uint8_t out[8], bool punchThrough)
{
	encodeColorBlock(texels, out, punchThrough);
}

void encodeBc3(const uint8_t texels[64], uint8_t out[16])
{
	encodeChannelBlock(texels, 3, out);
	encodeColorBlock(texels, out+8, false);
}

void encodeBc4(const uint8_t texels[64], uint8_t out[8])
{
	encodeChannelBlock(texels, 0, out);
}

void encodeBc5(const uint8_t texels[64], uint8_t out[16])
{
	encodeChannelBlock(texels, 0, out);
	encodeChannelBlock(texels, 1, out+8);
}

void encodeBc7(const uint8_t texels[64], uint8_t out[16])
{
	Color colors[16];
	loadColors(texels, colors);

	static const uint8_t interpolation[16] = { 0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64 };
	float weights[16];
	for (unsigned i = 0; i < 16; i ++)
		weights[i] = interpolation[i] / 64.0f;

	Color lo, hi;
	uint8_t indices[16];
	fitLine(colors, 16, 4, weights, 16, roundBc7Endpoint, lo, hi, indices);

	if (indices[0] >= 8)
	{
		std::swap(lo, hi);
		for (unsigned i = 0; i < 16; i ++)
			indices[i] = 15 - indices[i];
	}

	memset(out, 0, 16);
	BitWriter bits = { out, 0 };
	bits.put(1 << 6, 7); // mode 6
	for (unsigned c = 0; c < 4; c ++)
	{
		bits.put(unsigned(lo.v[c]) >> 1, 7);
		bits.put(unsigned(hi.v[c]) >> 1, 7);
	}
	bits.put(unsigned(lo.v[0]) & 1, 1);
	bits.put(unsigned(hi.v[0]) & 1, 1);
	for (unsigned i = 0; i < 16; i ++)
		bits.put(indices[i], i ? 4 : 3);
}

void encodeAstc4x4(const uint8_t texels[64], uint8_t out[16])
{
	Color colors[16];
	loadColors(texels, colors);

	bool opaque = true;
	for (unsigned i = 0; i < 16; i ++)
		opaque = opaque && texels[i*4+3] == 255;

	// A single partition with a 4x4 weight grid and 8-bit endpoints
	static const float weights3[] = { 0/64.0f, 9/64.0f, 18/64.0f, 27/64.0f, 37/64.0f, 46/64.0f, 55/64.0f, 64/64.0f };
	static const float weights2[] = { 0/64.0f, 21/64.0f, 43/64.0f, 64/64.0f };
	unsigned numChannels = opaque ? 3 : 4;
	unsigned weightBits = opaque ? 3 : 2;

	Color lo, hi;
	uint8_t indices[16];
	fitLine(colors, 16, numChannels, opaque ? weights3 : weights2, 1U << weightBits,
		[](Color c) { for (float& v : c.v) v = floorf(v + 0.5f); return c; }, lo, hi, indices);

	if (hi.v[0] + hi.v[1] + hi.v[2] < lo.v[0] + lo.v[1] + lo.v[2])
	{
		std::swap(lo, hi);
		for (unsigned i = 0; i < 16; i ++)
			indices[i] = (1U << weightBits) - 1 - indices[i];
	}

	memset(out, 0, 16);
	BitWriter bits = { out, 0 };
	bits.put(opaque ? 0x053 : 0x042, 11); // block mode
	bits.put(0, 2);                       // one partition
	bits.put(opaque ? 8 : 12, 4);         // direct RGB or RGBA endpoints
	for (unsigned c = 0; c < numChannels; c ++)
	{
		bits.put(unsigned(lo.v[c]), 8);
		bits.put(unsigned(hi.v[c]), 8);
	}

	// Weights are stored bit reversed
	unsigned pos = 127;
	for (unsigned i = 0; i < 16; i ++)
		for (unsigned b = 0; b < weightBits; b ++, pos --)
			out[pos/8] |= ((indices[i] >> b) & 1) << (pos%8);
}
