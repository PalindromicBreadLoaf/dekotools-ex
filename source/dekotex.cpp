#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <getopt.h>
#include <png.h>
#include <algorithm>
#include <vector>

#include "dktex.h"
#include "TexEncoders.h"

namespace
{
	enum class Codec
	{
		R8, Rg8, Rgba8, Rgb565, Rgb5a1, Rgba4,
		Bc1, Bc1a, Bc3, Bc4, Bc5, Bc7, Astc4x4,
	};

	struct Format
	{
		const char* name;
		Codec codec;
		uint32_t dkFormat, dkSrgbFormat; // DkImageFormat values
		uint32_t blockSize, blockBytes;
	};

	const Format formats[] =
	{
		{ "rgba8",   Codec::Rgba8,   28, 47, 1,  4 },
		{ "r8",      Codec::R8,       1,  0, 1,  1 },
		{ "rg8",     Codec::Rg8,     13,  0, 1,  2 },
		{ "rgb565",  Codec::Rgb565,  51,  0, 1,  2 },
		{ "rgb5a1",  Codec::Rgb5a1,  50,  0, 1,  2 },
		{ "rgba4",   Codec::Rgba4,   48,  0, 1,  2 },
		{ "bc1",     Codec::Bc1,     56, 60, 4,  8 },
		{ "bc1a",    Codec::Bc1a,    57, 61, 4,  8 },
		{ "bc3",     Codec::Bc3,     59, 63, 4, 16 },
		{ "bc4",     Codec::Bc4,     64,  0, 4,  8 },
		{ "bc5",     Codec::Bc5,     66,  0, 4, 16 },
		{ "bc7",     Codec::Bc7,     68, 69, 4, 16 },
		{ "astc4x4", Codec::Astc4x4, 84, 98, 4, 16 },
	};

	struct Type
	{
		const char* name;
		uint32_t dkType; // DkImageType
	};

	const Type types[] =
	{
		{ "2d", 2 }, { "3d", 3 }, { "2darray", 5 }, { "cube", 9 }, { "cubearray", 10 },
	};

	struct Image
	{
		uint32_t width, height, depth;
		std::vector<float> texels; // RGBA
		float* at(uint32_t x, uint32_t y, uint32_t z) { return &texels[4*((size_t(z)*height + y)*width + x)]; }
	};

	float srgbToLinear(float x)
	{
		return x <= 0.04045f ? x / 12.92f : powf((x + 0.055f) / 1.055f, 2.4f);
	}

	float linearToSrgb(float x)
	{
		return x <= 0.0031308f ? x * 12.92f : 1.055f * powf(x, 1.0f/2.4f) - 0.055f;
	}

	uint8_t toByte(float x)
	{
		return uint8_t(std::min(1.0f, std::max(0.0f, x)) * 255.0f + 0.5f);
	}

	bool loadPng(const char* path, bool srgb, bool flip, std::vector<float>& out, uint32_t& width, uint32_t& height)
	{
		png_image png = {};
		png.version = PNG_IMAGE_VERSION;
		if (!png_image_begin_read_from_file(&png, path))
		{
			fprintf(stderr, "%s: %s\n", path, png.message);
			return false;
		}

		png.format = PNG_FORMAT_RGBA;
		std::vector<uint8_t> pixels(PNG_IMAGE_SIZE(png));
		if (!png_image_finish_read(&png, nullptr, pixels.data(), flip ? -int(png.width*4) : int(png.width*4), nullptr))
		{
			fprintf(stderr, "%s: %s\n", path, png.message);
			png_image_free(&png);
			return false;
		}

		width = png.width;
		height = png.height;
		for (size_t i = 0; i < pixels.size(); i ++)
		{
			float x = pixels[i] / 255.0f;
			out.push_back(srgb && i%4 != 3 ? srgbToLinear(x) : x);
		}
		return true;
	}

	// Box filters an image down to the next mip level.
	Image downsample(Image& src, bool is3D, bool weightByAlpha)
	{
		Image dst;
		dst.width  = std::max(1U, src.width/2);
		dst.height = std::max(1U, src.height/2);
		dst.depth  = is3D ? std::max(1U, src.depth/2) : src.depth;
		dst.texels.resize(size_t(4)*dst.width*dst.height*dst.depth);

		auto overlap = [](uint32_t i, uint32_t j, uint32_t srcSize, uint32_t dstSize)
		{
			float scale = float(srcSize) / dstSize;
			return std::max(0.0f, std::min(i + 1.0f, (j + 1)*scale) - std::max(float(i), j*scale));
		};

		for (uint32_t z = 0; z < dst.depth; z ++)
			for (uint32_t y = 0; y < dst.height; y ++)
				for (uint32_t x = 0; x < dst.width; x ++)
				{
					float sum[4] = {}, plain[3] = {}, total = 0.0f, colorTotal = 0.0f;
					uint32_t z0 = z, z1 = z + 1;
					if (is3D)
					{
						z0 = uint64_t(z)*src.depth/dst.depth;
						z1 = (uint64_t(z + 1)*src.depth + dst.depth - 1)/dst.depth;
					}

					for (uint32_t k = z0; k < z1; k ++)
						for (uint32_t j = uint64_t(y)*src.height/dst.height; j < (uint64_t(y + 1)*src.height + dst.height - 1)/dst.height; j ++)
							for (uint32_t i = uint64_t(x)*src.width/dst.width; i < (uint64_t(x + 1)*src.width + dst.width - 1)/dst.width; i ++)
							{
								float w = overlap(i, x, src.width, dst.width) * overlap(j, y, src.height, dst.height);
								if (is3D)
									w *= overlap(k, z, src.depth, dst.depth);

								float const* t = src.at(i, j, k);
								float cw = weightByAlpha ? w*t[3] : w;
								for (unsigned c = 0; c < 3; c ++)
								{
									sum[c] += t[c]*cw;
									plain[c] += t[c]*w;
								}
								sum[3] += t[3]*w;
								total += w;
								colorTotal += cw;
							}

					float* out = dst.at(x, y, z);
					for (unsigned c = 0; c < 3; c ++)
						out[c] = colorTotal > 0.0f ? sum[c]/colorTotal : plain[c]/total;
					out[3] = sum[3]/total;
				}

		return dst;
	}

	void encodeLevel(Image& img, Format const& format, bool srgb, bool premultiply, std::vector<uint8_t>& out)
	{
		uint32_t bs = format.blockSize;
		for (uint32_t z = 0; z < img.depth; z ++)
			for (uint32_t by = 0; by < img.height; by += bs)
				for (uint32_t bx = 0; bx < img.width; bx += bs)
				{
					uint8_t texels[64];
					for (uint32_t y = 0; y < bs; y ++)
						for (uint32_t x = 0; x < bs; x ++)
						{
							float const* t = img.at(std::min(bx + x, img.width - 1), std::min(by + y, img.height - 1), z);
							uint8_t* p = &texels[4*(y*bs + x)];
							for (unsigned c = 0; c < 3; c ++)
							{
								float v = premultiply ? t[c]*t[3] : t[c];
								p[c] = toByte(srgb ? linearToSrgb(v) : v);
							}
							p[3] = toByte(t[3]);
						}

					uint8_t block[16];
					auto quantize = [](uint8_t v, unsigned max) { return unsigned(v*max + 127) / 255; };
					uint16_t packed;
					switch (format.codec)
					{
						case Codec::R8:
						case Codec::Rg8:
						case Codec::Rgba8:
							memcpy(block, texels, format.blockBytes);
							break;
						case Codec::Rgb565:
							packed = quantize(texels[0], 31) | (quantize(texels[1], 63) << 5) | (quantize(texels[2], 31) << 11);
							memcpy(block, &packed, 2);
							break;
						case Codec::Rgb5a1:
							packed = quantize(texels[0], 31) | (quantize(texels[1], 31) << 5) | (quantize(texels[2], 31) << 10) | (quantize(texels[3], 1) << 15);
							memcpy(block, &packed, 2);
							break;
						case Codec::Rgba4:
							packed = quantize(texels[0], 15) | (quantize(texels[1], 15) << 4) | (quantize(texels[2], 15) << 8) | (quantize(texels[3], 15) << 12);
							memcpy(block, &packed, 2);
							break;
						case Codec::Bc1:     encodeBc1(texels, block, false); break;
						case Codec::Bc1a:    encodeBc1(texels, block, true); break;
						case Codec::Bc3:     encodeBc3(texels, block); break;
						case Codec::Bc4:     encodeBc4(texels, block); break;
						case Codec::Bc5:     encodeBc5(texels, block); break;
						case Codec::Bc7:     encodeBc7(texels, block); break;
						case Codec::Astc4x4: encodeAstc4x4(texels, block); break;
					}
					out.insert(out.end(), block, block + format.blockBytes);
				}
	}

	int usage(const char* prog)
	{
		fprintf(stderr,
			"Usage: %s [options] -o <output.dktex> <input.png>...\n"
			"Converts images into textures ready to be uploaded with deko3d.\n"
			"Multiple inputs become the layers, cube faces (+X -X +Y -Y +Z -Z), or depth slices.\n"
			"\n"
			"Options:\n"
			"  -o, --output=<file>   Output file\n"
			"  -f, --format=<name>   Texel format (default: rgba8)\n"
			"  -t, --type=<name>     2d, 2darray, cube, cubearray, or 3d (default: 2d or 2darray)\n"
			"  -s, --srgb            Store colors in sRGB format\n"
			"  -l, --linear-input    The colors in the input are already linear\n"
			"  -m, --mipmaps[=<n>]   Generate mipmaps\n"
			"  -p, --premultiply     Premultiply colors by alpha\n"
			"  -y, --flip            Flip the images vertically\n"
			"  -h, --help            Show this message\n"
			"\n"
			"Formats:", prog);
		for (Format const& f : formats)
			fprintf(stderr, " %s", f.name);
		fprintf(stderr, "\n");
		return EXIT_FAILURE;
	}
}

int main(int argc, char* argv[])
{
	const char* output = nullptr;
	Format const* format = &formats[0];
	Type const* type = nullptr;
	bool srgb = false, linearInput = false, premultiply = false, flip = false;
	uint32_t maxLevels = 1;

	static const struct option longOptions[] =
	{
		{ "output",       required_argument, nullptr, 'o' },
		{ "format",       required_argument, nullptr, 'f' },
		{ "type",         required_argument, nullptr, 't' },
		{ "srgb",         no_argument,       nullptr, 's' },
		{ "linear-input", no_argument,       nullptr, 'l' },
		{ "mipmaps",      optional_argument, nullptr, 'm' },
		{ "premultiply",  no_argument,       nullptr, 'p' },
		{ "flip",         no_argument,       nullptr, 'y' },
		{ "help",         no_argument,       nullptr, 'h' },
		{ nullptr, 0, nullptr, 0 },
	};

	int opt;
	while ((opt = getopt_long(argc, argv, "o:f:t:slm::pyh", longOptions, nullptr)) != -1)
	{
		switch (opt)
		{
			case 'o': output = optarg; break;
			case 'f':
				format = nullptr;
				for (Format const& f : formats)
					if (!strcmp(f.name, optarg))
						format = &f;
				if (!format)
				{
					fprintf(stderr, "unknown format: %s\n", optarg);
					return usage(argv[0]);
				}
				break;
			case 't':
				for (Type const& t : types)
					if (!strcmp(t.name, optarg))
						type = &t;
				if (!type)
				{
					fprintf(stderr, "unknown image type: %s\n", optarg);
					return usage(argv[0]);
				}
				break;
			case 's': srgb = true; break;
			case 'l': linearInput = true; break;
			case 'm':
				maxLevels = optarg ? strtoul(optarg, nullptr, 10) : DKTEX_MAX_LEVELS;
				if (!maxLevels || maxLevels > DKTEX_MAX_LEVELS)
				{
					fprintf(stderr, "the number of mip levels must be between 1 and %d\n", DKTEX_MAX_LEVELS);
					return EXIT_FAILURE;
				}
				break;
			case 'p': premultiply = true; break;
			case 'y': flip = true; break;
			default: return usage(argv[0]);
		}
	}

	uint32_t numInputs = argc - optind;
	if (!output || !numInputs)
		return usage(argv[0]);

	if (srgb && !format->dkSrgbFormat)
	{
		fprintf(stderr, "format %s has no sRGB variant\n", format->name);
		return EXIT_FAILURE;
	}

	if (!type)
		type = numInputs > 1 ? &types[2] : &types[0];

	bool is3D = type->dkType == 3;
	if ((type->dkType == 2 && numInputs != 1) ||
		(type->dkType == 9 && numInputs != 6) ||
		(type->dkType == 10 && numInputs % 6))
	{
		fprintf(stderr, "wrong number of input images for type %s\n", type->name);
		return EXIT_FAILURE;
	}

	bool decodeSrgb = srgb && !linearInput;

	Image image = {};
	image.depth = numInputs;
	for (uint32_t i = 0; i < numInputs; i ++)
	{
		uint32_t width, height;
		if (!loadPng(argv[optind+i], decodeSrgb, flip, image.texels, width, height))
			return EXIT_FAILURE;
		if (i && (width != image.width || height != image.height))
		{
			fprintf(stderr, "%s: all images need to have the same size\n", argv[optind+i]);
			return EXIT_FAILURE;
		}
		image.width = width;
		image.height = height;
	}

	if ((type->dkType == 9 || type->dkType == 10) && image.width != image.height)
	{
		fprintf(stderr, "cube faces need to be square\n");
		return EXIT_FAILURE;
	}

	uint32_t largest = std::max(std::max(image.width, image.height), is3D ? image.depth : 1U);
	uint32_t numLevels = 1;
	while (numLevels < maxLevels && (largest >> numLevels))
		numLevels ++;

	DktexHeader header = {};
	header.magic     = DKTEX_MAGIC;
	header.version   = DKTEX_VERSION;
	header.type      = type->dkType;
	header.format    = srgb ? format->dkSrgbFormat : format->dkFormat;
	header.width     = image.width;
	header.height    = image.height;
	header.depth     = image.depth;
	header.mipLevels = numLevels;

	std::vector<uint8_t> data(DKTEX_ALIGNMENT);
	static_assert(sizeof(DktexHeader) <= DKTEX_ALIGNMENT, "header too large");
	for (uint32_t level = 0; level < numLevels; level ++)
	{
		if (level)
			image = downsample(image, is3D, !premultiply);

		data.resize((data.size() + DKTEX_ALIGNMENT - 1) & ~size_t(DKTEX_ALIGNMENT - 1));
		header.levels[level].offset = data.size();
		encodeLevel(image, *format, srgb, premultiply, data);
		header.levels[level].size = data.size() - header.levels[level].offset;
	}
	memcpy(data.data(), &header, sizeof(header));

	FILE* f = fopen(output, "wb");
	if (!f)
	{
		perror(output);
		return EXIT_FAILURE;
	}
	bool ok = fwrite(data.data(), 1, data.size(), f) == data.size();
	ok = !fclose(f) && ok;
	if (!ok)
	{
		fprintf(stderr, "%s: write failed\n", output);
		remove(output);
		return EXIT_FAILURE;
	}

	return EXIT_SUCCESS;
}
