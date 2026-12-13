#pragma once
#include <stdint.h>

// Layout of .dktex files produced by dekotex.

#define DKTEX_MAGIC      0x58544b44 // "DKTX"
#define DKTEX_VERSION    1
#define DKTEX_MAX_LEVELS 16
#define DKTEX_ALIGNMENT  0x100      // alignment of every level within the file

typedef struct DktexLevel
{
	uint32_t offset;
	uint32_t size;
} DktexLevel;

typedef struct DktexHeader
{
	uint32_t magic;
	uint32_t version;
	uint32_t type;      // DkImageType
	uint32_t format;    // DkImageFormat
	uint32_t width;
	uint32_t height;
	uint32_t depth;     // number of layers or 3D depth
	uint32_t mipLevels;
	DktexLevel levels[DKTEX_MAX_LEVELS];
} DktexHeader;
