#pragma once
#include <stdint.h>

// Each encoder turns a 4x4 block of RGBA8 texels (row major) into one compressed block

void encodeBc1(const uint8_t texels[64], uint8_t out[8], bool punchThrough);
void encodeBc3(const uint8_t texels[64], uint8_t out[16]);
void encodeBc4(const uint8_t texels[64], uint8_t out[8]);
void encodeBc5(const uint8_t texels[64], uint8_t out[16]);
void encodeBc7(const uint8_t texels[64], uint8_t out[16]);
void encodeAstc4x4(const uint8_t texels[64], uint8_t out[16]);
