/*
 * crc32c.h - CRC-32C checksum (Castagnoli) helper functions.
 *
 * Part of bwarp, a GPU-based BWT file compressor.
 * Copyright (c) 2026 Alex Schumacher
 * Licensed under the MIT License; see the LICENSE file for details.
 * https://opensource.org/licenses/MIT
 */

#pragma once

#include <cstddef>
#include <cstdint>

// Returns the CRC-32C of size bytes, continuing from crc, that of the bytes before (0 for none).
uint32_t crc32c(const void* data, size_t size, uint32_t crc = 0);

// Returns the CRC-32C of A followed by B, given both checksums and the size of B.
uint32_t crc32cCombine(uint32_t crcA, uint32_t crcB, uint64_t sizeB);
