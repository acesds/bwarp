/*
 * fileio.h - File read and write helpers for the CLI.
 *
 * Part of bwarp, a GPU-based BWT file compressor.
 * Copyright (c) 2026 Alex Schumacher
 * Licensed under the MIT License; see the LICENSE file for details.
 * https://opensource.org/licenses/MIT
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// Reads a whole file into out, with padding zero bytes at the end.
bool readWholeFile(const char* path, std::vector<uint8_t>& out, size_t padding = 0);

// Writes a new file, or with append, appends to an existing one.
bool writeWholeFile(const char* path, const void* data, size_t size, bool append = false);

// Same as writeWholeFile(), but on Windows past the file cache if size >= 32 MiB and data is aligned to 4 KiB.
bool writeFileDirect(const char* path, const void* data, size_t size, bool append = false);

bool readFileInto(const char* path, void* buffer, size_t size, uint64_t offset = 0);

// Reads a BWT file, divsufsort's format: n and the primary index as int32, then the n bytes.
bool readBwtFile(const char* path, std::vector<uint8_t>& out, int32_t& primary);

bool writeBwtFile(const char* path, const uint8_t* bwt, int32_t n, int32_t primary);
