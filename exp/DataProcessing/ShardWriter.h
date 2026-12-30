#pragma once

#include "TokenShardHeader.h"
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ShardWriter
{
     // Safely narrows uint32_t token IDs into uint16_t inside a caller-owned
     // reusable buffer. Throws std::out_of_range if any ID exceeds UINT16_MAX
     // so tokens are never silently truncated before hashing or writing.
     void packToUint16Into(std::span<const uint32_t> tokenIDs,
                           std::vector<uint16_t>& outPacked);

     // Writes a uint16_t shard payload (requires header.bytesPerToken == 2) atomically.
     // Caller must compute header.payload_SHA256 over the exact uint16_t byte buffer.
     bool createShardFile_16(const std::string& fileName,
         const TokenShardHeader& header, std::span<const uint16_t> tokenIDs);

     // Writes a uint32_t shard payload (requires header.bytesPerToken == 4) atomically.
     // Caller must compute header.payload_SHA256 over the exact uint32_t byte buffer.
     bool createShardFile_32(const std::string& fileName,
         const TokenShardHeader& header, std::span<const uint32_t> tokenIDs);
}