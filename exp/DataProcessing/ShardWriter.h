#pragma once

#include <string>
#include <span>
#include "TokenShardHeader.h"
#include <cstdint>

namespace ShardWriter
{
     //this file takes the span of token ids from the token id vector via the dataset
     //pre-processor loop and then opens a file and writes the token ids to them and
     //closes it
     
     bool createShardFile(const std::string& fileName, 
         const TokenShardHeader& header, const std::span<const uint32_t> tokenIDs);
}