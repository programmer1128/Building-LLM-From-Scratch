#pragma once

#include <string_view>
#include <string>
#include <span>
#include <cstdint>
#include <vector>
#include <filesystem>
#include "TokenShardHeader.h"
#include <optional>

namespace DataSetManifest
{
     bool isSafeRelativeShardPath(std::string_view rawPath);

     bool isValid_SHA_256_Hex(std::string_view hex);

     std::string SHA_256_BytesToHex(std::span<const uint8_t, 32> bytes);


     struct ShardEntry
     {
         //individual shard ID
         uint32_t id;
         //relative path of the shard inside the parent dataset
         std::string path;
         //number of tokens in this shard as per the TokenShardHeader::tokenCount
         uint64_t tokenCount;
         //hashed payload checksum of the shard
         std::string checkSum;  
     };

     struct Manifest
     {
         uint32_t format_version = 1;
         std::string dataset_id;

         // "train", "val", or "test"
         std::string split;      
         
         // 64-char lowercase hex matching BPETokenizer::fingerprint()
         std::string tokenizer_hash;  
         std::string token_dtype;     // "uint32" or "uint16"
         uint64_t total_tokens = 0;   // Exact sum of every entry.tokens
         std::vector<ShardEntry> shards;

         void validate() const;

         void save(const std::filesystem::path& filePath) const;

         static Manifest load(const std::filesystem::path& filePath);

         void verifyShardHeader(uint32_t shardId, const TokenShardHeader& header) const;

         // Permanent JSON key: integer token ID
         std::optional<uint32_t> eos_token_id = std::nullopt; 
     };
}