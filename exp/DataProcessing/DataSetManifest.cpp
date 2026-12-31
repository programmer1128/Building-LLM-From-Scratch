#include "DataSetManifest.h"

#include <unordered_set>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <system_error>
#include <algorithm>
#include <array>
#include <limits>



bool DataSetManifest::isSafeRelativeShardPath(std::string_view rawPath)
{
     if(rawPath.empty())
     {
         return false; 
     }
     // reject embedded null bytes before handing the string to OS path APIs,
     // and reject backslashes so paths stay portable across Linux and Windows.

     if (rawPath.find('\0') != std::string_view::npos || 
             rawPath.find('\\') != std::string_view::npos)
     {
         return false;
     }

     const std::filesystem::path p(rawPath);

     if (p.is_absolute() || p.has_root_name() || p.has_root_directory())
     {
         return false;
     }

     // Reject directory-only paths like "shards/"
     if (!p.has_filename())
     {
         return false;
     }

     // Inspect path components instead of raw find("..") so filenames like
     // "shard..v2.bin" stay allowed while "." / ".." traversal is blocked.
     for (const auto& component : p)
     {
         if (component == "." || component == "..")
         {
             return false;
         }
     }
     return true;
}

//this function validates the SHA256 Hash
bool DataSetManifest::isValid_SHA_256_Hex(std::string_view hex)
{
     if (hex.size() != 64)
     {
         return false;
     }

     for (const char c : hex)
     {
         const bool isDigit = (c >= '0' && c <= '9');
         const bool isLowerHex = (c >= 'a' && c <= 'f');
         if (!isDigit && !isLowerHex)
         {
             return false;
         }
     }
     return true;
}

std::string DataSetManifest::SHA_256_BytesToHex(std::span<const uint8_t, 32> bytes)
{
     static constexpr char kHexDigits[] = "0123456789abcdef";

     std::string hex(bytes.size() * 2, '\0');

     for (std::size_t i = 0; i < bytes.size(); ++i)
     {
         const uint8_t b = bytes[i];
         hex[2 * i]     = kHexDigits[(b >> 4) & 0x0Fu]; // high nibble
         hex[2 * i + 1] = kHexDigits[b & 0x0Fu];        // low nibble
     }

     return hex;
}

void DataSetManifest::Manifest::validate() const
{
     if (format_version != 1)
     {
         throw std::invalid_argument(
             "Unsupported manifest format_version: " + std::to_string(format_version));
     }

     if (dataset_id.empty() ||
         dataset_id.find_first_not_of(" \t\r\n") == std::string::npos)
     {
         throw std::invalid_argument("Manifest dataset_id cannot be empty or whitespace");
     }

     if (split != "train" && split != "val" && split != "test")
     {
         throw std::invalid_argument("Invalid manifest split: " + split);
     }

     if (!isValid_SHA_256_Hex(tokenizer_hash))
     {
         throw std::invalid_argument(
             "Manifest tokenizer_hash must be 64 lowercase hex characters");
     }

     if (token_dtype != "uint32" && token_dtype != "uint16")
     {
         throw std::invalid_argument("Invalid manifest token_dtype: " + token_dtype);
     }


     if (!eos_token_id.has_value())
     {
         throw std::invalid_argument("Manifest eos_token_id must be set");
     }

     if (token_dtype == "uint16" &&
         *eos_token_id > static_cast<uint32_t>(std::numeric_limits<uint16_t>::max()))
     {
         throw std::invalid_argument(
             "Manifest eos_token_id " + std::to_string(*eos_token_id) +
             " exceeds uint16 range for token_dtype 'uint16'");
     }

     if (shards.empty())
     {
         throw std::invalid_argument("Manifest shards list cannot be empty");
     }

     std::unordered_set<std::string_view> seenPaths;
     seenPaths.reserve(shards.size());

     uint64_t computedTotal = 0; 

     for (std::size_t i = 0; i < shards.size(); ++i)
     {
         const ShardEntry& entry = shards[i];

         // 0..N-1 ordering also prevents duplicate IDs without a second set
         if (static_cast<std::size_t>(entry.id) != i)
         {
             throw std::invalid_argument(
                 "Shard id mismatch at index " + std::to_string(i) +
                 ": got " + std::to_string(entry.id));
         }

         if (!isSafeRelativeShardPath(entry.path))
         {
             throw std::invalid_argument("Unsafe shard path: " + entry.path);
         }

         if (!seenPaths.insert(entry.path).second)
         {
             throw std::invalid_argument("Duplicate shard path: " + entry.path);
         }

         if (entry.tokenCount == 0)
         {
             throw std::invalid_argument(
                 "Shard " + std::to_string(entry.id) + " has 0 tokens");
         }

         if (!isValid_SHA_256_Hex(entry.checkSum))
         {
             throw std::invalid_argument(
                 "Shard " + std::to_string(entry.id) +
                 " checksum must be 64 lowercase hex characters");
         }

         if (entry.tokenCount > std::numeric_limits<uint64_t>::max() - computedTotal)
         {
             throw std::invalid_argument(
                 "Manifest total_tokens overflows uint64_t at shard " +
                 std::to_string(entry.id));
         }
         computedTotal += entry.tokenCount;
     }

     if (computedTotal != total_tokens)
     {
         throw std::invalid_argument(
            "Manifest total_tokens mismatch: expected " + std::to_string(computedTotal) +
            ", got " + std::to_string(total_tokens));
     }
}

void DataSetManifest::Manifest::save(const std::filesystem::path &filePath) const
{
     // Refuse to persist an invalid or inconsistent manifest
     validate();

     if (filePath.empty() || !filePath.has_filename() ||
         filePath.filename() == "." || filePath.filename() == "..")
     {
         throw std::invalid_argument(
            "Manifest output path must point to a file: " + filePath.string());
     }

     nlohmann::json shardsJson = nlohmann::json::array();
     for (const ShardEntry& entry : shards)
     {
         shardsJson.push_back(
    {
             {"id", entry.id},
             {"path", entry.path},
             {"tokenCount", entry.tokenCount},
             {"checkSum", entry.checkSum}
         } );
     }

     const nlohmann::json root = 
     {
        {"format_version", format_version},
        {"dataset_id", dataset_id},
        {"split", split},
        {"tokenizer_hash", tokenizer_hash},
        {"token_dtype", token_dtype},
        {"eos_token_id", *eos_token_id},
        {"total_tokens", total_tokens},
        {"shards", std::move(shardsJson)}
     };

     const std::string serialized = root.dump(2) + '\n';

     std::error_code ec;
     if (filePath.has_parent_path())
     {
         std::filesystem::create_directories(filePath.parent_path(), ec);
         if (ec)
         {
             throw std::runtime_error(
                 "Failed to create manifest directory '" +
                 filePath.parent_path().string() + "': " + ec.message());
         }
     }

     std::filesystem::path tempPath = filePath;
     tempPath += ".tmp";

     std::ofstream out(tempPath, std::ios::binary | std::ios::trunc);
     if (!out)
     {
         throw std::runtime_error(
             "Failed to open temp manifest file: " + tempPath.string());
     }

     out.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
     out.flush();
     out.close();

     if (!out)
     {
         std::error_code removeEc;
         std::filesystem::remove(tempPath, removeEc);
         throw std::runtime_error(
             "Failed to write temp manifest file: " + tempPath.string());
     }

     // Same directory keeps rename on one filesystem (typically atomic on POSIX)
     std::filesystem::rename(tempPath, filePath, ec);
     if (ec)
     {
         const std::string renameError = ec.message();
         std::error_code removeEc;
         std::filesystem::remove(tempPath, removeEc);
         throw std::runtime_error(
             "Failed to rename temp manifest '" + tempPath.string() +
             "' to '" + filePath.string() + "': " + renameError);
     }
}

DataSetManifest::Manifest DataSetManifest::Manifest::load(const std::filesystem::path &filePath)
{
     if (filePath.empty() || !filePath.has_filename() ||
         filePath.filename() == "." || filePath.filename() == "..")
     {
         throw std::invalid_argument(
             "Manifest input path must point to a file: " + filePath.string());
     }

     // reject missing paths and directories up front (on Linux, ifstream can
     // otherwise open a directory and only fail later during reading).
     std::error_code ec;
     if (!std::filesystem::is_regular_file(filePath, ec))
     {
         const std::string reason =
             ec ? ec.message() : "path does not exist or is not a regular file";
         throw std::runtime_error(
             "Cannot load manifest '" + filePath.string() + "': " + reason);
     }

     std::ifstream in(filePath, std::ios::binary);
     if (!in)
     {
         throw std::runtime_error(
             "Failed to open manifest file: " + filePath.string());
     }

     // Third arg (false) disables parse exceptions so we can separate I/O
     // errors from malformed JSON cleanly.
     const nlohmann::json root = nlohmann::json::parse(in, nullptr, false);
     if (in.bad())
     {
         throw std::runtime_error(
            "I/O error while reading manifest file: " + filePath.string());
     }
     if (root.is_discarded())
     {
         throw std::invalid_argument(
             "Manifest file contains invalid JSON: " + filePath.string());
     }
     if (!root.is_object())
     {
         throw std::invalid_argument("Manifest JSON root must be an object");
     }

     auto rejectUnknownKeys = [](const nlohmann::json& obj,
                                 const auto& allowedKeys,
                                 std::string_view context)
     {
         for (const auto& [key, val] : obj.items())
         {
             (void)val;
             if (std::find(allowedKeys.begin(), allowedKeys.end(),
                             std::string_view(key)) == allowedKeys.end())
             {
                 throw std::invalid_argument(
                     "Unknown key '" + key + "' in " + std::string(context));
             }
         }
     };

     auto requireField = [](const nlohmann::json& obj,
                             const char* key,
                             std::string_view context) -> const nlohmann::json&
     {
         const auto it = obj.find(key);
         if (it == obj.end())
         {
             throw std::invalid_argument(
                 "Missing required key '" + std::string(key) +
                 "' in " + std::string(context));
         }
         return *it;
     };

     auto readUInt64 = [&requireField](const nlohmann::json& obj,
                                         const char* key,
                                         std::string_view context) -> uint64_t
     {
         const nlohmann::json& val = requireField(obj, key, context);
         if (!val.is_number_unsigned())
         {
             throw std::invalid_argument(
                 "Key '" + std::string(key) + "' in " + std::string(context) +
                 " must be an unsigned integer");
         }
         return val.get<uint64_t>();
     };

     auto readUInt32 = [&readUInt64](const nlohmann::json& obj,
                                     const char* key,
                                     std::string_view context) -> uint32_t
     {
         const uint64_t raw = readUInt64(obj, key, context);
         if (raw > std::numeric_limits<uint32_t>::max())
         {
             throw std::invalid_argument(
                 "Key '" + std::string(key) + "' in " + std::string(context) +
                 " exceeds uint32_t range");
         }
         return static_cast<uint32_t>(raw);
     };

     auto readString = [&requireField](const nlohmann::json& obj,
                                         const char* key,
                                         std::string_view context) -> std::string
     {
         const nlohmann::json& val = requireField(obj, key, context);
         if (!val.is_string())
         {
             throw std::invalid_argument(
                 "Key '" + std::string(key) + "' in " + std::string(context) +
                 " must be a string");
         }
         return val.get<std::string>();
     };

     static constexpr std::array<std::string_view, 8> kRootKeys = 
     {
         "format_version",
         "dataset_id",
         "split",
         "tokenizer_hash",
         "token_dtype",
         "eos_token_id",
         "total_tokens",
         "shards"
     };
     rejectUnknownKeys(root, kRootKeys, "manifest root");

     Manifest manifest;
     manifest.format_version = readUInt32(root, "format_version", "manifest root");
     manifest.dataset_id     = readString(root, "dataset_id", "manifest root");
     manifest.split          = readString(root, "split", "manifest root");
     manifest.tokenizer_hash = readString(root, "tokenizer_hash", "manifest root");
     manifest.token_dtype    = readString(root, "token_dtype", "manifest root");
     manifest.eos_token_id   = readUInt32(root, "eos_token_id", "manifest root");
     manifest.total_tokens   = readUInt64(root, "total_tokens", "manifest root");

     const nlohmann::json& shardsJson = requireField(root, "shards", "manifest root");
     if (!shardsJson.is_array())
     {
         throw std::invalid_argument(
             "Key 'shards' in manifest root must be an array");
     }

     static constexpr std::array<std::string_view, 4> kShardKeys = 
     {
         "id",
         "path",
         "tokenCount",
         "checkSum"
     };

     manifest.shards.reserve(shardsJson.size());
     for (std::size_t i = 0; i < shardsJson.size(); ++i)
     {
         const std::string context = "shards[" + std::to_string(i) + "]";
         const nlohmann::json& item = shardsJson[i];
         if (!item.is_object())
         {
             throw std::invalid_argument("Entry " + context + " must be an object");
         }

         rejectUnknownKeys(item, kShardKeys, context);

         ShardEntry entry;
         entry.id         = readUInt32(item, "id", context);
         entry.path       = readString(item, "path", context);
         entry.tokenCount = readUInt64(item, "tokenCount", context);
         entry.checkSum   = readString(item, "checkSum", context);

         manifest.shards.push_back(std::move(entry));
     }

     // Reuse every semantic invariant (version, hashes, safe unique paths,
     // contiguous 0..N-1 IDs, non-zero counts, overflow-safe sum).
     manifest.validate();

     return manifest;
}

void DataSetManifest::Manifest::verifyShardHeader(uint32_t shardId, 
         const TokenShardHeader &header) const
{
     // Re-check magic, version, bytesPerToken (2 or 4), endianFlag, and non-zero tokenCount
     validateTokenShardHeader(header);

     const std::size_t idx = static_cast<std::size_t>(shardId);
     if (idx >= shards.size())
     {
         throw std::invalid_argument(
             "Shard id " + std::to_string(shardId) +
             " is out of range for manifest with " +
             std::to_string(shards.size()) + " shards");
     }

     const ShardEntry& entry = shards[idx];
     if (entry.id != shardId)
     {
         throw std::invalid_argument(
             "Manifest is not indexed contiguously at shard id " +
             std::to_string(shardId) + " (found id " +
             std::to_string(entry.id) + ")");
     }

     uint32_t expectedBytesPerToken = 0;
     if (token_dtype == "uint32")
     {
         expectedBytesPerToken = 4;
     }
     else if (token_dtype == "uint16")
     {
         expectedBytesPerToken = 2;
     }
     else
     {
         throw std::invalid_argument("Invalid manifest token_dtype: " + token_dtype);
     }

     if (header.bytesPerToken != expectedBytesPerToken)
     {
         throw std::invalid_argument(
             "Shard " + std::to_string(shardId) + " bytesPerToken mismatch: expected " +
             std::to_string(expectedBytesPerToken) + ", got " +
             std::to_string(header.bytesPerToken));
     }

     if (header.shardIndex != entry.id)
     {
         throw std::invalid_argument(
             "Shard index mismatch: manifest expects " + std::to_string(entry.id) +
             ", header has " + std::to_string(header.shardIndex));
     }

     if (header.tokenCount != entry.tokenCount)
     {
         throw std::invalid_argument(
             "Shard " + std::to_string(shardId) + " tokenCount mismatch: manifest expects " +
             std::to_string(entry.tokenCount) + ", header has " +
             std::to_string(header.tokenCount));
     }

     if (!isValid_SHA_256_Hex(tokenizer_hash))
     {
         throw std::invalid_argument(
             "Manifest tokenizer_hash must be 64 lowercase hex characters");
     }

     const std::string headerTokenizerHex = SHA_256_BytesToHex(header.tokenizer_SHA256);
     if (headerTokenizerHex != tokenizer_hash)
     {
         throw std::invalid_argument(
             "Shard " + std::to_string(shardId) + " tokenizer hash mismatch: manifest expects " +
             tokenizer_hash + ", header has " + headerTokenizerHex);
     }

     if (!isValid_SHA_256_Hex(entry.checkSum))
     {
         throw std::invalid_argument(
             "Shard " + std::to_string(shardId) +
             " checkSum must be 64 lowercase hex characters");
     }

     const std::string headerPayloadHex = SHA_256_BytesToHex(header.payload_SHA256);
     if (headerPayloadHex != entry.checkSum)
     {
         throw std::invalid_argument(
             "Shard " + std::to_string(shardId) + " payload checksum mismatch: manifest expects " +
             entry.checkSum + ", header has " + headerPayloadHex);
     }  
}