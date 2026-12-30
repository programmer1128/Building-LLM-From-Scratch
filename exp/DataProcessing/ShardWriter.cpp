#include "ShardWriter.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace
{
     bool writeShardBytes(const std::string& fileName,
                          const TokenShardHeader& header,
                          const void* payloadData,
                          std::size_t tokenCount,
                          uint32_t expectedBytesPerToken)
     {
          try
          {
               validateTokenShardHeader(header);
          }
          catch (const std::invalid_argument& e)
          {
               std::cerr << e.what() << "\n";
               return false;
          }

          if (tokenCount == 0 || payloadData == nullptr || header.tokenCount != tokenCount)
          {
               std::cerr << "Token span is empty or does not match header.tokenCount\n";
               return false;
          }
          if (header.bytesPerToken != expectedBytesPerToken)
          {
               std::cerr << "ShardWriter payload element width does not match header.bytesPerToken\n";
               return false;
          }
          if (tokenCount > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) / expectedBytesPerToken)
          {
               std::cerr << "Shard payload byte size overflows std::streamsize\n";
               return false;
          }
          if (fileName.empty())
          {
               std::cerr << "File Name of the shard cannot be empty\n";
               return false;
          }

          const std::filesystem::path finalPath(fileName);
          if (!finalPath.has_filename())
          {
               return false;
          }
          const std::filesystem::path tempPath = finalPath.string() + ".tmp";

          // Create parent directories for nested shard paths (e.g. dataset/train/shard_000.bin)
          if (finalPath.has_parent_path())
          {
               std::error_code ec;
               std::filesystem::create_directories(finalPath.parent_path(), ec);
               if (ec)
               {
                    std::cerr << ec.message() << "\n";
                    return false;
               }
          }

          std::ofstream shardFile(tempPath, std::ios::binary | std::ios::trunc);
          if (!shardFile)
          {
               return false;
          }

          const std::streamsize payloadBytes =
               static_cast<std::streamsize>(tokenCount * expectedBytesPerToken);
          shardFile.write(reinterpret_cast<const char*>(&header), sizeof(TokenShardHeader));
          shardFile.write(reinterpret_cast<const char*>(payloadData), payloadBytes);
          shardFile.flush();
          shardFile.close();

          std::error_code ec;
          if (!shardFile)
          {
               // Delete partial .tmp file on write/close failure
               std::filesystem::remove(tempPath, ec);
               return false;
          }

          // On POSIX filesystems (same directory), rename typically replaces finalPath atomically
          std::filesystem::rename(tempPath, finalPath, ec);
          if (ec)
          {
               std::cerr << ec.message() << "\n";
               std::filesystem::remove(tempPath, ec);
               return false;
          }
          return true;
     }
} // namespace

void ShardWriter::packToUint16Into(std::span<const uint32_t> tokenIDs,
                                   std::vector<uint16_t>& outPacked)
{
     outPacked.resize(tokenIDs.size());
     for (std::size_t i = 0; i < tokenIDs.size(); ++i)
     {
         const uint32_t id = tokenIDs[i];
         if (id > std::numeric_limits<uint16_t>::max())
         {
             outPacked.clear();
             throw std::out_of_range(
                 "Token ID " + std::to_string(id) +
                 " exceeds uint16_t range (65535) at index " + std::to_string(i));
         }
         outPacked[i] = static_cast<uint16_t>(id);
     }
}

bool ShardWriter::createShardFile_16(const std::string& fileName,
                                  const TokenShardHeader& header,
                                  std::span<const uint16_t> tokenIDs)
{
     return writeShardBytes(fileName, header, 
         tokenIDs.data(), 
         tokenIDs.size(), 
         sizeof(uint16_t));
}

bool ShardWriter::createShardFile_32(const std::string& fileName,
                                  const TokenShardHeader& header,
                                  std::span<const uint32_t> tokenIDs)
{
     return writeShardBytes(fileName, header, 
         tokenIDs.data(), 
         tokenIDs.size(), 
         sizeof(uint32_t));
}