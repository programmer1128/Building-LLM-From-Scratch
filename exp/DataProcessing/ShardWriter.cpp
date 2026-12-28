#include "ShardWriter.h"
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <fstream>

bool ShardWriter::createShardFile(const std::string& fileName, const TokenShardHeader& header,
     const std::span<const uint32_t> tokenIDs)
{
     try 
     {
         validateTokenShardHeader(header);
     } 
     catch(const std::invalid_argument& e) 
     {
         std::cerr<<e.what()<<"\n";
         return false;
     }
    
     if (tokenIDs.empty() || header.tokenCount != tokenIDs.size())
     {
         std::cerr << "Token span is empty or does not match header.tokenCount\n";
         return false;
     }
     if (header.bytesPerToken != sizeof(uint32_t))
     {
         std::cerr << "ShardWriter currently supports 4-byte (uint32_t) tokens only\n";
         return false;
     }
     if(fileName.empty())
     {
         std::cerr<<"File Name of the shard cannot be empty\n";
         return false;
     }
     const std::filesystem::path finalPath(fileName);
     if(!finalPath.has_filename())
     {
         return false;
     }
     const std::filesystem::path tempPath = finalPath.string()+".tmp";

     //check if the final path has a parent directory. This helps in checking for
     //paths like /dataset/shard
     if(finalPath.has_parent_path())
     {
         std::error_code ec;
         std::filesystem::create_directories(finalPath.parent_path(),ec);
         if(ec)
         {
             std::cerr<<ec.message()<<"\n";
             return false;
         }
     }

     std::ofstream shardFile(tempPath, std::ios::binary | std::ios::trunc);
     if (!shardFile) 
     { 
         return false; 
     }

     shardFile.write(reinterpret_cast<const char*>(&header), sizeof(TokenShardHeader));
     shardFile.write(reinterpret_cast<const char*>(tokenIDs.data()),
                    static_cast<std::streamsize>(tokenIDs.size() * sizeof(uint32_t)));
     shardFile.flush();
     shardFile.close();

     std::error_code ec;
     if (!shardFile)
     {
         // delete partial .tmp file on write/close failure
         std::filesystem::remove(tempPath, ec);   
         return false;
     }

     // On POSIX filesystems (same directory), rename typically replaces finalPath atomically
     std::filesystem::rename(tempPath, finalPath, ec);
     if (ec)
     {
         std::cerr<<ec.message()<<"\n";
         std::filesystem::remove(tempPath, ec);
         return false;
     }
     return true;
}