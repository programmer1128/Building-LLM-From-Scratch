#pragma once

#include "DataSetReader.h"
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

class TextFileReader: public DataSetReader::Reader
{
     private:

     std::size_t chunkSize;
     std::string sourcePath;
     std::ifstream file;
     bool endOfFile=false;

     // Leftover tail carried over from the previous chunk when a chunk is split
     // at a safe boundary below chunkSize. The next call prepends these bytes
     // before reading the remainder up to chunkSize from the same file.
     std::string leftOverBuffer;
     DataSetReader::ReaderStats readerStats{};

     std::size_t findSafeSplitPoint(std::string_view textBuffer);


     public:

     bool getEndOfFileStatus() const noexcept
     {
         return this->endOfFile;
     }

     TextFileReader(const std::string& path, std::size_t size=10u * 1024u * 1024u)
         : chunkSize(size), sourcePath(path)
     {
         // Need at least 4 bytes so any single UTF-8 codepoint can fit in a chunk
         if (this->chunkSize < 4)
         {
             throw std::invalid_argument("TextFileReader chunkSize must be at least 4 bytes");
         }
         // Guard cast to std::streamsize in file.read()
         if (this->chunkSize > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()))
         {
             throw std::invalid_argument("TextFileReader chunkSize exceeds std::streamsize limit");
         }
         if (path.empty())
         {
             throw std::invalid_argument("TextFileReader path cannot be empty");
         }

         // Reject missing paths and directories up front (on Linux, ifstream can
         // open a directory without failing until the first read).
         std::error_code ec;
         if (!std::filesystem::is_regular_file(path, ec))
         {
             const std::string reason =
                 ec ? ec.message() : "path does not exist or is not a regular file";
             throw std::runtime_error("Cannot open text file '" + path + "': " + reason);
         }

         this->file = std::ifstream(path, std::ios::binary);
         if (!this->file.is_open())
         {
             throw std::runtime_error("Failed to open text file: " + path);
         }
     }

     //overriding next inherited from abstract class Reader 
     bool next(DataSetReader::Document& doc) override; 

     //
     const DataSetReader::ReaderStats & stats() const noexcept override;
};