#pragma once

#include "DataSetReader.h"
#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string_view>

class TextFileReader: public DataSetReader::Reader
{
     private:

     size_t chunkSize;
     std::ifstream file;
     bool endOfFile=false;

     //this is the buffer left over from the previous file due to the capped size
     //we need this buffer, because if we are setting a size limit of 10MB then 
     //if a file is 12MB it gets split, the remaining 2MB plus the next 8MB from next files
     //will be written in a new ram buffer and sent for encoding via the tokenizer
     std::string leftOverBuffer;
     DataSetReader::ReaderStats readerStats{};

     size_t findSafeSplitPoint(std::string_view textBuffer);


     public:

     bool getEndOfFileStatus()
     {
         return this->endOfFile;
     }

     TextFileReader(const std::string& path, size_t size=10u * 1024u * 1024u): chunkSize(size)
     {
         this->file= std::ifstream(path, std::ios::binary);
         if(file.bad())
         {
             throw std::runtime_error("Bad File Error\n");
         }
     }

     //overriding next inherited from abstract class Reader 
     bool next(DataSetReader::Document& doc) override; 

     //
     const DataSetReader::ReaderStats & stats() const noexcept override;
};