#include "TextFileReader.h"

#include <cstring>
#include <stdexcept>
#include <string>

//this method fills the doc upto the specified size limit
//if there is no more to fill then it returns false
bool TextFileReader::next(DataSetReader::Document &doc)
{
     if(this->endOfFile)
     {
         return false;
     }
     //first copy the remaining left over bytes from the
     //left over buffer of previous file into doc.txt

     const std::size_t carryLen = leftOverBuffer.size();
     if(!this->leftOverBuffer.empty())
     {
         doc.text.resize(this->leftOverBuffer.size());
         std::memcpy(doc.text.data(), this->leftOverBuffer.data(), 
             (this->leftOverBuffer.size()));

         //clear the leftOverBuffer
         this->leftOverBuffer.clear();

         //leftOverBuffer cannot contain more than chunk size by definition of logic here
         //so we need to check, if that has already filled doc.text to chunkSize
         if(doc.text.size()==this->chunkSize)
         {
             //if doc.text already has reached chunk size then we return true immediately
             doc.endOfDocument=false;
             if (doc.source != this->sourcePath)
             {
                 doc.source.assign(this->sourcePath);
             }
             doc.docIndex = 0;
             readerStats.recordsEmitted++;
             readerStats.bytesEmitted += doc.text.size();
             return true;
         }
     }
    
     doc.text.resize(this->chunkSize);

     //continue to append upto chunk size
     file.read(doc.text.data() + carryLen,
          static_cast<std::streamsize>(chunkSize - carryLen));
     const std::size_t totalBytes = carryLen + static_cast<std::size_t>(file.gcount());
     
     doc.text.resize(totalBytes);


     if(file.bad())
     {
         throw std::runtime_error("Bad File Condition\n");
     }

     if (totalBytes==0) 
     {
         this->endOfFile=true;
         return false;
     } 

     if(file.eof())
     {
         this->endOfFile=true;
         doc.endOfDocument=true;
     }
     else 
     {
         doc.endOfDocument=false;
         //if this is not the end of file then we find the safe split point
         std::size_t splitPoint = DataSetReader::findSafeSplitPoint(doc.text);
         
         if(splitPoint<doc.text.size())
         {
             leftOverBuffer.assign(doc.text, splitPoint);
         }
         else if(file.peek() == std::ifstream::traits_type::eof())
         {
             // When a read fills chunkSize exactly at EOF, read() does not set
             // eofbit; verify we did not hit a hard I/O error before completing.
             if(file.bad())
             {
                 throw std::runtime_error("Bad File Condition\n");
             }
             this->endOfFile=true;
             doc.endOfDocument=true;
         }

         //resize doc.text upto the safeSplitPoint index
         doc.text.resize(splitPoint);
     }

     

     if (doc.source != this->sourcePath)
     {
         doc.source.assign(this->sourcePath);
     }
     doc.docIndex = 0;

     readerStats.recordsEmitted++;
     readerStats.bytesEmitted += doc.text.size();
     if (doc.endOfDocument)
     {
         readerStats.docsCompleted++;
     }

     return true;
}

const DataSetReader::ReaderStats& TextFileReader::stats() const noexcept
{
     return readerStats;
}