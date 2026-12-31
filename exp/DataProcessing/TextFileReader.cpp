#include "TextFileReader.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace 
{
     std::size_t returnPoint(std::size_t available, std::size_t expectedLen,
                             std::size_t index, std::size_t size)
     {
         return (available < expectedLen && index > 0) ? index : size;
     }

     bool isAsciiWhitespace(unsigned char ch) noexcept
     {
         return ch == ' ' || ch == '\n' || ch == '\r' ||
                ch == '\t' || ch == '\v' || ch == '\f';
     }
}


std::size_t TextFileReader::findSafeSplitPoint(std::string_view textBuffer)
{
     if (textBuffer.empty())
     {
         throw std::invalid_argument("text buffer is empty");
     }

     constexpr std::size_t kDelimiterLookback = 65536;
     const std::size_t size = textBuffer.size();
     const std::size_t windowStart =
         (size > kDelimiterLookback) ? (size - kDelimiterLookback) : 0;

     // Scan back within the tail window for '\n' or ' '.
     // Require the next byte to be visible non-whitespace ASCII (0x21..0x7E)
     // (and for ' ', also require the previous byte not to be ASCII whitespace)
     // so multi-character whitespace runs are not split across chunk boundaries.
     for (std::size_t i = size; i > windowStart; --i)
     {
         const std::size_t idx = i - 1;
         const auto point = static_cast<unsigned char>(textBuffer[idx]);

         if (idx + 1 < size)
         {
             const auto next = static_cast<unsigned char>(textBuffer[idx + 1]);
             const bool nextIsVisibleAscii = (next >= 0x21u && next <= 0x7Eu);
             if (nextIsVisibleAscii)
             {
                 if (point == '\n')
                 {
                     return idx + 1;
                 }
                 if (point == ' ' && idx > 0)
                 {
                     const auto prev = static_cast<unsigned char>(textBuffer[idx - 1]);
                     if (!isAsciiWhitespace(prev))
                     {
                         return idx;
                     }
                 }
             }
         }
     }

     // No delimiter found; ensure we don't slice a multi-byte UTF-8 char.
     std::size_t index = size - 1;
     std::size_t contCount = 0;

     while (true)
     {
         const auto point = static_cast<unsigned char>(textBuffer[index]);
 
         if (point <= 0x7Fu)
         {
             return size;
         }
         if ((point & 0xC0u) == 0x80u)
         {
             if (contCount < 3 && index > 0)
             {
                 --index;
                 ++contCount;
                continue;
             }
             return size;
         }

         std::size_t expectedLen = 0;
         if (point >= 0xC2u && point <= 0xDFu)
         {
             expectedLen = 2;
         }
         else if (point >= 0xE0u && point <= 0xEFu)
         {
             expectedLen = 3;
         }
         else if (point >= 0xF0u && point <= 0xF4u)
         {
             expectedLen = 4;
         }
         else
         { 
             return size; // Invalid UTF-8 byte (0xC0, 0xC1, 0xF5..0xFF)
         }

         return returnPoint(size - index, expectedLen, index, size);
     }
}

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
         std::size_t splitPoint = findSafeSplitPoint(doc.text);
         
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