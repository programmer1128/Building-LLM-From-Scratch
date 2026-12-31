#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace DataSetReader
{
     struct Document
     {
         // Raw UTF-8 text (untouched, no special-token rewriting)
         std::string text;          

         // True only when this completes a logical document
         bool endOfDocument = true; 

          // Source file path or label (for logging/auditing)
         std::string source;   
         
         // 0-based logical document index within `source`
         uint64_t docIndex = 0;     
    };

     struct ReaderStats
     {
         // Calls to next() that returned true (includes mid-file chunks)
         uint64_t recordsEmitted = 0; 

         // Emitted records where endOfDocument == true
         uint64_t docsCompleted = 0;  

         // Raw UTF-8 bytes returned across Document::text
         uint64_t bytesEmitted = 0;   

         // Empty or whitespace-only records skipped
         uint64_t skippedEmpty = 0;  

         // Malformed records skipped (when skip policy is enabled)
         uint64_t skippedInvalid = 0; 
     };

     //this is abstract class (interface in C++) serving as the base class for all the dataset
     //reader classes. The TextReader, JSONL_Reader, ParquetReader, SQLReader... all inherit
     //from this Reader class and implement their own set of methods, each parsing files in a 
     //different manner. 
     class Reader
     {
         public:
         virtual ~Reader() = default;

         // Non-copyable / non-movable base to prevent object slicing.
         // Hold polymorphic readers via std::unique_ptr<DataSetReader::Reader>.
         Reader(const Reader&) = delete;
         Reader& operator=(const Reader&) = delete;
         Reader(Reader&&) = delete;
         Reader& operator=(Reader&&) = delete;

         // Fills `out` with the next document or bounded chunk and returns true,
         // or returns false on clean EOF. Implementations should reuse `out`'s
         // existing string capacities via clear()/assign() instead of `out = Document{}`.
         virtual bool next(Document& out) = 0;

         // Cumulative counters for logging, sanity checks, and throughput tracking.
         virtual const ReaderStats& stats() const noexcept = 0;

         protected:
         Reader() = default;
     };

     inline bool isAsciiWhitespace(unsigned char ch) noexcept
     {
         return ch == ' ' || ch == '\n' || ch == '\r' ||
                ch == '\t' || ch == '\v' || ch == '\f';
     }

     inline bool isWhitespaceOnly(std::string_view text) noexcept
     {
         for (const char ch : text)
         {
             if (!isAsciiWhitespace(static_cast<unsigned char>(ch)))
             {
                 return false;
             }
         }
         return true;
     }

     // Finds a safe split boundary within `textBuffer` without slicing multi-byte
     // UTF-8 codepoints or consecutive ASCII whitespace runs across chunks.
     // Throws std::invalid_argument if `textBuffer` is empty.
     std::size_t findSafeSplitPoint(std::string_view textBuffer);
}