#include "DataSetReader.h"

#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace
{
     constexpr std::size_t kDelimiterLookback = 65536u;

     std::size_t returnPoint(std::size_t available, std::size_t expectedLen,
                             std::size_t index, std::size_t size) noexcept
     {
         return (available < expectedLen && index > 0) ? index : size;
     }
} // namespace

namespace DataSetReader
{
     std::size_t findSafeSplitPoint(std::string_view textBuffer)
     {
         if (textBuffer.empty())
         {
             throw std::invalid_argument("text buffer is empty");
         }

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

         // No delimiter found in tail window; avoid slicing a multi-byte UTF-8 char.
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
} // namespace DataSetReader
