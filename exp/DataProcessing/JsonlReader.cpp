#include "JsonlReader.h"

#include <simdjson.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace
{
     constexpr std::size_t kIoBufferBytes = 1024u * 1024u;
     constexpr std::size_t kDelimiterLookback = 65536u;

     bool isAsciiWhitespace(unsigned char ch) noexcept
     {
         return ch == ' ' || ch == '\n' || ch == '\r' ||
                ch == '\t' || ch == '\v' || ch == '\f';
     }

     bool isWhitespaceOnly(std::string_view text) noexcept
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

     // Converts a bare field name (e.g. "text") into an RFC 6901 JSON Pointer
     // ("/text"), while passing existing JSON Pointers (starting with '/')
     // through verbatim.
     std::string normalizeJsonPointer(std::string_view field)
     {
         if (field.empty())
         {
             return {};
         }
         if (field.front() == '/')
         {
             return std::string(field);
         }

         std::string pointer;
         pointer.reserve(field.size() + 1u);
         pointer.push_back('/');
         for (const char ch : field)
         {
             if (ch == '~')
             {
                 pointer += "~0";
             }
             else if (ch == '/')
             {
                 pointer += "~1";
             }
             else
             {
                 pointer.push_back(ch);
             }
         }
         return pointer;
     }

     std::size_t returnPoint(std::size_t available, std::size_t expectedLen,
                             std::size_t index, std::size_t size) noexcept
     {
         return (available < expectedLen && index > 0) ? index : size;
     }

     // Finds a safe split point within `textBuffer` (up to `maxBytes`) without
     // slicing multi-byte UTF-8 codepoints or multi-character whitespace runs.
     std::size_t findSafeSplitPoint(std::string_view textBuffer)
     {
         if (textBuffer.empty())
         {
             throw std::invalid_argument("text buffer is empty");
         }

         const std::size_t size = textBuffer.size();
         const std::size_t windowStart =
             (size > kDelimiterLookback) ? (size - kDelimiterLookback) : 0;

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

         // No delimiter found in tail window; avoid slicing a UTF-8 sequence.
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

     enum class ReadLineStatus
     {
         Ok,
         Oversized,
         Eof
     };
} // namespace

struct JsonlReader::Impl
{
     std::string sourcePath;
     JsonlReaderConfig config;
     std::string textPointer;
     std::string sourcePointer;

     std::ifstream file;
     bool endOfFile = false;
     std::uint64_t lineNumber = 0;
     std::uint64_t nextDocIndex = 0;

     // Buffered binary reader state so we can scan for '\n' with memchr and
     // enforce maxLineBytes without unbounded std::getline allocations.
     std::vector<char> ioBuffer;
     std::size_t ioPos = 0;
     std::size_t ioEnd = 0;

     // Reusable line buffer kept padded with SIMDJSON_PADDING trailing zero
     // bytes so simdjson::dom::parser::parse(..., realloc_if_needed=false)
     // never reallocates or reads past buffer bounds.
     std::vector<char> lineBuffer;
     simdjson::dom::parser parser;

     // Spillover state used only when a single extracted record exceeds chunkSize.
     std::string pendingText;
     std::size_t pendingOffset = 0;
     std::string pendingSource;
     std::uint64_t pendingDocIndex = 0;
     bool hasPending = false;

     DataSetReader::ReaderStats readerStats{};

     Impl(const std::string& path, JsonlReaderConfig cfg)
         : sourcePath(path),
           config(std::move(cfg)),
           ioBuffer(kIoBufferBytes)
     {
         if (this->config.chunkSize < 4u)
         {
             throw std::invalid_argument("JsonlReader chunkSize must be at least 4 bytes");
         }
         if (this->config.chunkSize >
             static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()))
         {
             throw std::invalid_argument("JsonlReader chunkSize exceeds std::streamsize limit");
         }
         if (this->config.maxLineBytes == 0u)
         {
             throw std::invalid_argument("JsonlReader maxLineBytes must be positive");
         }
         if (this->config.maxLineBytes >
             std::numeric_limits<std::size_t>::max() - simdjson::SIMDJSON_PADDING)
         {
             throw std::invalid_argument("JsonlReader maxLineBytes overflows SIMDJSON_PADDING");
         }
         if (this->config.textField.empty())
         {
             throw std::invalid_argument("JsonlReader textField cannot be empty");
         }
         if (path.empty())
         {
             throw std::invalid_argument("JsonlReader path cannot be empty");
         }

         this->textPointer = normalizeJsonPointer(this->config.textField);
         this->sourcePointer = normalizeJsonPointer(this->config.sourceField);

         // Reject missing paths and directories up front (on Linux, ifstream can
         // open a directory without failing until the first read).
         std::error_code ec;
         if (!std::filesystem::is_regular_file(path, ec))
         {
             const std::string reason =
                 ec ? ec.message() : "path does not exist or is not a regular file";
             throw std::runtime_error("Cannot open JSONL file '" + path + "': " + reason);
         }

         this->file = std::ifstream(path, std::ios::binary);
         if (!this->file.is_open())
         {
             throw std::runtime_error("Failed to open JSONL file: " + path);
         }

         // Start with a modest reusable buffer (grows lazily up to maxLineBytes + padding).
         const std::size_t initialCap =
             std::min<std::size_t>(this->config.maxLineBytes, 64u * 1024u) +
             simdjson::SIMDJSON_PADDING;
         this->lineBuffer.resize(initialCap);
     }

     void ensureLineCapacity(std::size_t neededWithPadding)
     {
         if (this->lineBuffer.size() >= neededWithPadding)
         {
             return;
         }

         const std::size_t maxAllowed = this->config.maxLineBytes + simdjson::SIMDJSON_PADDING;
         std::size_t newSize = this->lineBuffer.size();
         if (newSize > maxAllowed / 2u)
         {
             newSize = maxAllowed;
         }
         else
         {
             newSize = std::max(newSize * 2u, neededWithPadding);
         }
         this->lineBuffer.resize(newSize);
     }

     void padLineBuffer(std::size_t len) noexcept
     {
         std::memset(this->lineBuffer.data() + len, 0, simdjson::SIMDJSON_PADDING);
     }

     ReadLineStatus readLineBounded(std::size_t& outLen)
     {
         outLen = 0;
         bool inLine = false;
         bool discarding = false;

         while (true)
         {
             if (this->ioPos >= this->ioEnd)
             {
                 this->file.read(this->ioBuffer.data(),
                                 static_cast<std::streamsize>(this->ioBuffer.size()));
                 if (this->file.bad())
                 {
                     throw std::runtime_error("I/O error reading JSONL file: " + this->sourcePath);
                 }

                 this->ioPos = 0;
                 this->ioEnd = static_cast<std::size_t>(this->file.gcount());

                 if (this->ioEnd == 0u)
                 {
                     if (!inLine)
                     {
                         this->endOfFile = true;
                         return ReadLineStatus::Eof;
                     }

                     ++this->lineNumber;
                     if (discarding)
                     {
                         return ReadLineStatus::Oversized;
                     }
                     this->padLineBuffer(outLen);
                     return ReadLineStatus::Ok;
                 }
             }

             const char* cursor = this->ioBuffer.data() + this->ioPos;
             const std::size_t remaining = this->ioEnd - this->ioPos;
             const auto* newline =
                 static_cast<const char*>(std::memchr(cursor, '\n', remaining));

             if (newline != nullptr)
             {
                 const std::size_t segmentLen = static_cast<std::size_t>(newline - cursor);
                 this->ioPos += segmentLen + 1u;
                 ++this->lineNumber;

                 if (discarding)
                 {
                     return ReadLineStatus::Oversized;
                 }
                 if (segmentLen > this->config.maxLineBytes - outLen)
                 {
                     return ReadLineStatus::Oversized;
                 }

                 if (segmentLen > 0u)
                 {
                     this->ensureLineCapacity(outLen + segmentLen + simdjson::SIMDJSON_PADDING);
                     std::memcpy(this->lineBuffer.data() + outLen, cursor, segmentLen);
                     outLen += segmentLen;
                 }

                 // Strip CRLF line ending only.
                 if (outLen > 0u && this->lineBuffer[outLen - 1u] == '\r')
                 {
                     --outLen;
                 }

                 this->padLineBuffer(outLen);
                 return ReadLineStatus::Ok;
             }

             inLine = true;
             if (!discarding)
             {
                 if (remaining > this->config.maxLineBytes - outLen)
                 {
                     discarding = true;
                     outLen = 0u;
                 }
                 else
                 {
                     this->ensureLineCapacity(outLen + remaining + simdjson::SIMDJSON_PADDING);
                     std::memcpy(this->lineBuffer.data() + outLen, cursor, remaining);
                     outLen += remaining;
                 }
             }
             this->ioPos = this->ioEnd;
         }
     }

     void handleInvalid(const std::string& reason)
     {
         if (!this->config.skipInvalid)
         {
             throw std::runtime_error(
                 "Invalid JSONL record in '" + this->sourcePath + "' at line " +
                 std::to_string(this->lineNumber) + ": " + reason);
         }
         ++this->readerStats.skippedInvalid;
     }

     void emitPendingChunk(DataSetReader::Document& doc)
     {
         const std::size_t remaining = this->pendingText.size() - this->pendingOffset;
         const std::string_view slice(this->pendingText.data() + this->pendingOffset,
                                      std::min(remaining, this->config.chunkSize));

         std::size_t emitLen = slice.size();
         bool finished = false;
         if (remaining <= this->config.chunkSize)
         {
             finished = true;
         }
         else
         {
             emitLen = findSafeSplitPoint(slice);
         }

         doc.text.assign(slice.data(), emitLen);
         doc.endOfDocument = finished;
         if (doc.source != this->pendingSource)
         {
             doc.source.assign(this->pendingSource);
         }
         doc.docIndex = this->pendingDocIndex;

         this->pendingOffset += emitLen;
         if (finished)
         {
             this->pendingText.clear();
             this->pendingOffset = 0u;
             this->hasPending = false;
             ++this->nextDocIndex;
             ++this->readerStats.docsCompleted;
         }

         ++this->readerStats.recordsEmitted;
         this->readerStats.bytesEmitted += doc.text.size();
     }
};

JsonlReader::JsonlReader(const std::string& path, JsonlReaderConfig config)
    : impl(std::make_unique<Impl>(path, std::move(config)))
{
}

JsonlReader::~JsonlReader() = default;

bool JsonlReader::next(DataSetReader::Document& doc)
{
     if (this->impl->hasPending)
     {
         this->impl->emitPendingChunk(doc);
         return true;
     }

     if (this->impl->endOfFile)
     {
         return false;
     }

     while (true)
     {
         std::size_t lineLen = 0u;
         const ReadLineStatus status = this->impl->readLineBounded(lineLen);

         if (status == ReadLineStatus::Eof)
         {
             return false;
         }

         if (status == ReadLineStatus::Oversized)
         {
             this->impl->handleInvalid("line exceeds maxLineBytes");
             continue;
         }

         const std::string_view lineView(this->impl->lineBuffer.data(), lineLen);
         if (isWhitespaceOnly(lineView))
         {
             ++this->impl->readerStats.skippedEmpty;
             continue;
         }

         // Strict full-line SIMD parse (validates all fields and rejects trailing garbage).
         simdjson::dom::element root;
         const simdjson::error_code parseErr =
             this->impl->parser.parse(this->impl->lineBuffer.data(), lineLen, false).get(root);
         if (parseErr != simdjson::SUCCESS)
         {
             this->impl->handleInvalid(simdjson::error_message(parseErr));
             continue;
         }

         if (root.type() != simdjson::dom::element_type::OBJECT)
         {
             this->impl->handleInvalid("expected top-level JSON object");
             continue;
         }

         simdjson::dom::element textElem;
         const simdjson::error_code pathErr =
             root.at_pointer(this->impl->textPointer).get(textElem);
         if (pathErr == simdjson::INVALID_JSON_POINTER)
         {
             throw std::invalid_argument(
                 "Invalid JSON Pointer for textField '" + this->impl->config.textField +
                 "': " + simdjson::error_message(pathErr));
         }
         if (pathErr != simdjson::SUCCESS)
         {
             this->impl->handleInvalid("missing textField '" + this->impl->config.textField + "'");
             continue;
         }

         std::string_view textView;
         if (textElem.get_string().get(textView) != simdjson::SUCCESS)
         {
             this->impl->handleInvalid("textField '" + this->impl->config.textField +
                                       "' is not a string");
             continue;
         }

         if (this->impl->config.skipEmpty && isWhitespaceOnly(textView))
         {
             ++this->impl->readerStats.skippedEmpty;
             continue;
         }

         std::string_view sourceView = this->impl->sourcePath;
         if (!this->impl->sourcePointer.empty())
         {
             simdjson::dom::element srcElem;
             const simdjson::error_code srcPathErr =
                 root.at_pointer(this->impl->sourcePointer).get(srcElem);
             if (srcPathErr == simdjson::INVALID_JSON_POINTER)
             {
                 throw std::invalid_argument(
                     "Invalid JSON Pointer for sourceField '" + this->impl->config.sourceField +
                     "': " + simdjson::error_message(srcPathErr));
             }
             if (srcPathErr == simdjson::SUCCESS)
             {
                 std::string_view candidate;
                 if (srcElem.get_string().get(candidate) == simdjson::SUCCESS &&
                     !candidate.empty())
                 {
                     sourceView = candidate;
                 }
             }
         }

         // Fast path: record fits within chunkSize, emit directly without spillover copy.
         if (textView.size() <= this->impl->config.chunkSize)
         {
             doc.text.assign(textView.data(), textView.size());
             doc.endOfDocument = true;
             if (doc.source != sourceView)
             {
                 doc.source.assign(sourceView.data(), sourceView.size());
             }
             doc.docIndex = this->impl->nextDocIndex++;

             ++this->impl->readerStats.recordsEmitted;
             ++this->impl->readerStats.docsCompleted;
             this->impl->readerStats.bytesEmitted += doc.text.size();
             return true;
         }

         // Slow path: copy oversized document once and emit in safe bounded chunks.
         this->impl->pendingText.assign(textView.data(), textView.size());
         this->impl->pendingOffset = 0u;
         this->impl->pendingSource.assign(sourceView.data(), sourceView.size());
         this->impl->pendingDocIndex = this->impl->nextDocIndex;
         this->impl->hasPending = true;
         this->impl->emitPendingChunk(doc);
         return true;
     }
}

const DataSetReader::ReaderStats& JsonlReader::stats() const noexcept
{
     return this->impl->readerStats;
}

bool JsonlReader::getEndOfFileStatus() const noexcept
{
     return this->impl->endOfFile && !this->impl->hasPending;
}

std::uint64_t JsonlReader::getLineNumber() const noexcept
{
     return this->impl->lineNumber;
}
