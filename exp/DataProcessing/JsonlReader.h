#pragma once

#include "DataSetReader.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

struct JsonlReaderConfig
{
     // Top-level field name (e.g. "text") or RFC 6901 JSON Pointer
     // (e.g. "/content/text", "/messages/0/content").
     std::string textField = "text";

     // Optional top-level field name or RFC 6901 JSON Pointer for
     // Document::source. Falls back to the file path when empty, missing,
     // non-string, or empty in a record.
     std::string sourceField;

     // Hard upper bound on a single raw JSONL line (excluding line ending) so a
     // corrupted line without '\n' cannot exhaust memory.
     std::size_t maxLineBytes = 64u * 1024u * 1024u;

     // Maximum bytes emitted per Document::text chunk (>= 4). Records whose
     // extracted text exceeds chunkSize are split at UTF-8 / whitespace-safe
     // boundaries with endOfDocument = false until the final chunk.
     std::size_t chunkSize = 10u * 1024u * 1024u;

     // Skip empty or whitespace-only extracted texts (and blank JSONL lines).
     bool skipEmpty = true;

     // Skip malformed JSON, non-object rows, missing/non-string textField, and
     // oversized lines instead of throwing.
     bool skipInvalid = true;
};

class JsonlReader : public DataSetReader::Reader
{
     private:

     struct Impl;
     std::unique_ptr<Impl> impl;

     public:

     explicit JsonlReader(const std::string& path, JsonlReaderConfig config = {});
     ~JsonlReader() override;

     JsonlReader(const JsonlReader&) = delete;
     JsonlReader& operator=(const JsonlReader&) = delete;
     JsonlReader(JsonlReader&&) = delete;
     JsonlReader& operator=(JsonlReader&&) = delete;

     bool next(DataSetReader::Document& doc) override;
     const DataSetReader::ReaderStats& stats() const noexcept override;

     bool getEndOfFileStatus() const noexcept;
     std::uint64_t getLineNumber() const noexcept;
};
