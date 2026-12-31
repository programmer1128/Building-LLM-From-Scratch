#pragma once

#include "DataSetReader.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

struct ParquetReaderConfig
{
     // Required text column name (supports utf8, large_utf8, utf8_view, and
     // dictionary-encoded string columns).
     std::string textColumn = "text";

     // Optional column name written into Document::source (e.g. "url" or
     // "repo_name"). Falls back to the Parquet file path when empty, NULL,
     // empty string, or (when allowMissingSourceColumn is true) absent.
     std::string sourceColumn;
     bool allowMissingSourceColumn = false;

     // Optional quality-score filter for Stage 1 / Stage 2 corpus curation
     // (e.g. DCLM-edu > 3.2, FineMath > 4.1, FinePDFs > 2.1).
     // Supports signed/unsigned integer, float, and double Parquet columns.
     std::string scoreColumn;
     std::optional<double> minScore;
     bool strictGtScore = false;

     // Optional case-insensitive trimmed language allowlist (e.g. Stack-Edu
     // {"python", "java", "cpp", "c++"} on column "lang").
     std::string languageColumn;
     std::vector<std::string> languages;

     // Optional UTF-8 byte length bounds on Document::text (before chunking).
     std::size_t minChars = 0u;
     std::optional<std::size_t> maxChars;

     // Maximum bytes emitted per Document::text chunk (>= 4). Records whose
     // extracted text exceeds chunkSize are emitted in UTF-8 / whitespace-safe
     // bounded chunks sharing docIndex, with endOfDocument = true only on the
     // final chunk.
     std::size_t chunkSize = 10u * 1024u * 1024u;

     // Rows decoded per Arrow RecordBatch (bounds peak RAM per shard).
     std::size_t batchSize = 4096u;

     // Enable Arrow/Parquet internal column-decoding threads.
     bool useThreads = true;

     // Skip Parquet row groups whose footer min/max score statistics guarantee
     // no row can satisfy minScore (or whose score column is entirely NULL).
     bool useRowGroupStatsPruning = true;

     // Skip NULL, empty, or whitespace-only text records (counted in skippedEmpty).
     bool skipEmpty = true;

     // Skip records with invalid/NULL filter values (e.g. NaN or NULL score
     // when minScore is set) instead of throwing.
     bool skipInvalid = true;
};

struct ParquetFilterStats
{
     std::uint64_t rowGroupsTotal = 0;
     std::uint64_t rowGroupsSkipped = 0;
     std::uint64_t rowsScanned = 0;
     std::uint64_t filteredByScore = 0;
     std::uint64_t filteredByLanguage = 0;
     std::uint64_t filteredByLength = 0;
};

// Direct native C++ Parquet reader backed by Apache Arrow / libparquet.
// Streams projected columns row-group by row-group with zero intermediate
// JSONL conversion, zero Python runtime overhead, and bounded RAM.
class ParquetReader : public DataSetReader::Reader
{
     private:

     struct Impl;
     std::unique_ptr<Impl> impl;

     public:

     explicit ParquetReader(const std::string& path, ParquetReaderConfig config = {});
     ~ParquetReader() override;

     ParquetReader(const ParquetReader&) = delete;
     ParquetReader& operator=(const ParquetReader&) = delete;
     ParquetReader(ParquetReader&&) = delete;
     ParquetReader& operator=(ParquetReader&&) = delete;

     bool next(DataSetReader::Document& doc) override;
     const DataSetReader::ReaderStats& stats() const noexcept override;

     const ParquetFilterStats& filterStats() const noexcept;
     bool getEndOfFileStatus() const noexcept;
     std::int64_t getTotalRowCount() const noexcept;
     int getNumRowGroups() const noexcept;
};
