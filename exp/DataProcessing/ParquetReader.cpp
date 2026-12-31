#include "ParquetReader.h"

#include <arrow/array.h>
#include <arrow/io/file.h>
#include <arrow/memory_pool.h>
#include <arrow/record_batch.h>
#include <arrow/type.h>
#include <parquet/arrow/reader.h>
#include <parquet/metadata.h>
#include <parquet/properties.h>
#include <parquet/statistics.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <vector>

namespace
{
     std::string normalizeToken(std::string_view raw)
     {
         std::size_t start = 0u;
         std::size_t end = raw.size();
         while (start < end &&
                DataSetReader::isAsciiWhitespace(static_cast<unsigned char>(raw[start])))
         {
             ++start;
         }
         while (end > start &&
                DataSetReader::isAsciiWhitespace(static_cast<unsigned char>(raw[end - 1u])))
         {
             --end;
         }

         std::string out;
         out.reserve(end - start);
         for (std::size_t i = start; i < end; ++i)
         {
             out.push_back(static_cast<char>(
                 std::tolower(static_cast<unsigned char>(raw[i]))));
         }
         return out;
     }

     bool isSupportedStringType(const arrow::DataType& type) noexcept
     {
         const auto id = type.id();
         if (id == arrow::Type::STRING || id == arrow::Type::LARGE_STRING ||
             id == arrow::Type::STRING_VIEW)
         {
             return true;
         }
         if (id == arrow::Type::DICTIONARY)
         {
             const auto& dictType = static_cast<const arrow::DictionaryType&>(type);
             const auto valId = dictType.value_type()->id();
             return valId == arrow::Type::STRING || valId == arrow::Type::LARGE_STRING ||
                    valId == arrow::Type::STRING_VIEW;
         }
         return false;
     }

     bool isSupportedNumericType(const arrow::DataType& type) noexcept
     {
         switch (type.id())
         {
             case arrow::Type::FLOAT:
             case arrow::Type::DOUBLE:
             case arrow::Type::INT8:
             case arrow::Type::INT16:
             case arrow::Type::INT32:
             case arrow::Type::INT64:
             case arrow::Type::UINT8:
             case arrow::Type::UINT16:
             case arrow::Type::UINT32:
             case arrow::Type::UINT64:
                 return true;
             default:
                 return false;
         }
     }

     // Zero-copy string view extraction from Arrow string arrays and dictionaries.
     // Returned view stays valid until the owning RecordBatch is replaced.
     bool tryGetStringView(const arrow::Array& arr, std::int64_t row, std::string_view& out)
     {
         if (arr.IsNull(row))
         {
             return false;
         }

         switch (arr.type_id())
         {
             case arrow::Type::STRING:
                 out = static_cast<const arrow::StringArray&>(arr).GetView(row);
                 return true;
             case arrow::Type::LARGE_STRING:
                 out = static_cast<const arrow::LargeStringArray&>(arr).GetView(row);
                 return true;
             case arrow::Type::STRING_VIEW:
                 out = static_cast<const arrow::StringViewArray&>(arr).GetView(row);
                 return true;
             case arrow::Type::DICTIONARY:
             {
                 const auto& dictArr = static_cast<const arrow::DictionaryArray&>(arr);
                 const std::int64_t valIdx = dictArr.GetValueIndex(row);
                 return tryGetStringView(*dictArr.dictionary(), valIdx, out);
             }
             default:
                 return false;
         }
     }

     bool tryGetNumericScore(const arrow::Array& arr, std::int64_t row, double& out)
     {
         if (arr.IsNull(row))
         {
             return false;
         }

         switch (arr.type_id())
         {
             case arrow::Type::FLOAT:
                 out = static_cast<double>(static_cast<const arrow::FloatArray&>(arr).Value(row));
                 return true;
             case arrow::Type::DOUBLE:
                 out = static_cast<const arrow::DoubleArray&>(arr).Value(row);
                 return true;
             case arrow::Type::INT8:
                 out = static_cast<double>(static_cast<const arrow::Int8Array&>(arr).Value(row));
                 return true;
             case arrow::Type::INT16:
                 out = static_cast<double>(static_cast<const arrow::Int16Array&>(arr).Value(row));
                 return true;
             case arrow::Type::INT32:
                 out = static_cast<double>(static_cast<const arrow::Int32Array&>(arr).Value(row));
                 return true;
             case arrow::Type::INT64:
                 out = static_cast<double>(static_cast<const arrow::Int64Array&>(arr).Value(row));
                 return true;
             case arrow::Type::UINT8:
                 out = static_cast<double>(static_cast<const arrow::UInt8Array&>(arr).Value(row));
                 return true;
             case arrow::Type::UINT16:
                 out = static_cast<double>(static_cast<const arrow::UInt16Array&>(arr).Value(row));
                 return true;
             case arrow::Type::UINT32:
                 out = static_cast<double>(static_cast<const arrow::UInt32Array&>(arr).Value(row));
                 return true;
             case arrow::Type::UINT64:
                 out = static_cast<double>(static_cast<const arrow::UInt64Array&>(arr).Value(row));
                 return true;
             default:
                 return false;
         }
     }

     bool canSkipRowGroupByScore(const parquet::RowGroupMetaData& rgMeta,
                                 int scoreParquetIdx,
                                 double minScore,
                                 bool strictGt)
     {
         const auto colChunk = rgMeta.ColumnChunk(scoreParquetIdx);
         if (!colChunk || !colChunk->is_stats_set())
         {
             return false;
         }

         const auto stats = colChunk->statistics();
         if (!stats)
         {
             return false;
         }

         if (stats->null_count() == rgMeta.num_rows())
         {
             return true;
         }

         if (!stats->HasMinMax())
         {
             return false;
         }

         double maxVal = std::numeric_limits<double>::quiet_NaN();
         switch (stats->physical_type())
         {
             case parquet::Type::FLOAT:
                 maxVal = static_cast<double>(
                     static_cast<const parquet::FloatStatistics&>(*stats).max());
                 break;
             case parquet::Type::DOUBLE:
                 maxVal = static_cast<const parquet::DoubleStatistics&>(*stats).max();
                 break;
             case parquet::Type::INT32:
                 maxVal = static_cast<double>(
                     static_cast<const parquet::Int32Statistics&>(*stats).max());
                 break;
             case parquet::Type::INT64:
                 maxVal = static_cast<double>(
                     static_cast<const parquet::Int64Statistics&>(*stats).max());
                 break;
             default:
                 return false;
         }

         if (std::isnan(maxVal))
         {
             return false;
         }

         return strictGt ? (maxVal <= minScore) : (maxVal < minScore);
     }

     std::string formatAvailableColumns(const arrow::Schema& schema)
     {
         std::string out;
         for (int i = 0; i < schema.num_fields(); ++i)
         {
             if (i > 0)
             {
                 out += ", ";
             }
             out += schema.field(i)->name();
         }
         return out;
     }

     void throwArrowError(const std::string& context, const arrow::Status& st)
     {
         throw std::runtime_error(context + ": " + st.ToString());
     }
} // namespace

struct ParquetReader::Impl
{
     std::string sourcePath;
     ParquetReaderConfig config;
     std::unordered_set<std::string> allowedLanguages;

     // Declaration order matters: parquetReader must outlive batchReader.
     std::shared_ptr<arrow::io::ReadableFile> inputFile;
     std::unique_ptr<parquet::arrow::FileReader> parquetReader;
     std::unique_ptr<arrow::RecordBatchReader> batchReader;

     std::shared_ptr<arrow::RecordBatch> currentBatch;
     std::int64_t currentRow = 0;

     int textBatchCol = -1;
     int sourceBatchCol = -1;
     int scoreBatchCol = -1;
     int langBatchCol = -1;

     std::int64_t totalRowCount = 0;
     int numRowGroups = 0;
     bool endOfFile = false;
     std::uint64_t nextDocIndex = 0;

     // Spillover state used only when a single extracted record exceeds chunkSize.
     std::string pendingText;
     std::size_t pendingOffset = 0u;
     std::string pendingSource;
     std::uint64_t pendingDocIndex = 0;
     bool hasPending = false;

     DataSetReader::ReaderStats readerStats{};
     ParquetFilterStats fStats{};

     Impl(const std::string& path, ParquetReaderConfig cfg)
         : sourcePath(path),
           config(std::move(cfg))
     {
         if (this->config.chunkSize < 4u)
         {
             throw std::invalid_argument("ParquetReader chunkSize must be at least 4 bytes");
         }
         if (this->config.chunkSize >
             static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()))
         {
             throw std::invalid_argument("ParquetReader chunkSize exceeds std::streamsize limit");
         }
         if (this->config.batchSize == 0u)
         {
             throw std::invalid_argument("ParquetReader batchSize must be positive");
         }
         if (this->config.batchSize >
             static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
         {
             throw std::invalid_argument("ParquetReader batchSize exceeds int64_t limit");
         }
         if (this->config.textColumn.empty())
         {
             throw std::invalid_argument("ParquetReader textColumn cannot be empty");
         }
         if (this->config.maxChars.has_value() && *this->config.maxChars < this->config.minChars)
         {
             throw std::invalid_argument("ParquetReader maxChars cannot be smaller than minChars");
         }
         if (this->config.minScore.has_value())
         {
             if (this->config.scoreColumn.empty())
             {
                 throw std::invalid_argument("ParquetReader minScore requires scoreColumn");
             }
             if (std::isnan(*this->config.minScore))
             {
                 throw std::invalid_argument("ParquetReader minScore cannot be NaN");
             }
         }
         if (!this->config.languages.empty())
         {
             if (this->config.languageColumn.empty())
             {
                 throw std::invalid_argument("ParquetReader languages filter requires languageColumn");
             }
             for (const auto& lang : this->config.languages)
             {
                 const std::string norm = normalizeToken(lang);
                 if (!norm.empty())
                 {
                     this->allowedLanguages.insert(norm);
                 }
             }
             if (this->allowedLanguages.empty())
             {
                 throw std::invalid_argument("ParquetReader languages filter contains no valid entries");
             }
         }
         if (path.empty())
         {
             throw std::invalid_argument("ParquetReader path cannot be empty");
         }

         std::error_code ec;
         if (!std::filesystem::is_regular_file(path, ec))
         {
             const std::string reason =
                 ec ? ec.message() : "path does not exist or is not a regular file";
             throw std::runtime_error("Cannot open Parquet file '" + path + "': " + reason);
         }

         auto openRes = arrow::io::ReadableFile::Open(path, arrow::default_memory_pool());
         if (!openRes.ok())
         {
             throwArrowError("Failed to open Parquet file '" + path + "'", openRes.status());
         }
         this->inputFile = std::move(*openRes);

         parquet::ReaderProperties readerProps = parquet::default_reader_properties();
         readerProps.enable_buffered_stream();

         parquet::ArrowReaderProperties arrowProps;
         arrowProps.set_batch_size(static_cast<std::int64_t>(this->config.batchSize));
         arrowProps.set_use_threads(this->config.useThreads);

         parquet::arrow::FileReaderBuilder builder;
         arrow::Status st = builder.Open(this->inputFile, readerProps);
         if (!st.ok())
         {
             throwArrowError("Failed to parse Parquet metadata for '" + path + "'", st);
         }
         builder.memory_pool(arrow::default_memory_pool());
         builder.properties(arrowProps);

         st = builder.Build(&this->parquetReader);
         if (!st.ok())
         {
             throwArrowError("Failed to build Parquet Arrow reader for '" + path + "'", st);
         }

         std::shared_ptr<arrow::Schema> arrowSchema;
         st = this->parquetReader->GetSchema(&arrowSchema);
         if (!st.ok())
         {
             throwArrowError("Failed to read Parquet schema for '" + path + "'", st);
         }

         const auto fileMeta = this->parquetReader->parquet_reader()->metadata();
         const auto* pqSchema = fileMeta->schema();
         this->numRowGroups = fileMeta->num_row_groups();
         this->totalRowCount = fileMeta->num_rows();
         this->fStats.rowGroupsTotal = static_cast<std::uint64_t>(this->numRowGroups);

         // Deduplicate projected Parquet leaf column indices while preserving
         // the mapping to each logical column role inside each RecordBatch.
         std::vector<int> projectedCols;
         auto registerCol = [&](const std::string& name,
                                const std::string& role,
                                bool requireString,
                                bool requireNumeric,
                                bool optionalMissing) -> int {
             const int arrowIdx = arrowSchema->GetFieldIndex(name);
             if (arrowIdx < 0)
             {
                 if (optionalMissing)
                 {
                     return -1;
                 }
                 throw std::invalid_argument(
                     role + " column '" + name + "' not found in Parquet file '" + path +
                     "'. Available columns: [" + formatAvailableColumns(*arrowSchema) + "]");
             }

             const auto fieldType = arrowSchema->field(arrowIdx)->type();
             if (requireString && !isSupportedStringType(*fieldType))
             {
                 throw std::invalid_argument(
                     role + " column '" + name + "' has unsupported type '" +
                     fieldType->ToString() + "' (expected string or dictionary<string>)");
             }
             if (requireNumeric && !isSupportedNumericType(*fieldType))
             {
                 throw std::invalid_argument(
                     role + " column '" + name + "' has unsupported type '" +
                     fieldType->ToString() + "' (expected numeric integer/float/double)");
             }

             const int pqIdx = pqSchema->ColumnIndex(name);
             if (pqIdx < 0)
             {
                 throw std::invalid_argument(
                     role + " column '" + name + "' is not a flat primitive Parquet column in '" +
                     path + "'");
             }

             for (std::size_t i = 0u; i < projectedCols.size(); ++i)
             {
                 if (projectedCols[i] == pqIdx)
                 {
                     return static_cast<int>(i);
                 }
             }
             projectedCols.push_back(pqIdx);
             return static_cast<int>(projectedCols.size() - 1u);
         };

         this->textBatchCol = registerCol(
             this->config.textColumn, "text", /*requireString=*/true,
             /*requireNumeric=*/false, /*optionalMissing=*/false);

         if (!this->config.sourceColumn.empty())
         {
             this->sourceBatchCol = registerCol(
                 this->config.sourceColumn, "source", /*requireString=*/true,
                 /*requireNumeric=*/false, this->config.allowMissingSourceColumn);
         }

         int scoreParquetIdx = -1;
         if (this->config.minScore.has_value())
         {
             this->scoreBatchCol = registerCol(
                 this->config.scoreColumn, "score", /*requireString=*/false,
                 /*requireNumeric=*/true, /*optionalMissing=*/false);
             scoreParquetIdx = pqSchema->ColumnIndex(this->config.scoreColumn);
         }

         if (!this->allowedLanguages.empty())
         {
             this->langBatchCol = registerCol(
                 this->config.languageColumn, "language", /*requireString=*/true,
                 /*requireNumeric=*/false, /*optionalMissing=*/false);
         }

         // Select only row groups that can contain rows passing minScore.
         std::vector<int> activeRowGroups;
         activeRowGroups.reserve(static_cast<std::size_t>(this->numRowGroups));
         for (int rg = 0; rg < this->numRowGroups; ++rg)
         {
             if (this->config.useRowGroupStatsPruning &&
                 this->config.minScore.has_value() &&
                 scoreParquetIdx >= 0)
             {
                 const auto rgMeta = fileMeta->RowGroup(rg);
                 if (rgMeta && canSkipRowGroupByScore(
                         *rgMeta, scoreParquetIdx, *this->config.minScore,
                         this->config.strictGtScore))
                 {
                     ++this->fStats.rowGroupsSkipped;
                     continue;
                 }
             }
             activeRowGroups.push_back(rg);
         }

         if (activeRowGroups.empty() || this->totalRowCount == 0)
         {
             this->endOfFile = true;
             return;
         }

         auto brRes = this->parquetReader->GetRecordBatchReader(activeRowGroups, projectedCols);
         if (!brRes.ok())
         {
             throwArrowError("Failed to create Parquet RecordBatchReader for '" + path + "'",
                             brRes.status());
         }
         this->batchReader = std::move(*brRes);
     }

     bool advanceBatch()
     {
         this->currentBatch.reset();
         this->currentRow = 0;

         if (!this->batchReader)
         {
             this->endOfFile = true;
             return false;
         }

         while (true)
         {
             std::shared_ptr<arrow::RecordBatch> nextBatch;
             const arrow::Status st = this->batchReader->ReadNext(&nextBatch);
             if (!st.ok())
             {
                 throwArrowError("Failed reading Parquet batch from '" + this->sourcePath + "'", st);
             }
             if (!nextBatch)
             {
                 this->endOfFile = true;
                 return false;
             }
             if (nextBatch->num_rows() == 0)
             {
                 continue;
             }

             this->currentBatch = std::move(nextBatch);
             return true;
         }
     }

     void handleInvalid(const std::string& reason)
     {
         if (!this->config.skipInvalid)
         {
             throw std::runtime_error(
                 "Invalid Parquet record in '" + this->sourcePath + "' at scanned row " +
                 std::to_string(this->fStats.rowsScanned) + ": " + reason);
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
             emitLen = DataSetReader::findSafeSplitPoint(slice);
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

ParquetReader::ParquetReader(const std::string& path, ParquetReaderConfig config)
    : impl(std::make_unique<Impl>(path, std::move(config)))
{
}

ParquetReader::~ParquetReader() = default;

bool ParquetReader::next(DataSetReader::Document& doc)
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
         if (!this->impl->currentBatch ||
             this->impl->currentRow >= this->impl->currentBatch->num_rows())
         {
             if (!this->impl->advanceBatch())
             {
                 return false;
             }
         }

         const auto& batch = *this->impl->currentBatch;
         const std::int64_t row = this->impl->currentRow++;
         ++this->impl->fStats.rowsScanned;

         // Filter on language first (cheap dictionary/short-string compare).
         if (this->impl->langBatchCol >= 0)
         {
             std::string_view langView;
             if (!tryGetStringView(*batch.column(this->impl->langBatchCol), row, langView))
             {
                 ++this->impl->fStats.filteredByLanguage;
                 continue;
             }
             if (!this->impl->allowedLanguages.contains(normalizeToken(langView)))
             {
                 ++this->impl->fStats.filteredByLanguage;
                 continue;
             }
         }

         // Filter on numeric quality score (supports Stage 2 Decay thresholds).
         if (this->impl->scoreBatchCol >= 0)
         {
             double score = 0.0;
             if (!tryGetNumericScore(*batch.column(this->impl->scoreBatchCol), row, score) ||
                 std::isnan(score))
             {
                 this->impl->handleInvalid("NULL or NaN quality score");
                 continue;
             }
             const bool passes = this->impl->config.strictGtScore
                                     ? (score > *this->impl->config.minScore)
                                     : (score >= *this->impl->config.minScore);
             if (!passes)
             {
                 ++this->impl->fStats.filteredByScore;
                 continue;
             }
         }

         // Extract text view (zero-copy from Arrow buffer).
         std::string_view textView;
         const bool hasText =
             tryGetStringView(*batch.column(this->impl->textBatchCol), row, textView);
         if (!hasText)
         {
             if (this->impl->config.skipEmpty)
             {
                 ++this->impl->readerStats.skippedEmpty;
                 continue;
             }
             this->impl->handleInvalid("NULL text value");
             continue;
         }

         if (this->impl->config.skipEmpty && DataSetReader::isWhitespaceOnly(textView))
         {
             ++this->impl->readerStats.skippedEmpty;
             continue;
         }

         if (textView.size() < this->impl->config.minChars ||
             (this->impl->config.maxChars.has_value() &&
              textView.size() > *this->impl->config.maxChars))
         {
             ++this->impl->fStats.filteredByLength;
             continue;
         }

         std::string_view sourceView = this->impl->sourcePath;
         if (this->impl->sourceBatchCol >= 0)
         {
             std::string_view candidate;
             if (tryGetStringView(*batch.column(this->impl->sourceBatchCol), row, candidate) &&
                 !candidate.empty())
             {
                 sourceView = candidate;
             }
         }

         // Fast path: record fits inside chunkSize; copy directly into doc.text.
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

         // Slow path: copy oversized record once and emit safe bounded chunks.
         this->impl->pendingText.assign(textView.data(), textView.size());
         this->impl->pendingOffset = 0u;
         this->impl->pendingSource.assign(sourceView.data(), sourceView.size());
         this->impl->pendingDocIndex = this->impl->nextDocIndex;
         this->impl->hasPending = true;
         this->impl->emitPendingChunk(doc);
         return true;
     }
}

const DataSetReader::ReaderStats& ParquetReader::stats() const noexcept
{
     return this->impl->readerStats;
}

const ParquetFilterStats& ParquetReader::filterStats() const noexcept
{
     return this->impl->fStats;
}

bool ParquetReader::getEndOfFileStatus() const noexcept
{
     return this->impl->endOfFile && !this->impl->hasPending;
}

std::int64_t ParquetReader::getTotalRowCount() const noexcept
{
     return this->impl->totalRowCount;
}

int ParquetReader::getNumRowGroups() const noexcept
{
     return this->impl->numRowGroups;
}
