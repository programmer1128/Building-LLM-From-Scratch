#pragma once

#include "DataSetManifest.h"
#include "DataSetReader.h"
#include "JsonlReader.h"
#include "ParquetReader.h"
#include "TextFileReader.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class BPETokenizer;

class DataSetPreprocessor
{
     public:
     struct Config
     {
         // Input files and/or directories. Directories are scanned and sorted
         // lexicographically so shard ordering is reproducible across filesystems.
         std::vector<std::filesystem::path> inputs;
         bool recursive = true;

         // Output layout: manifest written to outputDir / manifestFilename,
         // shards written to outputDir / shardsSubdir / "shard_00000.bin".
         // Paths stored inside manifest.json stay relative to outputDir.
         std::filesystem::path outputDir;
         std::filesystem::path manifestFilename = "manifest.json";
         std::filesystem::path shardsSubdir; // e.g. "" or "shards"

         // Manifest contract metadata
         std::string datasetId;

         // "train", "val", or "test"
         std::string split;

         // "uint16" (default for 49,152-vocab shards) or "uint32"
         // (matches DataSetManifest::Manifest::token_dtype).
         std::string tokenDtype = "uint16";

         // Special token appended once at the end of each non-empty logical
         // document (looked up via tokenizer.getSpecialTokenId()).
         std::string eosToken = "<|eos|>";

         // Sharding and common reader limits.
         // Shards flush greedily at exact maxTokensPerShard for uniform shard
         // sizes; <|eos|> preserves logical document boundaries across shards.
         uint64_t maxTokensPerShard = 100'000'000;
         std::size_t textChunkBytes = 4 * 1024 * 1024;
         // Applies to JsonlReaderConfig::maxLineBytes (TextFileReader/ParquetReader
         // do not impose a raw line-length cap).
         std::size_t maxDocumentBytes = 64 * 1024 * 1024;
         bool skipInvalidRecords = false;

         // Per-format reader options (textChunkBytes, maxDocumentBytes, and
         // skipInvalidRecords above override chunkSize, maxLineBytes, and
         // skipInvalid respectively).
         JsonlReaderConfig jsonlConfig{};
         ParquetReaderConfig parquetConfig{};

         // If false, fail loudly on unsupported file extensions.
         bool skipUnknownExtensions = false;

         // Guard against clobbering an existing dataset (checks manifestPath
         // and target shard paths before writing).
         bool overwriteOutput = false;
     };


     struct Stats
     {
         uint64_t filesProcessed = 0;
         uint64_t filesSkipped = 0;

         // next() calls returning true (includes mid-file chunks)
         uint64_t recordsRead = 0;

         // Non-empty logical documents terminated with EOS
         uint64_t docsCompleted = 0;

         // Aggregated reader skippedEmpty plus any non-empty chunk that encoded
         // to 0 tokens (no EOS appended for empty documents).
         uint64_t docsSkippedEmpty = 0;

         // Aggregated from reader->stats().skippedInvalid
         uint64_t skippedInvalid = 0;

         // Sum of Document::text.size()
         uint64_t rawBytesRead = 0;

         // Tokens emitted by encodeOrdinaryInto()
         uint64_t contentTokens = 0;

         // EOS tokens appended at non-empty document boundaries
         uint64_t eosTokensAdded = 0;

         // Invariant: contentTokens + eosTokensAdded == totalTokensWritten
         uint64_t totalTokensWritten = 0;
         uint64_t shardsWritten = 0;

         // Aggregated curation counters across any ParquetReader inputs
         ParquetFilterStats parquetFilters{};
     };

     struct Result
     {
         DataSetManifest::Manifest manifest;
         std::filesystem::path manifestPath;
         Stats stats;
     };

     // Executes the streaming pipeline:
     // resolve EOS & validate vocab/dtype -> discover & sort files ->
     // pick reader by extension -> encodeOrdinaryInto (reusing buffer) ->
     // append EOS once per non-empty logical document -> flush shards via
     // ShardWriter -> save manifest.json.
     Result run(const Config& config, const BPETokenizer& tokenizer);

     private:

     // Validates config fields eagerly (throws std::invalid_argument on bad values).
     void validateConfig(const Config& config);

     void addFilePaths(std::vector<std::filesystem::path>& filePaths, 
             const std::vector<std::filesystem::path>&input);

     void getGroupedFileSet(
             std::unordered_map<std::string, std::vector<std::filesystem::path>> groupedFiles,
             const std::vector<std::filesystem::path>&input);

     void validateConfig_And_Tokenizer_MetaData();

     std::unique_ptr<DataSetReader::Reader> getReader(const std::string& type, 
         const std::filesystem::path& path)
     {
         if(type=="txt")
         {
             return std::make_unique<TextFileReader>(path);
         }
         else if(type=="parquet")
         {
             return std::make_unique<ParquetReader>(path);
         }
         else if(type=="jsonl")
         {
             return std::make_unique<JsonlReader>(path);
         }
         else 
         {
             return nullptr;
         }
     }
};