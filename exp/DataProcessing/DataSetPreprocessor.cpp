#include "DataSetPreprocessor.h"

#include "DataSetManifest.h"
#include "DataSetReader.h"
#include "tokenizers/BPE_Tokenizer.h"
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stack>
#include <stdexcept>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <iomanip>
#include <span>
#include <sstream>

#include "ShardWriter.h"
#include "TokenShardHeader.h"



void DataSetPreprocessor::validateConfig_And_Tokenizer_MetaData()
{
     
}



void DataSetPreprocessor::addFilePaths(std::vector<std::filesystem::path> &filePaths, 
     const std::vector<std::filesystem::path> &input)
{
     std::stack<std::filesystem::path> directoryStack;
     std::unordered_set<std::filesystem::path> uniquePaths;

     for(const auto& entry: input)
     {
         //every entry of the stack is a directory so we psuh all files in them
         //into out filePaths vector, if any directory, we push them to stack
         while(!directoryStack.empty())
         {
             const std::filesystem::path currDirPath= directoryStack.top();
             directoryStack.pop();

             std::error_code ec;

             for(const auto& nestedEntry: 
                 std::filesystem::directory_iterator(currDirPath))
             {
                 if(nestedEntry.is_directory(ec))
                 {
                     directoryStack.push(nestedEntry);
                 }
                 else if(nestedEntry.is_regular_file(ec))
                 {
                     if(uniquePaths.find(nestedEntry)==uniquePaths.end())
                     {
                         uniquePaths.insert(nestedEntry);
                         filePaths.push_back(nestedEntry);
                     }
                 }
             }
         }
         std::error_code ec;
         if(std::filesystem::is_directory(entry, ec))
         {
             directoryStack.push(entry);
         }
         else if(std::filesystem::is_regular_file(entry, ec))
         {
             if(uniquePaths.find(entry)==uniquePaths.end())
             {
                 uniquePaths.insert(entry);
                 filePaths.push_back(entry);
             }
         }
     }
}

void DataSetPreprocessor::getGroupedFileSet(
             std::unordered_map<std::string, std::vector<std::filesystem::path>> groupedFiles,
             const std::vector<std::filesystem::path>&input)
{
     std::vector<std::filesystem::path> filePaths;

     addFilePaths(filePaths, input);

     if(filePaths.empty())
     {
         throw std::invalid_argument("Give valid arguments as resulting file paths are empty");
     }

     std::sort(filePaths.begin(), filePaths.end());
     
     //filter into separate vectors inside a map
     const std::unordered_set<std::string> allowed = {".txt", ".parquet", ".jsonl"};

     for(auto& file:filePaths)
     {
         std::string ext = file.extension().string();
         if (allowed.contains(ext)) 
         { 
             groupedFiles[ext].push_back(std::move(file));
         }
     }
}




DataSetPreprocessor::Result DataSetPreprocessor::run(const Config& config, const BPETokenizer& tokenizer)
{
     //validate the configuration set 
     validateConfig(config);

     //get tokenizer meta data
     const size_t VOCAB_SIZE= tokenizer.getVocabSize();
     const std::optional<uint32_t> EOS_TOKEN_ID_OPTIONAL= tokenizer.getSpecialTokenId("<|eos|>");

     if(!EOS_TOKEN_ID_OPTIONAL.has_value())
     {
         throw std::invalid_argument("EOS Token ID is not there in the tokenizer");
     }
     //get the actual uint32_t token id by dereferencing the optional 
     const uint32_t EOS_TOKEN_ID = *EOS_TOKEN_ID_OPTIONAL;

     if(!(VOCAB_SIZE>0))
     {
         throw std::invalid_argument("Vocab size is zero");
     }

     if(!(EOS_TOKEN_ID<VOCAB_SIZE))
     {
         throw std::invalid_argument("EOS token id is greater than vocab size");
     }
     
     std::string tokenizer_FingerPrint= tokenizer.fingerprint();

     //validate the tokenizer footprint
     if(!DataSetManifest::isValid_SHA_256_Hex(tokenizer_FingerPrint))
     {
         throw std::invalid_argument("The tokenizer fingerprint is not valid");
     }

     const size_t BYTES_PER_TOKEN= config.tokenDtype=="uint16"? 2 : 4;

     if(config.tokenDtype=="uint16")
     {
         if(!(VOCAB_SIZE<= UINT16_MAX ))
         {
             throw std::invalid_argument("vocab size is not within selected uint16 range");
         }
     }
     else if(config.tokenDtype=="uint32")
     {
         if(!(VOCAB_SIZE<= UINT32_MAX))
         {
             throw std::invalid_argument("vocab size is not within selected uint32 range");
         }
     }


     //construct the manifest path via the config provided
     const std::filesystem::path MANIFEST_PATH = config.outputDir /  config.manifestFilename;

     //construct the shard dir via the config provided
     const std::filesystem::path SHARD_DIR = config.shardsSubdir.empty() ? 
                                             config.outputDir : config.outputDir / config.shardsSubdir;

     //if overwritting the file is disabled then we need to check if manifest path exists already
     //or if the shards_dir contain any shard files                          
     if(!config.overwriteOutput)
     {
         if(std::filesystem::exists(MANIFEST_PATH))
         {
             throw std::invalid_argument
                 ("MANIFEST PATH exists already provide different argument or enable overwrite");
         }

         std::error_code ec;
         if(std::filesystem::exists(SHARD_DIR,ec) 
             && std::filesystem::is_directory(SHARD_DIR, ec))
         {
             for (const auto& entry : std::filesystem::directory_iterator(SHARD_DIR, ec)) 
             {
                 // Check if it's a regular file and matches the ".bin" extension
                 if (entry.is_regular_file(ec) && entry.path().extension() == ".bin") 
                 {
                     throw std::invalid_argument
                         ("SHARD FILES existing in dir exists provide different argument or enable overwrite");
                 }
             }

         }
     }
     else 
     {
         std::error_code ec;
         if(std::filesystem::exists(SHARD_DIR,ec)
             && std::filesystem::is_directory(SHARD_DIR, ec))
         {
             for(const auto& entry: 
                     std::filesystem::directory_iterator(SHARD_DIR,ec))
             {
                 if(entry.is_regular_file(ec) && 
                     (entry.path().extension()==".bin"  || entry.path().extension()==".tmp"))
                 {
                     try 
                     {
                         std::filesystem::remove(entry.path(), ec);
                     } 
                     catch (const std::exception& e) 
                     {
                         std::cerr<<e.what()<<"\n";
                     }
                 }
             }
         }
         std::filesystem::create_directories(config.outputDir);
         std::filesystem::create_directories(config.shardsSubdir);
     }

     // -------------------------------------------------------------------------
     // 3. Discover, deduplicate, filter, and deterministically sort input files
     // -------------------------------------------------------------------------
     // - Initialize an empty list of input file paths.
     // - For each entry in config.inputs:
     //     - Verify it exists (check error_code).
     //     - If regular file: add normalized path to the list.
     //     - If directory: iterate (recursive_directory_iterator if config.recursive,
     //       else directory_iterator) and add every regular file.
     //     - Otherwise: fail loudly.
     // - Sort lexicographically and erase duplicates (std::sort + std::unique) so
     //   passing both a dir and a file inside it never duplicates data, and shard
     //   order stays reproducible across filesystems.
     // - Filter by lowercase file extension (.txt, .jsonl, .parquet, etc.):
     //     - If unsupported and !config.skipUnknownExtensions -> throw.
     //     - If unsupported and config.skipUnknownExtensions  -> ++stats.filesSkipped.
     // - If the final list of supported files is empty -> throw.
      
     std::unordered_map<std::string, std::vector<std::filesystem::path>> groupedFiles;
     getGroupedFileSet(groupedFiles, config.inputs);     

   

     // -------------------------------------------------------------------------
     // 7. Stream every input file through its matching reader
     // -------------------------------------------------------------------------
     // - For each filePath in sortedFiles:
     //     - Dispatch by lowercase extension to construct
     //       std::unique_ptr<DataSetReader::Reader> (Text / Jsonl / Parquet).
     //     - Track bool currentDocHasTokens = false;  // Reset per file!
     //
     //     - while (reader->next(doc)):
     //         - stats.recordsRead  += 1;
     //         - stats.rawBytesRead += doc.text.size();
     //
     //         - docTokens.clear();
     //         - Call tokenizer.encodeOrdinary(doc.text, docTokens)
     //           (MUST be ordinary encoding so literal "<|endoftext|>" in scraped
     //            text or code is never interpreted as a control token).
     //
     //         - If !docTokens.empty():
     //             - Validate each ID < vocabSize (and <= UINT16_MAX if "uint16").
     //             - stats.contentTokens += docTokens.size();
     //             - appendTokens(docTokens);
     //             - currentDocHasTokens = true;
     //
     //         - If doc.endOfDocument:
     //             - If currentDocHasTokens:
     //                 - appendTokens(single-element span containing eosTokenId);
     //                   (Going through appendTokens ensures EOS rolls into token 0
     //                    of the next shard if the current shard just hit full!)
     //                 - stats.eosTokensAdded += 1;
     //                 - stats.docsCompleted  += 1;
     //             - Else:
     //                 - stats.docsSkippedEmpty += 1;
     //                   (Avoids emitting bare or consecutive [EOS, EOS] tokens.)
     //             - currentDocHasTokens = false;
     //
     //     - After reader->next(doc) returns false (EOF on this file):
     //         - Check if (currentDocHasTokens):
     //             - Throw a runtime error (reader broke its contract by ending a
     //               file without emitting endOfDocument = true on the last chunk).
     //         - Pull reader->stats():
     //             - stats.skippedInvalid   += rStats.skippedInvalid;
     //             - stats.docsSkippedEmpty += rStats.skippedEmpty;
     //               (Only if your reader counts skipped whitespace-only records
     //                internally before returning; otherwise avoid double-counting.)
     //         - stats.filesProcessed += 1;

     //we have the files grouped by their extensions
     for(const auto& filePairs: groupedFiles)
     {
         std::string type= filePairs.first;
         std::vector<std::filesystem::path>& filePaths= groupedFiles[type];

         for(const auto& path:filePaths)
         {
             std::unique_ptr<DataSetReader::Reader> reader=getReader(type, path);

             
         }

         
     }


    // -------------------------------------------------------------------------
    // 8. Final shard flush, invariant checks, and atomic manifest commit
    // -------------------------------------------------------------------------
    // - Call flushShard() to write the trailing partial shard (if non-empty).
    // - If manifest.shards.empty() || manifest.total_tokens == 0:
    //     - Throw (do not write an empty/invalid manifest).
    // - Assert / throw on internal accounting mismatch:
    //     - stats.contentTokens + stats.eosTokensAdded == stats.totalTokensWritten
    //     - manifest.total_tokens == stats.totalTokensWritten
    //     - stats.shardsWritten == manifest.shards.size()
    // - Call manifest.save(manifestPath) LAST (runs validate() + atomic rename).
    //   Because the manifest is committed only after every shard succeeds, a
    //   crash mid-run never leaves behind a manifest pointing to missing shards.
    // - Return Result{ std::move(manifest), std::move(manifestPath), stats }.
}



namespace
{
      // -------------------------------------------------------------------------
     // 4. Initialize manifest metadata, counters, and reusable buffers
     // -------------------------------------------------------------------------
     // - Construct DataSetManifest::Manifest and populate:
     //     format_version = 1 (or your manifest version constant)
     //     dataset_id     = config.datasetId
     //     split          = config.split
     //     tokenizer_hash = tokenizerFingerprint
     //     token_dtype    = config.tokenDtype
     //     eos_token_id   = eosTokenId
     //     total_tokens   = 0
     // - Create Stats stats{};
     // - Create uint32_t nextShardId = 0;
     // - Reuse these buffers across the whole run (flat RAM, minimal allocs):
     //     DataSetReader::Document doc;
     //     std::vector<uint32_t> docTokens;   // Cleared/reused every record
     //     std::vector<uint32_t> shardBuffer; // Capped at config.maxTokensPerShard
     //     (Note: reserve shardBuffer up to maxTokensPerShard once, OR cap the
     //      initial reserve if maxTokensPerShard could be set unreasonably large.)
     // - Decode tokenizerFingerprint hex -> 32-byte array once (for TokenShardHeader).
     struct RunState
     {
         DataSetManifest::Manifest manifest;
         DataSetPreprocessor::Stats stats{};

         std::filesystem::path shardsDir;
         std::filesystem::path shardsSubdir;
         uint64_t maxTokensPerShard = 0;
         uint32_t bytesPerToken = 0;
         uint32_t eosTokenId = 0;
         uint64_t nextShardId = 0; // uint64_t avoids wraparound at UINT32_MAX
         std::array<uint8_t, 32> tokenizerSha256{};

         // Reused across the entire run to keep RAM flat and limit allocations.
         DataSetReader::Document doc;
         std::vector<uint32_t> docTokens;
         std::vector<uint32_t> shardBuffer;
         std::vector<uint16_t> uint16Scratch; // Reserved only when bytesPerToken == 2
     };

     RunState initRunState(const DataSetPreprocessor::Config& config,
                          const std::array<uint8_t, 32>& tokenizerSha256,
                          uint32_t eosTokenId,
                          uint32_t bytesPerToken,
                          const std::filesystem::path& shardsDir)
     {
         if (config.maxTokensPerShard == 0)
         {
             throw std::invalid_argument("maxTokensPerShard must be greater than 0");
         }
         const bool dtypeMatchesWidth =
             (config.tokenDtype == "uint16" && bytesPerToken == 2) ||
             (config.tokenDtype == "uint32" && bytesPerToken == 4);
         if (!dtypeMatchesWidth)
         {
             throw std::invalid_argument(
                 "bytesPerToken does not match config.tokenDtype");
         }
         if (bytesPerToken == 2 &&
             eosTokenId > static_cast<uint32_t>(std::numeric_limits<uint16_t>::max()))
         {
             throw std::invalid_argument(
                 "eosTokenId exceeds uint16 range for token_dtype 'uint16'");
         }

         // Fail before processing any input if shardsSubdir would produce an invalid
         // manifest path (e.g. leading '/' or '../').
         const std::filesystem::path probePath =
             config.shardsSubdir.empty()
                 ? std::filesystem::path("shard_00000.bin")
                 : (config.shardsSubdir / "shard_00000.bin");
         if (!DataSetManifest::isSafeRelativeShardPath(probePath.generic_string()))
         {
             throw std::invalid_argument(
                 "shardsSubdir produces an unsafe manifest shard path: " +
                 probePath.generic_string());
         }

         RunState state;
         state.manifest.format_version = 1;
         state.manifest.dataset_id     = config.datasetId;
         state.manifest.split          = config.split;
         state.manifest.tokenizer_hash =
             DataSetManifest::SHA_256_BytesToHex(tokenizerSha256);
         state.manifest.token_dtype    = config.tokenDtype;
         state.manifest.eos_token_id   = eosTokenId;
         state.manifest.total_tokens   = 0;

         state.shardsDir         = shardsDir;
         state.shardsSubdir      = config.shardsSubdir;
         state.maxTokensPerShard = config.maxTokensPerShard;
         state.bytesPerToken     = bytesPerToken;
         state.eosTokenId        = eosTokenId;
         state.tokenizerSha256   = tokenizerSha256;

         // Cap initial reservation (~64 MiB for uint32_t) so a typo in
         // maxTokensPerShard does not OOM before reading starts.
         constexpr uint64_t kMaxInitialReserveTokens = 16'777'216;
         const auto reserveCount = static_cast<std::size_t>(
             std::min<uint64_t>(config.maxTokensPerShard, kMaxInitialReserveTokens));

         state.docTokens.reserve(4096);
         state.shardBuffer.reserve(reserveCount);
         if (bytesPerToken == 2)
         {
             state.uint16Scratch.reserve(reserveCount);
         }

         return state;
     }

     constexpr uint32_t kShardHeaderVersion = 1;

     uint64_t checkedAdd(uint64_t a, uint64_t b, const char* context)
     {
         if (b > std::numeric_limits<uint64_t>::max() - a)
         {
             throw std::overflow_error(context);
         }
         return a + b;
     }

     std::string formatShardFilename(uint32_t shardId)
     {
         std::ostringstream oss;
         oss << "shard_" << std::setw(5) << std::setfill('0') << shardId << ".bin";
         return oss.str();
     }

      // -------------------------------------------------------------------------
     // 5. Define local helper: flushShard()
     // -------------------------------------------------------------------------
     // - If shardBuffer.empty(): return immediately (no-op).
     // - Format filename deterministically (e.g., zero-padded "shard_00000.bin").
     // - Build:
     //     diskPath        = shardsDir / filename
     //     manifestRelPath = (config.shardsSubdir / filename).generic_string()
     //       (generic_string() forces '/' separators for manifest portability.)
     // - Guard nextShardId against uint32_t overflow (before incrementing later).
     // - Build the payload bytes according to tokenDtype:
     //     - "uint32": write shardBuffer directly (4 bytes/token).
     //     - "uint16": narrow each element into a reusable uint16_t buffer after
     //       confirming value <= UINT16_MAX (2 bytes/token).
     // - Fill TokenShardHeader:
     //     magic, version, bytesPerToken, endianFlag,
     //     shardIndex = nextShardId, tokenCount = shardBuffer.size(),
     //     tokenizer_SHA256, payload_SHA256 (computed here or inside ShardWriter).
     // - Write the shard via ShardWriter (ideally atomic .tmp -> rename).
     // - Append DataSetManifest::ShardEntry{
     //       id = nextShardId, path = manifestRelPath,
     //       tokenCount = shardBuffer.size(), checkSum = payloadHex
     //   } to manifest.shards.
     // - Update (checking uint64_t overflow on sums):
     //     manifest.total_tokens    += shardBuffer.size();
     //     stats.totalTokensWritten += shardBuffer.size();
     //     stats.shardsWritten      += 1;
     // - Increment nextShardId.
     // - shardBuffer.clear(); // Keeps heap capacity for the next shard!

     void flushShard(RunState& state)
     {
         if (state.shardBuffer.empty())
         {
             return;
         }
         if (state.nextShardId >
             static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
         {
             throw std::overflow_error("Shard index exceeds uint32_t range");
         }

         const auto shardId = static_cast<uint32_t>(state.nextShardId);
         const uint64_t tokenCount = static_cast<uint64_t>(state.shardBuffer.size());

         // Check cumulative sums before writing so an overflow cannot leave an orphan shard.
         const uint64_t newManifestTotal = checkedAdd(
             state.manifest.total_tokens, tokenCount, "manifest total_tokens overflow");
         const uint64_t newStatsTotal = checkedAdd(
             state.stats.totalTokensWritten, tokenCount, "stats totalTokensWritten overflow");

         const std::string filename = formatShardFilename(shardId);
         const std::filesystem::path diskPath = state.shardsDir / filename;
         const std::filesystem::path relPath =
             state.shardsSubdir.empty()
                 ? std::filesystem::path(filename)
                 : (state.shardsSubdir / filename);
         const std::string manifestRelPath = relPath.generic_string();
         const std::string diskPathStr = diskPath.string();

         std::array<uint8_t, 32> payloadSha256{};
         bool wrote = false;

         if (state.bytesPerToken == 4)
         {
             const std::span<const uint32_t> tokens(state.shardBuffer);
             // Replace with your existing SHA-256 function (must hash the exact uint32 bytes).
             //payloadSha256 = computeSha256Bytes(std::as_bytes(tokens));
 
             const TokenShardHeader header = makeTokenShardHeader(
                 kShardHeaderVersion, shardId, 4, tokenCount,
                 state.tokenizerSha256, payloadSha256);
 
             wrote = ShardWriter::createShardFile_32(diskPathStr, header, tokens);
         }
         else if (state.bytesPerToken == 2)
         {
             state.uint16Scratch.clear();
             ShardWriter::packToUint16Into(state.shardBuffer, state.uint16Scratch);
 
             const std::span<const uint16_t> tokens(state.uint16Scratch);
             // Replace with your existing SHA-256 function (must hash the exact uint16 bytes).
             //payloadSha256 = computeSha256Bytes(std::as_bytes(tokens));
 
             const TokenShardHeader header = makeTokenShardHeader(
                 kShardHeaderVersion, shardId, 2, tokenCount,
                 state.tokenizerSha256, payloadSha256);

             wrote = ShardWriter::createShardFile_16(diskPathStr, header, tokens);
         }
         else
         {
             throw std::invalid_argument(
                 "Unsupported bytesPerToken: " + std::to_string(state.bytesPerToken));
         }

         if (!wrote)
         {
             throw std::runtime_error("Failed to write shard file: " + diskPathStr);
         }

         DataSetManifest::ShardEntry entry;
         entry.id         = shardId;
         entry.path       = manifestRelPath;
         entry.tokenCount = tokenCount;
         entry.checkSum   = DataSetManifest::SHA_256_BytesToHex(payloadSha256);

         state.manifest.shards.push_back(std::move(entry));
         state.manifest.total_tokens    = newManifestTotal;
         state.stats.totalTokensWritten = newStatsTotal;
         ++state.stats.shardsWritten;
         ++state.nextShardId;

         state.shardBuffer.clear(); // Keeps heap capacity for the next shard.
     }



      // -------------------------------------------------------------------------
     // 6. Define local helper: appendTokens(span of uint32_t tokens)
     // -------------------------------------------------------------------------
     // - For exact-token sharding (a single doc/chunk may exceed maxTokensPerShard
     //   or straddle a shard boundary, so use a while-loop, NOT a single if):
     //     offset = 0
     //     while (offset < tokens.size()):
     //         remaining = config.maxTokensPerShard - shardBuffer.size()
     //         toCopy    = std::min(tokens.size() - offset, remaining)
     //         append tokens[offset .. offset + toCopy) into shardBuffer
     //         offset += toCopy
     //         if (shardBuffer.size() == config.maxTokensPerShard):
     //             flushShard()
     // - (Note: if you ever switch to document-aligned sharding instead, you
     //    would flush before starting a doc that wouldn't fit rather than slicing.)

} // anonymous namespace

