#include "DataSetPreprocessor.h"

#include "DataSetManifest.h"
#include "DataSetReader.h"
#include "ShardWriter.h"
#include "TokenShardHeader.h"
#include "tokenizers/BPE_Tokenizer.h"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stack>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <vector>

namespace
{
     constexpr uint32_t kShardHeaderVersion = 1;
     // Cap initial shard buffer reservation (~64 MiB for uint32_t) so a typo in
     // maxTokensPerShard does not OOM before reading starts.
     constexpr uint64_t kMaxInitialReserveTokens = 16'777'216;

     std::string toLowerAscii(std::string_view input)
     {
         std::string out;
         out.reserve(input.size());
         for (const char ch : input)
         {
             out.push_back(static_cast<char>(
                 std::tolower(static_cast<unsigned char>(ch))));
         }
         return out;
     }

     bool isSupportedExtension(std::string_view lowerExt) noexcept
     {
         return lowerExt == ".txt" || lowerExt == ".jsonl" || lowerExt == ".parquet";
     }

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

     // Computes the exact SHA-256 digest over raw payload bytes via OpenSSL.
     std::array<uint8_t, 32> computeSha256Bytes(std::span<const std::byte> data)
     {
         std::array<uint8_t, 32> digest{};
         unsigned int digestLen = 0;

         const int ok = EVP_Digest(
             data.empty() ? nullptr : data.data(),
             data.size(),
             digest.data(),
             &digestLen,
             EVP_sha256(),
             nullptr);

         if (ok != 1 || digestLen != digest.size())
         {
             throw std::runtime_error("OpenSSL EVP_Digest(EVP_sha256) failed");
         }
         return digest;
     }

     struct RunState
     {
         DataSetManifest::Manifest manifest;
         DataSetPreprocessor::Stats stats{};

         std::filesystem::path shardsDir;
         std::filesystem::path shardsSubdir;
         uint64_t maxTokensPerShard = 0;
         uint32_t bytesPerToken = 0;
         uint32_t eosTokenId = 0;
         std::size_t vocabSize = 0;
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
                           std::size_t vocabSize,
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
         state.vocabSize         = vocabSize;
         state.tokenizerSha256   = tokenizerSha256;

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
             payloadSha256 = computeSha256Bytes(std::as_bytes(tokens));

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
             payloadSha256 = computeSha256Bytes(std::as_bytes(tokens));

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

     // Appends tokens into shardBuffer, flushing whenever maxTokensPerShard is reached.
     // Handles inputs that straddle shard boundaries or exceed maxTokensPerShard.
     void appendTokens(RunState& state, std::span<const uint32_t> tokens)
     {
         std::size_t offset = 0;
         while (offset < tokens.size())
         {
             const uint64_t remaining =
                 state.maxTokensPerShard - static_cast<uint64_t>(state.shardBuffer.size());
             const std::size_t toCopy = static_cast<std::size_t>(
                 std::min<uint64_t>(tokens.size() - offset, remaining));

             const auto begin = tokens.begin() + static_cast<std::ptrdiff_t>(offset);
             const auto end = begin + static_cast<std::ptrdiff_t>(toCopy);
             state.shardBuffer.insert(state.shardBuffer.end(), begin, end);
             offset += toCopy;

             if (static_cast<uint64_t>(state.shardBuffer.size()) == state.maxTokensPerShard)
             {
                 flushShard(state);
             }
         }
     }

     void validateTokenIds(const RunState& state, std::span<const uint32_t> tokens)
     {
         for (const uint32_t id : tokens)
         {
             if (static_cast<std::size_t>(id) >= state.vocabSize)
             {
                 throw std::runtime_error(
                     "Tokenizer produced out-of-range token ID " + std::to_string(id) +
                     " for vocab size " + std::to_string(state.vocabSize));
             }
             if (state.bytesPerToken == 2 &&
                 id > static_cast<uint32_t>(std::numeric_limits<uint16_t>::max()))
             {
                 throw std::out_of_range(
                     "Tokenizer produced token ID " + std::to_string(id) +
                     " exceeding uint16 range (65535)");
             }
         }
     }
} // anonymous namespace

void DataSetPreprocessor::validateConfig(const Config& config)
{
     if (config.inputs.empty())
     {
         throw std::invalid_argument("DataSetPreprocessor inputs cannot be empty");
     }
     if (config.outputDir.empty())
     {
         throw std::invalid_argument("DataSetPreprocessor outputDir cannot be empty");
     }
     if (config.manifestFilename.empty() || !config.manifestFilename.has_filename())
     {
         throw std::invalid_argument("DataSetPreprocessor manifestFilename must be a valid filename");
     }
     if (config.manifestFilename.has_parent_path())
     {
         throw std::invalid_argument("DataSetPreprocessor manifestFilename must not contain directories");
     }
     if (DataSetReader::isWhitespaceOnly(config.datasetId))
     {
         throw std::invalid_argument("DataSetPreprocessor datasetId cannot be empty");
     }
     if (config.split != "train" && config.split != "val" && config.split != "test")
     {
         throw std::invalid_argument("DataSetPreprocessor split must be 'train', 'val', or 'test'");
     }
     if (config.tokenDtype != "uint16" && config.tokenDtype != "uint32")
     {
         throw std::invalid_argument("DataSetPreprocessor tokenDtype must be 'uint16' or 'uint32'");
     }
     if (config.eosToken.empty())
     {
         throw std::invalid_argument("DataSetPreprocessor eosToken cannot be empty");
     }
     if (config.maxTokensPerShard == 0)
     {
         throw std::invalid_argument("DataSetPreprocessor maxTokensPerShard must be positive");
     }
     if (config.textChunkBytes < 4u)
     {
         throw std::invalid_argument("DataSetPreprocessor textChunkBytes must be at least 4 bytes");
     }
     if (config.maxDocumentBytes == 0u)
     {
         throw std::invalid_argument("DataSetPreprocessor maxDocumentBytes must be positive");
     }
     if (!config.shardsSubdir.empty() && config.shardsSubdir.is_absolute())
     {
         throw std::invalid_argument("DataSetPreprocessor shardsSubdir must be a relative path");
     }
}


//stack based directory traversal, to discover all the input files in the dataset
std::vector<std::filesystem::path> DataSetPreprocessor::discoverInputFiles(
     const Config& config, Stats& stats)
{
     std::vector<std::filesystem::path> discovered;
     std::unordered_set<std::filesystem::path> seen;

     auto addCandidate = [&](const std::filesystem::path& rawPath) {
         std::error_code ec;
         const std::filesystem::path normalized =
             std::filesystem::weakly_canonical(rawPath, ec);
         const std::filesystem::path& key = ec ? rawPath : normalized;
         if (!seen.insert(key).second)
         {
             return;
         }

         const std::string lowerExt = toLowerAscii(key.extension().string());
         if (!isSupportedExtension(lowerExt))
         {
             if (!config.skipUnknownExtensions)
             {
                 throw std::invalid_argument(
                     "Unsupported input file extension: " + key.string());
             }
             ++stats.filesSkipped;
             return;
         }

         discovered.push_back(key);
     };

     //file system is a hierarchy tree. So for every level, we may have a new directory
     //that has new files in it. Since dataset is large, stack is used to prevent recursive
     //overhead

     for (const auto& entry : config.inputs)
     {
         std::error_code ec;
         if (!std::filesystem::exists(entry, ec))
         {
             throw std::runtime_error("Input path does not exist: " + entry.string());
         }
         //for regular file we can simply add it to file list
         if (std::filesystem::is_regular_file(entry, ec))
         {
             addCandidate(entry);
         }
         //for a single directory, we first traverse it and all the recursive sub directories
         //inside it using a stack
         else if (std::filesystem::is_directory(entry, ec))
         {
             //if this is a directory, push into stack, push current files into file
             //list and if directory found then again push to same stack
             std::stack<std::filesystem::path> dirStack;
             dirStack.push(entry);

             while (!dirStack.empty())
             {
                 const std::filesystem::path currDir = std::move(dirStack.top());
                 dirStack.pop();

                 std::error_code iterEc;
                 for (const auto& item : std::filesystem::directory_iterator(currDir, iterEc))
                 {
                     std::error_code typeEc;
                     if (item.is_directory(typeEc))
                     {
                         if (config.recursive)
                         {
                             dirStack.push(item.path());
                         }
                     }
                     else if (item.is_regular_file(typeEc))
                     {
                         addCandidate(item.path());
                     }
                 }
                 if (iterEc)
                 {
                     throw std::runtime_error(
                         "Failed iterating directory '" + currDir.string() +
                         "': " + iterEc.message());
                 }
             }
         }
         else
         {
             throw std::invalid_argument(
                 "Input path is neither a regular file nor a directory: " + entry.string());
         }
     }

     std::sort(discovered.begin(), discovered.end());

     if (discovered.empty())
     {
         throw std::invalid_argument("No supported input files discovered");
     }

     return discovered;
}

//factory method for getting the reader class for the required type of file. Unique ptr
//used here to prevent object slicing of derived reader classes
std::unique_ptr<DataSetReader::Reader> DataSetPreprocessor::getReader(
     const std::string& lowerExt,
     const std::filesystem::path& path,
     const Config& config)
{
     if (lowerExt == ".txt")
     {
         return std::make_unique<TextFileReader>(path.string(), config.textChunkBytes);
     }
     if (lowerExt == ".jsonl")
     {
         JsonlReaderConfig jsonlCfg = config.jsonlConfig;
         jsonlCfg.chunkSize = config.textChunkBytes;
         jsonlCfg.maxLineBytes = config.maxDocumentBytes;
         jsonlCfg.skipInvalid = config.skipInvalidRecords;
         return std::make_unique<JsonlReader>(path.string(), std::move(jsonlCfg));
     }
     if (lowerExt == ".parquet")
     {
         ParquetReaderConfig parquetCfg = config.parquetConfig;
         parquetCfg.chunkSize = config.textChunkBytes;
         parquetCfg.skipInvalid = config.skipInvalidRecords;
         return std::make_unique<ParquetReader>(path.string(), std::move(parquetCfg));
     }
     throw std::invalid_argument("Unsupported reader extension: " + lowerExt);
}

//major run method containing the SHARD WRITING LOOP
DataSetPreprocessor::Result DataSetPreprocessor::run(
     const Config& config, const BPETokenizer& tokenizer)
{
     validateConfig(config);

     // Validate tokenizer metadata and resolve EOS token ID.
     const std::size_t vocabSize = tokenizer.getVocabSize();
     if (vocabSize == 0)
     {
         throw std::invalid_argument("Vocab size is zero");
     }

     const std::optional<uint32_t> eosOpt = tokenizer.getSpecialTokenId(config.eosToken);
     if (!eosOpt.has_value())
     {
         throw std::invalid_argument(
             "EOS token '" + config.eosToken + "' is not registered in the tokenizer");
     }
     const uint32_t eosTokenId = *eosOpt;
     if (static_cast<std::size_t>(eosTokenId) >= vocabSize)
     {
         throw std::invalid_argument("EOS token ID is out of range for vocab size");
     }

     const std::string tokenizerFingerprint = tokenizer.fingerprint();
     if (!DataSetManifest::isValid_SHA_256_Hex(tokenizerFingerprint))
     {
         throw std::invalid_argument("Tokenizer fingerprint is not valid lowercase SHA-256 hex");
     }
     const std::array<uint8_t, 32> tokenizerSha256 = SHA_256_HexToBytes(tokenizerFingerprint);

     const uint32_t bytesPerToken = (config.tokenDtype == "uint16") ? 2u : 4u;
     if (bytesPerToken == 2u &&
         vocabSize > static_cast<std::size_t>(std::numeric_limits<uint16_t>::max()) + 1u)
     {
         throw std::invalid_argument(
             "Vocab size exceeds uint16 capacity (65536) for tokenDtype 'uint16'");
     }

     // Compute output paths and initialize/validate state & inputs before
     // creating directories or removing existing shards (so bad inputs never
     // clobber an existing finished dataset).
     const std::filesystem::path manifestPath = config.outputDir / config.manifestFilename;
     const std::filesystem::path shardDir =
         config.shardsSubdir.empty() ? config.outputDir : (config.outputDir / config.shardsSubdir);

     RunState state = initRunState(
         config, tokenizerSha256, vocabSize, eosTokenId, bytesPerToken, shardDir);

     //Deterministically discover, deduplicate, filter, and sort input files.
     const std::vector<std::filesystem::path> sortedFiles =
         discoverInputFiles(config, state.stats);

     //Guard and clean output paths.
     if (!config.overwriteOutput)
     {
         std::error_code ec;
         if (std::filesystem::exists(manifestPath, ec))
         {
             throw std::invalid_argument(
                 "Manifest path already exists (enable overwriteOutput to replace): " +
                 manifestPath.string());
         }
         if (std::filesystem::exists(shardDir, ec) && std::filesystem::is_directory(shardDir, ec))
         {
             for (const auto& entry : std::filesystem::directory_iterator(shardDir, ec))
             {
                 std::error_code typeEc;
                 if (entry.is_regular_file(typeEc) && entry.path().extension() == ".bin")
                 {
                     throw std::invalid_argument(
                         "Existing shard files found in output directory "
                         "(enable overwriteOutput to replace): " +
                         shardDir.string());
                 }
             }
             if (ec)
             {
                 throw std::runtime_error(
                     "Failed inspecting shard directory '" + shardDir.string() +
                     "': " + ec.message());
             }
         }
     }
     else
     {
         std::error_code ec;
         if (std::filesystem::exists(shardDir, ec) && std::filesystem::is_directory(shardDir, ec))
         {
             for (const auto& entry : std::filesystem::directory_iterator(shardDir, ec))
             {
                 std::error_code typeEc;
                 if (entry.is_regular_file(typeEc) &&
                     (entry.path().extension() == ".bin" ||
                      entry.path().extension() == ".tmp"))
                 {
                     std::error_code rmEc;
                     std::filesystem::remove(entry.path(), rmEc);
                     if (rmEc)
                     {
                         throw std::runtime_error(
                             "Failed removing existing file '" + entry.path().string() +
                             "': " + rmEc.message());
                     }
                 }
             }
             if (ec)
             {
                 throw std::runtime_error(
                     "Failed cleaning shard directory '" + shardDir.string() +
                     "': " + ec.message());
             }
         }
     }

     std::filesystem::create_directories(config.outputDir);
     std::filesystem::create_directories(shardDir);

     //Stream every file through its reader into bounded token shards.
     const std::array<uint32_t, 1> eosSpanArr{eosTokenId};
     const std::span<const uint32_t> eosSpan(eosSpanArr);

     //MAJOR SHARD CREATION LOOP THAT TOKENIZES DATASET FILES AND CREATES SHARDS FOR TRAINING
     for (const auto& path : sortedFiles)
     {
         const std::string lowerExt = toLowerAscii(path.extension().string());
         std::unique_ptr<DataSetReader::Reader> reader = getReader(lowerExt, path, config);

         bool currentDocHasTokens = false;

         while (reader->next(state.doc))
         {
             ++state.stats.recordsRead;
             state.stats.rawBytesRead += state.doc.text.size();

             state.docTokens.clear();
             tokenizer.encodeOrdinaryInto(state.doc.text, state.docTokens);

             if (!state.docTokens.empty())
             {
                 validateTokenIds(state, state.docTokens);
                 state.stats.contentTokens = checkedAdd(
                     state.stats.contentTokens,
                     static_cast<uint64_t>(state.docTokens.size()),
                     "stats contentTokens overflow");
                 appendTokens(state, state.docTokens);
                 currentDocHasTokens = true;
             }

             if (state.doc.endOfDocument)
             {
                 if (currentDocHasTokens)
                 {
                     appendTokens(state, eosSpan);
                     ++state.stats.eosTokensAdded;
                     ++state.stats.docsCompleted;
                 }
                 else
                 {
                     ++state.stats.docsSkippedEmpty;
                 }
                 currentDocHasTokens = false;
             }
         }

         if (currentDocHasTokens)
         {
             throw std::runtime_error(
                 "Reader ended file midway through a document without endOfDocument=true: " +
                 path.string());
         }

         const DataSetReader::ReaderStats& rStats = reader->stats();
         state.stats.skippedInvalid += rStats.skippedInvalid;
         state.stats.docsSkippedEmpty += rStats.skippedEmpty;

         if (lowerExt == ".parquet")
         {
             const auto& pf = static_cast<const ParquetReader&>(*reader).filterStats();
             state.stats.parquetFilters.rowGroupsTotal += pf.rowGroupsTotal;
             state.stats.parquetFilters.rowGroupsSkipped += pf.rowGroupsSkipped;
             state.stats.parquetFilters.rowsScanned += pf.rowsScanned;
             state.stats.parquetFilters.filteredByScore += pf.filteredByScore;
             state.stats.parquetFilters.filteredByLanguage += pf.filteredByLanguage;
             state.stats.parquetFilters.filteredByLength += pf.filteredByLength;
         }

         ++state.stats.filesProcessed;
     }

     // Final shard flush, accounting invariant checks, and atomic manifest commit.
     flushShard(state);

     if (state.manifest.shards.empty() || state.manifest.total_tokens == 0)
     {
         throw std::runtime_error("Preprocessing produced zero tokens; manifest was not written");
     }

     const uint64_t expectedTotal = checkedAdd(
         state.stats.contentTokens,
         state.stats.eosTokensAdded,
         "stats contentTokens + eosTokensAdded overflow");
     if (expectedTotal != state.stats.totalTokensWritten ||
         state.manifest.total_tokens != state.stats.totalTokensWritten ||
         state.stats.shardsWritten != state.manifest.shards.size())
     {
         throw std::runtime_error("DataSetPreprocessor internal token/shard accounting mismatch");
     }

     state.manifest.save(manifestPath);

     return Result{
         std::move(state.manifest),
         manifestPath,
         state.stats
     };
}
