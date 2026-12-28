#pragma once
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <array>
#include <stdexcept>
#include <string_view>

// if dataset processing drops data directly into std::vector<uint32_t> into
// files like shard_000.bin , there can be problem in reading files on different 
//comp env. 

/*
1) When opening the file, the token bit width can be ambiguous. The file
   reader has to know what bit width the tokens are, so that the reader can read 
files dynamically. This prevents us from hard writing the byte lengths in files
and we can dynamically allocate token sizes and the reader can read them dynamically


2) when we are copying the shard files from env using tcp rsync there can be byte corruptions
   that can occur in .bin files. The shard header helps us to verify that

3) the tokenizer has SHA footprint for vocabulary size, and other factors. If the shard footprint
does not match, we can discard the shard while training preventing corrupted training data

*/

//the ordering of the fields is important in the struct, as this struct acts as a header for our
//shard files, so if compiler padding occurs then that can corrupt the headers in the shard files
//leading to various types of headers for every type of shard file created. So we have to order 
//the fields in a way, that compiler padding does not occur.

//modern CPUs read mem fastest when N byte primitives sits at memory addresses divisible by N
//Now this N is determined by alignOf(T) = byte size. So we have to order elements in a way, so
//that the offset it starts with is divisible by its byte size

//also the struct as a whole takes alignment of member of biggest byte size. Compiler rounds up
//size of struct to nearest multiple of this alignment, that causes to add trailing zeroes in some
//cases, which also need to be avoided.


struct TokenShardHeader
{
    //magic number is the first few bytes of the file, that tells the reader what type of
    //file it is.
    char magic[8];

    //version of the shard index file
    uint32_t version;

    //shard index
    uint32_t shardIndex;

    //tokens can be stored in uint16_t and uint32_t depending on decisions in dataset and training
    //if this is not there, everytime for the reader we would have to hard code the size of tokens
    //instead this field makes the reader generic, able to read any token with any byte size
    uint32_t bytesPerToken;

    //endian flag identfies the byte order format in which the file was written. Big endian format
    //places the most significant bit in lowest byte offset, while little endian format places the
    //least significant bit in lowest byte offset
    uint32_t endianFlag;

    //this tells us how many tokens there are in the shard index file
    uint64_t tokenCount;

    //this is the tokenizer footprint or signature on what vocab size and how it was trained, this
    //this is matched with the current tokenizer settings and verified if training can be proceeded
    uint8_t tokenizer_SHA256[32];

    //
    uint8_t payload_SHA256[32];

    uint8_t reserved[32];    
};

inline void validateTokenShardHeader(const TokenShardHeader& header)
{
    if(std::memcmp(header.magic, "LLMSHARD", sizeof(header.magic)) != 0)
    {
       throw std::invalid_argument("Invalid TokenShardHeader magic");
    }
    if(header.version != 1)
    {
       throw std::invalid_argument("Unsupported TokenShardHeader version");
    }
    if(header.bytesPerToken != 2 && header.bytesPerToken != 4)
    {
       throw std::invalid_argument("bytesPerToken must be 2 or 4");
    }
    if(header.endianFlag != 0x01020304u)
    {
       throw std::invalid_argument("Invalid TokenShardHeader endianFlag");
    }
    if(header.tokenCount == 0)
    {
       throw std::invalid_argument("TokenShardHeader tokenCount cannot be 0");
    }
}


inline TokenShardHeader makeTokenShardHeader(
    uint32_t version,
    uint32_t shardIndex,
    uint32_t bytesPerToken,
    uint64_t tokenCount,
    const std::array<uint8_t, 32>& tokenizerSha256,
    const std::array<uint8_t, 32>& payloadSha256)
{
    TokenShardHeader header{}; // zeroes every field, including reserved[32]

    //copy exactly 8 bytes from the 9-byte literal (skipping the trailing '\0') as 
    //strings in C style format have a null character marking the end
    std::memcpy(header.magic, "LLMSHARD", sizeof(header.magic));
    header.version = version;
    header.shardIndex = shardIndex;
    header.bytesPerToken = bytesPerToken;
    header.endianFlag = 0x01020304u;
    header.tokenCount = tokenCount;

    std::memcpy(header.tokenizer_SHA256, tokenizerSha256.data(), sizeof(header.tokenizer_SHA256));
    std::memcpy(header.payload_SHA256, payloadSha256.data(), sizeof(header.payload_SHA256));

    validateTokenShardHeader(header);

    return header;
}

inline uint8_t hexNibble(char c)
{
    if (c >= '0' && c <= '9') 
    {
       return static_cast<uint8_t>(c - '0');
    }
    if (c >= 'a' && c <= 'f') 
    {
       return static_cast<uint8_t>(c - 'a' + 10);
    }
    if (c >= 'A' && c <= 'F') 
    {
       return static_cast<uint8_t>(c - 'A' + 10);
    }
    throw std::invalid_argument("Invalid hex character in SHA-256 string");
}

inline std::array<uint8_t, 32> SHA_256_HexToBytes(std::string_view hex)
{
    if (hex.size() != 64)
    {
       throw std::invalid_argument("SHA-256 hex string must be exactly 64 characters");
    }

    std::array<uint8_t, 32> out{};
    for (std::size_t i = 0; i < out.size(); ++i)
    {
       const uint8_t high = hexNibble(hex[2 * i]);
       const uint8_t low  = hexNibble(hex[2 * i + 1]);
       out[i] = static_cast<uint8_t>((high << 4) | low);
    }
    return out;
}

static_assert(std::is_trivially_copyable_v<TokenShardHeader>, 
              "TokenShardHeader must be trivially copyable");
static_assert(sizeof(TokenShardHeader) == 128, 
              "TokenShardHeader must be exactly 128 bytes with no padding");


