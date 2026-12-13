#pragma once
#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

class SplitStateMachine
{
    private:
    enum class CharCategory : uint8_t
    {
        NEWLINE,    // '\r' or '\n'
        WHITESPACE, // '\s' excluding '\r' and '\n'
        LETTER,     // \p{L}
        NUMBER,     // \p{N}
        SYMBOL      // Everything else: [^\s\p{L}\p{N}]
    };

    struct CodePoint
    {
        char32_t cp;
        uint8_t len;
    };

    struct CharInfo
    {
        CharCategory cat;
        uint8_t len;
    };

    struct CodePointRange
    {
        char32_t start;
        char32_t end;
    };

    static const std::array<CharCategory, 128> kAsciiCat;
    static const std::array<CodePointRange, 682> kUnicodeLetterRanges;
    static const std::array<CodePointRange, 145> kUnicodeNumberRanges;

    static constexpr CharCategory asciiCategory(unsigned char b);
    static constexpr CodePoint nextCodepoint(std::string_view data, size_t pos);
    static constexpr bool isUnicodeLetter(char32_t cp);
    static constexpr bool isUnicodeNumber(char32_t cp);
    static constexpr CharCategory classify(char32_t cp);
    static constexpr CharInfo classifyAt(std::string_view data, size_t pos);

    // Rule 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    static constexpr size_t matchContraction(std::string_view data, size_t pos);

    // Rule 2: [^\r\n\p{L}\p{N}]?\p{L}+
    static constexpr size_t matchWords(std::string_view data, size_t pos, CodePoint cp0, CharCategory cat0);

    // Rule 3: \p{N}{1,3}
    static constexpr size_t matchNumbers(std::string_view data, size_t pos, CodePoint cp0, CharCategory cat0);

    // Rule 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
    static constexpr size_t matchSymbols(std::string_view data, size_t pos, CodePoint cp0, CharCategory cat0);

    // Rules 5, 6, and 7: \s*[\r\n]+ | \s+(?!\S) | \s+
    static constexpr size_t matchWhitespace(std::string_view data, size_t pos, CodePoint cp0, CharCategory cat0);

    static constexpr void scanInto(std::string_view data,
                         size_t& pos,
                         std::vector<std::string_view>& outSpans,
                         size_t maxSpans);

    public:
    // Fills outSpans with up to maxSpans pre-tokenized views starting at pos and updates pos.
    // Keeps scanning inside one tight register-local loop while bounding buffer RAM to ~64 KiB.
    static void splitBatch(std::string_view data,
                           size_t& pos,
                           std::vector<std::string_view>& outSpans,
                           size_t maxSpans = 4096);

    static std::vector<std::string_view> split(std::string_view data);
};
