/**
 *  @file text-quotes/quotes.cpp
 *  @author Ash Vardanian
 *  @date December 24, 2026
 *  @brief Finds the Hacker News comments you half remember, for a web page to show.
 *
 *  Mirrors <tt>quotes.py --pieces windows</tt>, comparing raw texts without a neural network:
 *
 *  - USearch folds the case, stores the texts, and walks a graph over them, comparing windows.
 *  - StringZilla finds every window of the quote in a post in one pass, to show what matched.
 */
#include <cstddef> // `std::size_t`
#include <cstdint> // `std::uint8_t`, `std::uint64_t`

#include <algorithm> // `std::max`, `std::ranges::sort`
#include <array>     // `std::array`
#include <bit>       // `std::bit_cast`, `std::byteswap`
#include <ranges>    // `std::views::zip`
#include <span>      // `std::span`
#include <string>    // `std::string`, the only text Emscripten converts from JavaScript
#include <utility>   // `std::move`

#include <emscripten/bind.h> // `emscripten::class_`, `emscripten::value_object`
#include <emscripten/val.h>  // `emscripten::val`

#include <smashtable/basic_vector.hpp> // `st::vector`
#include <stringzilla/string.hpp>      // `sz::string_view_t`
#include <stringzilla/substrings.hpp>  // `sz::substrings_engine_t`
#include <stringzilla/utf8_runes.hpp>  // `sz::utf8_seek`
#include <usearch/usearch.hpp>         // `us::sequence_index_t`, `us::arena_t`, `us::tape_view`

namespace st = ashvardanian::smashtable;
namespace sz = ashvardanian::stringzilla;
namespace us = unum::usearch;

using javascript_t = emscripten::val;
using tape_t = us::tape_view<std::uint8_t>;
using offsets_t = std::array<std::uint64_t, 2>;

/** Characters in the shortest substrings compared, so shorter quotes cannot match anything. */
constexpr std::size_t window_characters_k = 5;

/** Posts a graph walk keeps in sight, many as damaged quotes have no close neighbors. */
constexpr std::size_t graph_expansion_k = 1024;

struct closest_post_t {
    std::size_t row;

    /** Share of the quote's windows the post lacks. */
    double distance;
};

/** A run of a post that is either all shared with the quote, or not at all. */
struct post_part_t {
    std::string text;
    bool matches;
};

[[noreturn]] void throw_error(char const* reason) { javascript_t::global("Error").new_(std::string(reason)).throw_(); }

/** Keys are big-endian, and WebAssembly is little-endian. */
usearch_key_t key_of_row(std::uint64_t row) {
    return std::bit_cast<usearch_key_t>(std::array<std::uint64_t, 2> {0, std::byteswap(row)});
}

std::size_t row_of_key(usearch_key_t key) {
    auto const [high, low] = std::bit_cast<std::array<std::uint64_t, 2>>(key);
    return static_cast<std::size_t>(std::byteswap(low));
}

/** Views one text as a batch, whose @p offsets are zero and its size. */
tape_t tape_of_text(sz::string_view_t text, offsets_t const& offsets) {
    return {reinterpret_cast<std::uint8_t const*>(text.data()), offsets};
}

class post_index_t {
  public:
    post_index_t() {
        usearch_sequence_init_ram_t arguments {};
        arguments.metric = usearch_sequence_metric_utf8_containment_k;
        auto [index, index_status] = us::sequence_index_t::init_ram(arguments);
        if (index_status.failed()) throw_error(index_status.note);
        auto [arena, arena_status] = us::arena_t::make();
        if (arena_status.failed()) throw_error(arena_status.note);
        index_ = std::move(index);
        arena_ = std::move(arena);
    }

    /** Copies the @p text into the graph, to be found as @p row. */
    void insert(std::size_t row, std::string const& text) {
        usearch_key_t const key = key_of_row(row);
        us::status_t const status = index_.insert({&key, 1}, tape_of_text(text, {0, text.size()}),
                                                  {.expansion_factor = graph_expansion_k});
        if (status.failed()) throw_error(status.note);
    }

    /** Finds the @p wanted posts holding most of the @p quote. */
    javascript_t search(std::string const& quote, std::size_t wanted) {
        auto const [found, status] = index_.search(tape_of_text(quote, {0, quote.size()}), wanted, arena_,
                                                   {.expansion_factor = graph_expansion_k});
        if (status.failed()) throw_error(status.note);
        std::span const keys {found.keys, *found.counts};
        std::span const distances {found.scores, *found.counts};
        javascript_t posts = javascript_t::array();
        for (auto const [key, distance] : std::views::zip(keys, distances))
            posts.call<void>("push", closest_post_t {row_of_key(key), distance});
        return posts;
    }

    /** Cuts the @p post into the parts it shares with the @p quote, in any case, and the rest. */
    javascript_t highlight_shared_windows(std::string const& post, std::string const& quote) {
        find_windows_(post, quote);
        javascript_t parts = javascript_t::array();
        auto const show = [&](post_part_t const& part) {
            if (!part.text.empty()) parts.call<void>("push", part);
        };
        std::size_t shown = 0, start = 0, end = 0;
        for (sz_match_t const& match : matches_) {
            if (match.byte_offset > end) {
                show({post.substr(shown, start - shown), false});
                show({post.substr(start, end - start), true});
                shown = end;
                start = match.byte_offset;
            }
            end = (std::max)(end, match.byte_offset + match.byte_length);
        }
        show({post.substr(shown, start - shown), false});
        show({post.substr(start, end - start), true});
        show({post.substr(end), false});
        return parts;
    }

  private:
    /** Fills @c matches_ with every window of the @p quote in the @p post, from first to last. */
    void find_windows_(sz::string_view_t post, sz::string_view_t quote) {
        windows_.clear();
        while (true) {
            std::size_t const length = sz::utf8_seek(quote, window_characters_k);
            if (st::failed(windows_.push_back(quote.substr(0, length)))) throw_error("Out of memory for the quote");
            if (length == sz::string_view_t::npos) break;
            quote = quote.substr(sz::utf8_seek(quote, 1));
        }

        auto [engine, status] = sz::substrings_engine_t::make(std::span<sz::string_view_t const>(windows_),
                                                              sz_uncased_k, sz_substrings_overlapping_k,
                                                              STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO, 0, 0);
        if (sz::failed(status)) throw_error("StringZilla could not prepare the quote");
        std::span<sz::string_view_t const> const posts {&post, 1};
        std::array<std::size_t, 2> offsets {};
        if (sz::failed(engine.find(posts, {}, offsets))) throw_error("StringZilla could not count the matches");
        if (st::failed(matches_.resize(offsets.back()))) throw_error("Out of memory for the matches");
        if (sz::failed(engine.find(posts, matches_, offsets))) throw_error("StringZilla could not find the matches");
        std::ranges::sort(matches_, {}, &sz_match_t::byte_offset);
    }

    us::sequence_index_t index_;
    us::arena_t arena_;
    st::vector<sz::string_view_t> windows_;
    st::vector<sz_match_t> matches_;
};

EMSCRIPTEN_BINDINGS(quotes) {
    emscripten::value_object<closest_post_t>("ClosestPost")
        .field("row", &closest_post_t::row)
        .field("distance", &closest_post_t::distance);
    emscripten::value_object<post_part_t>("PostPart")
        .field("text", &post_part_t::text)
        .field("matches", &post_part_t::matches);
    emscripten::class_<post_index_t>("PostIndex")
        .constructor()
        .function("insert", &post_index_t::insert)
        .function("search", &post_index_t::search)
        .function("highlightSharedWindows", &post_index_t::highlight_shared_windows);
}
