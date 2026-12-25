/**
 *  @file chess-positions/chess.cpp
 *  @author Ash Vardanian
 *  @date December 24, 2026
 *  @brief Teaches USearch to compare chess positions, to find puzzles that need one tactic.
 *
 *  Two boards are compared square by square. A square scores points for what is the same on both,
 *  and the Jaccard distance is the share of all points that the boards don't have in common:
 *
 *      distance = 1 - shared / (first + second - shared)
 *
 *  "Piece overlap", the baseline, gives 1 point for the same piece on the same square. "Capture
 *  threats" gives more for stronger pieces, and most for those that are about to be captured:
 *
 *  @verbatim
 *      Same piece        States      Both      Both      Both      Both
 *      on a square       differ     alone  defended  attacked   hanging
 *      Pawn                  16        28        22        44        96   ♙ ♟
 *      Knight, bishop        28        40        34        68       132   ♘ ♞ ♗ ♝
 *      Rook                  36        48        42        84       156   ♖ ♜
 *      Queen                 48        60        54       108       192   ♕ ♛
 *      King                  32        44        38         -       144   ♔ ♚
 *      Other piece            0        12         6        12        48
 *  @endverbatim
 *
 *  - Alone: no piece of either side reaches it.
 *  - Defended: only its own side reaches it.
 *  - Attacked: the opponent reaches it, but wins nothing by capturing it.
 *  - Hanging: capturing it wins material, even if both sides then recapture, cheapest piece first.
 *    A king in check counts as hanging.
 *
 *  The other piece has to be of the same side. An empty square scores 12 if both sides reach it on
 *  both boards, and 6 if only the same side does. Squares within two steps of the same king on both
 *  boards count twice.
 *
 *  For example, a rook attacks a knight that hangs, until a pawn protects it. As in FEN, capital
 *  letters are White, and N is a knight:
 *
 *  @verbatim
 *      8  . . . . . . k .          . . . . . . k .
 *      7  . . p . . . . .          . . . . . . . .
 *      6  . . . . . . . .          . . p . . . . .
 *      5  . . . n . . . .    ->    . . . n . . . .
 *      4  . . . . . . . .          . . . . . . . .
 *      3  . . . . . . . .          . . . . . . . .
 *      2  . . . . . . . .          . . . . . . . .
 *      1  . . . R . . K .          . . . R . . K .
 *         a b c d e f g h          a b c d e f g h
 *
 *              Before              After               Shared
 *      n       Hanging      132    Attacked      68        28
 *      p       Defended      22    Alone         28         0
 *      R       Alone         48    Alone         48        48
 *      k       Alone     2 x 44    Alone     2 x 44        88
 *      K       Defended  2 x 38    Defended  2 x 38        76
 *      Empty                234                 240       228
 *      Total                600                 548       468
 *
 *      distance = 1 - 468 / (600 + 548 - 468) = 0.31
 *  @endverbatim
 *
 *  Such grades are what makes a graph of boards walkable. A search moves to whichever neighbor is
 *  closer to the query, so it needs to see small differences. From one query, 100,000 boards are at
 *  only 193 different distances by piece overlap, and at 56,230 by capture threats.
 *
 *  NumKong keeps the neighbors, StringZilla splits the file, and ForkUnion spreads the work.
 *  Expects the CC0 puzzles of Lichess, about 1.2 GB once unpacked with <tt>zstd -d</tt>.
 *
 *  @code{.sh}
 *  cmake -B build_release && cmake --build build_release --target chess
 *  build_release/chess --count 200000 --metric capture-threats
 *  @endcode
 *
 *  @see Lichess Puzzles: https://database.lichess.org/#puzzles
 *  @see Static Exchange Evaluation: https://www.chessprogramming.org/Static_Exchange_Evaluation
 */
#include <cmath>   // `std::sqrt`
#include <cstddef> // `std::size_t`, `std::byte`
#include <cstdint> // `std::uint8_t`, `std::uint16_t`
#include <cstdio>  // `stderr`
#include <cstdlib> // `std::abs`, `EXIT_SUCCESS`, `EXIT_FAILURE`

#include <algorithm>  // `std::min`, `std::max`, `std::ranges::rotate`, `std::ranges::find_if`, `std::ranges::fold_left`
#include <array>      // `std::array`
#include <bit>        // `std::countr_zero`, `std::rotl`, `std::byteswap`
#include <chrono>     // `std::chrono::steady_clock`
#include <exception>  // `std::exception`
#include <filesystem> // `std::filesystem::path`
#include <format>     // `std::format`
#include <functional> // `std::bit_or`
#include <print>      // `std::print`, `std::println`
#include <random>     // `std::mt19937`, `std::uniform_int_distribution`
#include <ranges>     // `std::views::zip`, `std::views::iota`
#include <span>       // `std::span`
#include <stdexcept>  // `std::invalid_argument`, `std::runtime_error`
#include <string>     // `std::string`
#include <string_view> // `std::string_view`
#include <utility>     // `std::move`, `std::to_underlying`, `std::unreachable`

#include <cxxopts.hpp> // `cxxopts::Options`, `cxxopts::value`

#include <forkunion/forkunion.hpp> // `fu::pool_t`, `fu::topology_t`
#include <forkunion/types.hpp>     // `fu::status_t`, `fu::thread_in_domain_t`, `fu::standard_yield_t`, `fu::div_ceil`
#include <numkong/reduce.hpp>      // `nk::reduce_moments`
#include <numkong/tensor.hpp>      // `nk::matrix`
#include <numkong/types.hpp>       // `nk::u32_t`, `nk::f32_t`, `nk::f64_t`
#include <numkong/vector.hpp>      // `nk::enumerate`, `nk::vector`
#include <smashtable/basic_vector.hpp>          // `st::vector`
#include <stringzilla/find.hpp>                 // `sz::partition`, `sz::split`
#include <stringzilla/string.hpp>               // `sz::string_view_t`
#include <usearch/basic/ram_index.hpp>          // `us::basic::ram_index`
#include <usearch/utilities/blocking_files.hpp> // `us::util::mapped_file_t`
#include <usearch/utilities/types.hpp>          // `us::util::status_t`, `us::util::f32_t`, `us::util::u64_t`

namespace fs = std::filesystem;
namespace fu = ashvardanian::forkunion;
namespace nk = ashvardanian::numkong;
namespace st = ashvardanian::smashtable;
namespace sz = ashvardanian::stringzilla;
namespace us = unum::usearch;
using us::util::f32_t, us::util::u32_t, us::util::u64_t;
using steady_clock_t = std::chrono::steady_clock;
using time_point_t = steady_clock_t::time_point;
using bytes_view_t = std::span<std::byte const>;

/** How many neighbors of every query are scored. */
constexpr std::size_t neighbors_k = 10;

/** How many neighbors every board links to, and among how many candidates it picks them. */
constexpr std::size_t connectivity_k = 32, expansion_k = 128;

/** Throws if any library refused to do the @p action. */
template <typename status_type_>
void require(status_type_ status, std::string_view action) noexcept(false) {
    if (failed(status)) throw std::runtime_error(std::format("Failed to {}", action));
}

/** Allocates a row of @c neighbors_k zeros for each of the @p queries, or throws. */
template <typename scalar_type_>
nk::matrix<scalar_type_> neighbor_rows(std::size_t queries) noexcept(false) {
    auto [rows, status] = nk::matrix<scalar_type_>::zeros({queries, neighbors_k});
    require(status, "allocate the neighbors");
    return std::move(rows);
}

/** Pieces of the side to move, then of its opponent, as FEN spells them. */
constexpr std::string_view pieces_k = "PNBRQKpnbrqk";

/** A bitboard per entry of @c pieces_k, with square A1 in the lowest bit and H8 in the highest. */
using bitboards_t = std::array<u64_t, pieces_k.size()>;

/** Squares where a step over one or two files, or up or down the board, can end. */
constexpr u64_t not_a_k = 0xFEFEFEFEFEFEFEFE, not_h_k = 0x7F7F7F7F7F7F7F7F;
constexpr u64_t not_ab_k = 0xFCFCFCFCFCFCFCFC, not_gh_k = 0x3F3F3F3F3F3F3F3F;
constexpr u64_t not_1_k = 0xFFFFFFFFFFFFFF00, not_8_k = 0x00FFFFFFFFFFFFFF;

/** Bits to rotate a bitboard by, and the squares where such a step can end. */
struct step_t {
    int shift;
    u64_t landings;
};

/** Steps of a rook, and of a bishop. */
constexpr std::array<step_t, 4> straight_k = {{{8, not_1_k}, {-8, not_8_k}, {1, not_a_k}, {-1, not_h_k}}};
constexpr std::array<step_t, 4> diagonal_k = {
    {{9, not_1_k & not_a_k}, {7, not_1_k & not_h_k}, {-7, not_8_k & not_a_k}, {-9, not_8_k & not_h_k}}};

/** Puts the pieces on a board in the order of FEN, from A8 to H1, so with the ranks reversed. */
bitboards_t place(sz::string_view_t placement) noexcept {
    bitboards_t board {};
    int square = 0;
    for (char const symbol : placement) {
        std::size_t const column = pieces_k.find(symbol);
        if (column != pieces_k.npos) board[column] |= u64_t {1} << (square++ & 63);
        else if (symbol != '/') square += symbol - '0';
    }
    return board;
}

int square_of(sz::string_view_t name) noexcept { return (('8' - name[1]) * 8 + (name[0] - 'a')) & 63; }

enum class side_t { white_k, black_k };

/** Plays a @p move like e7e8q on a board with reversed ranks, and tells whose move it was. */
side_t play(sz::string_view_t move, bitboards_t& board) noexcept {
    int const origin = square_of(move), target = square_of(move.substr(2)), files = move[2] - move[0];
    u64_t const lifted = u64_t {1} << origin, landed = u64_t {1} << target;
    std::size_t mover = 0;
    u64_t captured = 0;
    for (auto const [column, squares] : nk::enumerate(board)) {
        if (squares & lifted) mover = column;
        captured |= squares & landed;
        squares &= ~(lifted | landed);
    }
    // A pawn changes files onto an empty square only by taking en passant
    if (mover % 6 == pieces_k.find('P') && files && !captured)
        board[(mover + 6) % 12] &= ~(u64_t {1} << ((origin + files) & 63));
    if (mover % 6 == pieces_k.find('K') && std::abs(files) == 2)
        board[mover - 2] ^= u64_t {1} << ((origin + (files > 0 ? 3 : -4)) & 63) | u64_t {1}
                                                                                      << ((origin + files / 2) & 63);
    board[move.size() == 5 ? mover - mover % 6 + pieces_k.find(move[4]) % 6 : mover] |= landed;
    return mover < 6 ? side_t::white_k : side_t::black_k;
}

/** The position after a @p move, turned to the side to move. */
bitboards_t decode(sz::string_view_t placement, sz::string_view_t move) noexcept {
    bitboards_t board = place(placement);
    // Black already plays up, and only has to come first
    if (play(move, board) == side_t::white_k) std::ranges::rotate(board, board.begin() + 6);
    // Ranks are bytes, see https://www.chessprogramming.org/Flipping_Mirroring_and_Rotating
    else
        for (u64_t& squares : board) squares = std::byteswap(squares);
    return board;
}

/**
 *  @brief Marks all squares on the way of all sliders, up to the first piece, by moving 1, 2 and 4
 *      squares at once.
 *
 *  @see Kogge-Stone Fill: https://www.chessprogramming.org/Kogge-Stone_Algorithm
 */
u64_t slide(u64_t sliders, u64_t free, std::array<step_t, 4> const& steps) noexcept {
    u64_t reached = 0;
    for (auto const [shift, landings] : steps) {
        u64_t filled = sliders, open = free & landings;
        for (int squares = 1; squares != 8; squares *= 2) {
            filled |= open & std::rotl(filled, shift * squares);
            open &= std::rotl(open, shift * squares);
        }
        reached |= std::rotl(filled, shift) & landings;
    }
    return reached;
}

/**
 *  @brief The squares that pieces of one kind attack or defend, sliding only over @p free squares.
 *
 *  @see Knight Attacks: https://www.chessprogramming.org/Knight_Pattern
 */
u64_t attack(std::size_t column, u64_t pieces, u64_t free) noexcept {
    u64_t const beside = (pieces << 1 & not_a_k) | (pieces >> 1 & not_h_k);
    u64_t const two_files = (pieces << 2 & not_ab_k) | (pieces >> 2 & not_gh_k);
    switch (column % 6) {
    case 0: return column ? beside >> 8 : beside << 8;
    case 1: return beside << 16 | beside >> 16 | two_files << 8 | two_files >> 8;
    case 2: return slide(pieces, free, diagonal_k);
    case 3: return slide(pieces, free, straight_k);
    case 4: return slide(pieces, free, straight_k) | slide(pieces, free, diagonal_k);
    default: return beside | (beside | pieces) << 8 | (beside | pieces) >> 8;
    }
}

/** What can happen to a piece on its square. */
enum class state_t : std::uint8_t { alone_k, defended_k, attacked_k, hanging_k };

/** Which side can move a piece to an empty square, ours being the one to move. */
enum class reach_t : std::uint8_t { nobody_k, ours_k, theirs_k, both_k };

/** What USearch stores: a position, with one bitboard per yes-or-no question about a square. */
struct board_t {

    /** Three bits of the kind of the piece, from 1 in the order of @c pieces_k, or 0 if empty. */
    std::array<u64_t, 3> kind {};

    /** Two bits of the @c state_t of the piece, or of the @c reach_t of an empty square. */
    std::array<u64_t, 2> state {};

    /** Pieces of the opponent, and the squares within two steps of either king. */
    u64_t theirs = 0, near_ours = 0, near_theirs = 0;

    /** All points it can score, which every distance needs. */
    std::uint16_t total = 0;

    u64_t occupied() const noexcept { return kind[0] | kind[1] | kind[2]; }

    /** The kind of the piece on a square from A1 to H8, plus 8 if it's the opponent's. */
    std::size_t piece_at(std::size_t square) const noexcept {
        return (kind[0] >> square & 1) | (kind[1] >> square & 1) << 1 | (kind[2] >> square & 1) << 2 |
               (theirs >> square & 1) << 3;
    }
};

/** The squares where a number, stored as one bitboard per bit, equals the @p value. */
template <std::size_t bits_>
u64_t squares_with(std::array<u64_t, bits_> const& number, std::size_t value) noexcept {
    u64_t squares = ~u64_t {0};
    for (auto const [bit, ones] : nk::enumerate(number)) squares &= value >> bit & 1 ? ones : ~ones;
    return squares;
}

/** How many pieces of every kind attack one square. */
using attackers_t = std::array<std::uint8_t, 6>;

/** The most that the @p attackers can win on a square, taking with the cheapest piece first and
 *  stopping once it doesn't pay. Pieces behind other pieces don't count. */
int capture_gain(std::size_t victim, attackers_t attackers, attackers_t const& defenders) noexcept {
    constexpr std::array<int, 6> values = {1, 3, 3, 5, 9, 100};
    auto const cheapest = std::ranges::find_if(attackers, [](int count) noexcept { return count != 0; });
    if (cheapest == attackers.end()) return 0;
    --*cheapest;
    std::size_t const taker = static_cast<std::size_t>(cheapest - attackers.begin());
    return (std::max)(0, values[victim] - capture_gain(taker, defenders, attackers));
}

/** Finds the state of every square by the pieces that reach it, and the squares near the kings. */
board_t judge(bitboards_t const& pieces) noexcept {
    u64_t const free = ~std::ranges::fold_left(pieces, u64_t {0}, std::bit_or {});

    board_t board;
    std::array<std::array<attackers_t, 2>, 64> attackers {};
    for (auto const [column, squares] : nk::enumerate(pieces)) {
        for (auto [bit, ones] : nk::enumerate(board.kind)) ones |= (column % 6 + 1) >> bit & 1 ? squares : 0;
        board.theirs |= column < 6 ? 0 : squares;
        for (u64_t left = squares; left; left &= left - 1) {
            for (u64_t reached = attack(column, left & -left, free); reached; reached &= reached - 1)
                ++attackers[static_cast<std::size_t>(std::countr_zero(reached))][column / 6][column % 6];
        }
    }

    // Two steps of a king
    board.near_ours = pieces[5], board.near_theirs = pieces[11];
    for (u64_t* const zone : {&board.near_ours, &board.near_ours, &board.near_theirs, &board.near_theirs})
        *zone |= attack(5, *zone, free);

    for (auto const [index, sides] : nk::enumerate(attackers)) {
        std::size_t const kind = board.piece_at(index) & 7, owner = board.piece_at(index) >> 3;
        bool const guarded = sides[owner] != attackers_t {}, attacked = sides[1 - owner] != attackers_t {};
        reach_t const reach = guarded && attacked ? reach_t::both_k
                              : attacked          ? reach_t::theirs_k
                              : guarded           ? reach_t::ours_k
                                                  : reach_t::nobody_k;
        state_t state = guarded ? state_t::defended_k : state_t::alone_k;
        if (kind && attacked)
            state = capture_gain(kind - 1, sides[1 - owner], sides[owner]) ? state_t::hanging_k : state_t::attacked_k;
        u64_t const code = kind ? std::to_underlying(state) : std::to_underlying(reach);
        board.state[0] |= (code & 1) << index, board.state[1] |= (code >> 1) << index;
    }
    return board;
}

/** One line of the file, which every other field is read from when needed. */
struct puzzle_t {
    sz::string_view_t line;

    /** A bit per tactical theme, numbered as they come up in the file. */
    u64_t tactics = 0;
};

/** The indexed puzzles, and those searched for. */
struct dataset_t {
    std::span<puzzle_t const> puzzles, queries;
};

/** Themes describing the length, phase, outcome or origin of a puzzle, rather than its tactic. */
constexpr std::array<std::string_view, 25> ignored_themes_k = {
    "oneMove",      "short",         "long",          "veryLong",         "opening",   "middlegame", "endgame",
    "pawnEndgame",  "knightEndgame", "bishopEndgame", "rookEndgame",      "advantage", "crushing",   "equality",
    "queenEndgame", "mate",          "mateIn1",       "queenRookEndgame", "mateIn2",   "mateIn3",    "mateIn4",
    "mateIn5",      "master",        "superGM",       "masterVsMaster",
};

/** The bits of the tactical @p themes, numbering new ones in the empty slots of @p known. */
u64_t parse_tactics(sz::string_view_t themes, std::array<sz::string_view_t, 64>& known) noexcept(false) {
    u64_t bits = 0;
    for (sz::string_view_t const theme : sz::split(themes, " ")) {
        if (theme.empty() || std::ranges::contains(ignored_themes_k, std::string_view {theme})) continue;
        auto const slot = std::ranges::find_if(
            known, [&](sz::string_view_t name) noexcept { return name.empty() || name == theme; });
        if (slot == known.end()) throw std::runtime_error("Too many themes for 64 bits");
        *slot = theme;
        bits |= u64_t {1} << (slot - known.begin());
    }
    return bits;
}

/** The columns of the file that we use. */
struct columns_t {
    sz::string_view_t id, position, moves, themes, game_link;
};

/** Splits PuzzleId, FEN, Moves, four columns of statistics, Themes and GameUrl. */
columns_t columns_of(sz::string_view_t line) noexcept {
    std::array<sz::string_view_t, 9> all;
    std::size_t filled = 0;
    for (sz::string_view_t const column : sz::split(line, ",")) {
        if (filled == all.size()) break;
        all[filled++] = column;
    }
    return {.id = all[0], .position = all[1], .moves = all[2], .themes = all[7], .game_link = all[8]};
}

/** The identifier in a link to a game, which has a folder in front in recent files. */
sz::string_view_t game_of(puzzle_t const& puzzle) noexcept {
    constexpr sz::string_view_t site = "https://lichess.org/", folder = "game/";
    sz::string_view_t const link = columns_of(puzzle.line).game_link,
                            path = link.substr((std::min)(link.size(), site.size()));
    return path.substr(path.substr(0, folder.size()) == folder ? folder.size() : 0).substr(0, 8);
}

/** The position to solve, which the file stores before the mistake of the opponent. */
board_t board_of(puzzle_t const& puzzle) noexcept {
    columns_t const columns = columns_of(puzzle.line);
    return judge(decode(sz::partition(columns.position, " ").before, sz::partition(columns.moves, " ").before));
}

/** The @p bytes of a file as characters. */
[[nodiscard]] sz::string_view_t text_of(bytes_view_t bytes) noexcept {
    return {reinterpret_cast<char const*>(bytes.data()), bytes.size()};
}

/** Reads @p count puzzles, which random identifiers keep in a random order, and then as many
 *  @p queries that need a tactic. */
st::vector<puzzle_t> load_puzzles(sz::string_view_t text, std::size_t count, std::size_t queries) noexcept(false) {
    st::vector<puzzle_t> puzzles;
    require(puzzles.reserve(count + queries), "allocate the puzzles");
    std::array<sz::string_view_t, 64> known {};
    // The first line names the columns
    for (sz::string_view_t const line : sz::split(sz::partition(text, "\n").after, "\n")) {
        if (puzzles.size() == count + queries || line.empty()) break;
        columns_t const columns = columns_of(line);
        if (sz::partition(columns.moves, " ").before.size() < 4)
            throw std::runtime_error(std::format("Expected a puzzle, not: {}", std::string_view {line}));
        u64_t const tactics = parse_tactics(columns.themes, known);
        if (puzzles.size() >= count && !tactics) continue;
        require(puzzles.push_back({line, tactics}), "keep a puzzle");
    }
    if (puzzles.size() != count + queries) throw std::invalid_argument("The file has too few puzzles");
    return puzzles;
}

/** The points that a square scores if two boards agree on it, as in the table at the top. */
struct points_t {

    /** By the kind of the piece on both, from an empty square and a pawn to a king: first in
     *  different states, and then in the same one, in the order of @c state_t or @c reach_t. */
    std::array<std::array<std::uint8_t, 5>, 7> same_piece;

    /** By the same, for different pieces of one side. */
    std::array<std::uint8_t, 5> other_piece;

    /** How many times to count squares near the same king. */
    std::uint8_t near_king;
};

constexpr points_t piece_overlap_points_k = {
    .same_piece =
        {{{}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}},
    .other_piece = {},
    .near_king = 1,
};

constexpr points_t capture_threats_points_k = {
    .same_piece = {{
        {0, 0, 6, 6, 12},       // Empty
        {16, 28, 22, 44, 96},   // Pawn
        {28, 40, 34, 68, 132},  // Knight
        {28, 40, 34, 68, 132},  // Bishop
        {36, 48, 42, 84, 156},  // Rook
        {48, 60, 54, 108, 192}, // Queen
        {32, 44, 38, 0, 144},   // King
    }},
    .other_piece = {0, 12, 6, 12, 48},
    .near_king = 2,
};

/**
 *  @brief One minus the points that two boards share, out of the points on either of them.
 *
 *  USearch calls @c reset with a query, @c push with every candidate until one is refused, and
 *  @c drain for all their distances at once. Candidates stay in place until then, so pointers do.
 *  Every thread has a metric of its own.
 */
template <points_t const& points_>
struct board_metric {
    board_t query {};

    /** The points of all squares, with one bitboard per bit: if the other board has the same piece
     *  in the same state, only the same piece, or only the same state. */
    std::array<u64_t, 8> same {}, same_piece {}, same_state {};
    std::array<board_t const*, 64> staged {};
    std::size_t staged_count = 0;

    /** Adds the @p points of some @p squares to numbers stored as one bitboard per bit. */
    static void assign(std::array<u64_t, 8>& numbers, u64_t squares, std::uint8_t points) noexcept {
        for (auto [bit, ones] : nk::enumerate(numbers)) ones |= squares & (0 - u64_t {points >> bit & 1u});
    }

    /** Completes a board before it's stored or searched for. */
    static board_t weigh(board_t board) noexcept {
        board_metric itself;
        itself.reset(board);
        board.total = itself.shared_with(board);
        return board;
    }

    /** Looks the points up once per query, not once per candidate. */
    void reset(board_t const& board) noexcept {
        query = board, staged_count = 0, same = {}, same_piece = {}, same_state = {};
        for (auto const [kind, points] : nk::enumerate(points_.same_piece)) {
            u64_t const squares = squares_with(board.kind, kind);
            assign(same_piece, squares, points[0]);
            for (std::size_t const state : std::views::iota(0uz, 4uz))
                assign(same, squares & squares_with(board.state, state), points[state + 1]);
        }
        for (std::size_t const state : std::views::iota(0uz, 4uz))
            assign(same_state, board.occupied() & squares_with(board.state, state), points_.other_piece[state + 1]);
    }

    us::basic::metric_staging_t push(board_t const& board) noexcept {
        if (staged_count == staged.size()) return us::basic::metric_staging_t::refused_k;
        staged[staged_count++] = &board;
        return us::basic::metric_staging_t::staged_k;
    }

    void drain(std::span<f32_t> distances, f32_t) noexcept {
        for (auto [distance, board] : std::views::zip(distances, std::span {staged}.first(staged_count))) {
            int const shared = shared_with(*board);
            distance = 1 - static_cast<f32_t>(shared) / static_cast<f32_t>(query.total + board->total - shared);
        }
        staged_count = 0;
    }

    /** Compares all squares at once, counting those that score 1, 2, 4 and so on, up to 128. */
    std::uint16_t shared_with(board_t const& board) const noexcept {
        u64_t const other_side = query.theirs ^ board.theirs;
        u64_t const piece = ~((query.kind[0] ^ board.kind[0]) | (query.kind[1] ^ board.kind[1]) |
                              (query.kind[2] ^ board.kind[2]) | other_side);
        u64_t const state = ~((query.state[0] ^ board.state[0]) | (query.state[1] ^ board.state[1]) |
                              (query.occupied() ^ board.occupied()) | other_side);
        u64_t const near_king = (query.near_ours & board.near_ours) | (query.near_theirs & board.near_theirs);
        int shared = 0;
        for (std::size_t const bit : std::views::iota(0uz, 8uz)) {
            u64_t const scored = (same[bit] & piece & state) | (same_piece[bit] & piece & ~state) |
                                 (same_state[bit] & state & ~piece);
            shared += (std::popcount(scored) + std::popcount(scored & near_king) * (points_.near_king - 1)) << bit;
        }
        return static_cast<std::uint16_t>(shared);
    }
};

static_assert(us::basic::a_metric<board_metric<capture_threats_points_k>, board_t, f32_t>,
              "USearch compiles this metric into its graph of boards");

/** One way to pick the neighbors of every query, nearest first, with a row per query. */
struct ranking_t {
    std::string_view name;
    nk::matrix<nk::u32_t> rows;
    nk::matrix<nk::f32_t> distances {};
    double recall = 0;
};

double seconds_since(time_point_t start) noexcept {
    return std::chrono::duration<double>(steady_clock_t::now() - start).count();
}

enum class traversal_t { scan_k, walk_k };

/** A graph of all puzzles by one metric, and what the threads need to fill and search it. */
template <typename metric_type_>
struct searcher {

    /** What one thread reuses between searches, and the first failure it met. */
    struct worker_t {
        us::basic::traversal_context<u32_t, f32_t> context;
        metric_type_ metric;
        us::util::status_t status;

        void note(us::util::status_t latest) noexcept { status = failed(status) ? status : latest; }
    };

    dataset_t const& dataset;
    fu::pool_t& pool;
    st::vector<worker_t> workers {};

    /** Waiting threads yield, as the default waiter spins. */
    us::basic::ram_index<board_t, u32_t, u32_t, f32_t, fu::standard_yield_t> index {};

    void require_success(fu::status_t dispatched, std::string_view action) const noexcept(false) {
        require(dispatched, action);
        for (worker_t const& worker : workers) require(worker.status, action);
    }

    /** Inserts all puzzles, under their rows as the keys. */
    void build() noexcept(false) {
        require(index.reserve(dataset.puzzles.size()).status, "reserve the graph");
        require(workers.resize(pool.threads_count()), "allocate the workers");
        for (auto [thread, worker] : nk::enumerate(workers)) worker.context.random_generator = {thread};

        // Batches become visible in order, so small ones would leave threads waiting for each other
        constexpr std::size_t batch_k = 64;
        auto const insert = [&](std::size_t batch, fu::thread_in_domain_t at) noexcept {
            std::size_t const first = batch * batch_k, count = (std::min)(batch_k, dataset.puzzles.size() - first);
            std::array<board_t, batch_k> boards;
            std::array<u32_t, batch_k> keys;
            for (std::size_t const row : std::views::iota(0uz, count)) {
                boards[row] = metric_type_::weigh(board_of(dataset.puzzles[first + row]));
                keys[row] = static_cast<u32_t>(first + row);
            }
            worker_t& worker = workers[at.thread];
            auto const inserted = index.insert(std::span {boards}.first(count), std::span {keys}.first(count),
                                               worker.metric, {}, worker.context, {connectivity_k}, {expansion_k});
            worker.note(inserted.status);
        };
        require_success(pool.for_n_dynamic(fu::div_ceil(dataset.puzzles.size(), batch_k), insert), "build the graph");
    }

    /** Keeps the nearest puzzles that come from other games than the query. */
    [[nodiscard]] us::util::status_t keep_neighbors(worker_t const& worker, std::size_t query,
                                                    ranking_t& ranking) const noexcept {
        std::size_t count = 0;
        for (auto const& found : worker.context.results) {
            auto const [row, status] = index.key_of(found.node_id);
            if (failed(status)) return status;
            if (game_of(dataset.puzzles[row]) == game_of(dataset.queries[query])) continue;
            ranking.rows[query, count] = nk::u32_t {row};
            ranking.distances[query, count] = nk::f32_t {found.distance};
            if (++count == neighbors_k) return us::util::status_code_t::success_k;
        }
        return us::util::status_code_t::malformed_k;
    }

    ranking_t search(std::string_view name, traversal_t traversal, std::size_t expansion) noexcept(false) {
        std::size_t const queries = dataset.queries.size();
        ranking_t ranking {name, neighbor_rows<nk::u32_t>(queries), neighbor_rows<nk::f32_t>(queries)};
        auto const answer = [&](std::size_t query, fu::thread_in_domain_t at) noexcept {
            worker_t& worker = workers[at.thread];
            board_t const board = metric_type_::weigh(board_of(dataset.queries[query]));
            us::util::dummy_predicate_t any;
            worker.note(traversal == traversal_t::walk_k
                            ? index.search(board, {expansion}, worker.metric, worker.context).status
                            : index.scan(board, expansion, any, any, worker.metric, worker.context).status);
            worker.note(keep_neighbors(worker, query, ranking));
        };
        require_success(pool.for_n_dynamic(queries, answer), "find enough puzzles from other games");
        return ranking;
    }
};

/** Many puzzles are equally far, so any one as close as the last exact neighbor counts. */
double recall_of(ranking_t const& walked, ranking_t const& exact) noexcept {
    std::size_t found = 0;
    for (std::size_t const query : std::views::iota(0uz, exact.distances.extent(0))) {
        nk::f32_t const farthest = exact.distances[query, neighbors_k - 1];
        for (nk::f32_t const distance : walked.distances.row(query).as_vector()) found += distance <= farthest;
    }
    return static_cast<double>(found) / static_cast<double>(exact.distances.numel());
}

/** Links all puzzles into a graph by one metric, and walks it to the neighbors of every query. */
template <points_t const& points_>
ranking_t rank_by(std::string_view name, dataset_t const& dataset, std::size_t expansion,
                  fu::pool_t& pool) noexcept(false) {
    searcher<board_metric<points_>> searcher {dataset, pool};
    time_point_t start = steady_clock_t::now();
    searcher.build();
    std::println("{}:\n- Linked all puzzles in {:.1f} s", name, seconds_since(start));

    start = steady_clock_t::now();
    ranking_t walked = searcher.search(name, traversal_t::walk_k, expansion);
    std::println("- Walked the graph for all queries in {:.2f} s", seconds_since(start));

    start = steady_clock_t::now();
    walked.recall = recall_of(walked, searcher.search(name, traversal_t::scan_k, expansion));
    std::println("- Scanned all puzzles in {:.2f} s, to measure recall", seconds_since(start));
    return walked;
}

/** What makes two boards alike. */
enum class metric_t { piece_overlap_k, capture_threats_k };

metric_t parse_metric(sz::string_view_t name) noexcept(false) {
    if (name == "piece-overlap") return metric_t::piece_overlap_k;
    if (name == "capture-threats") return metric_t::capture_threats_k;
    throw std::invalid_argument("Expected piece-overlap or capture-threats as the metrics");
}

/** Chooses between graphs compiled for each metric, so that comparing boards never branches. */
ranking_t rank_by(metric_t metric, dataset_t const& dataset, std::size_t expansion, fu::pool_t& pool) noexcept(false) {
    switch (metric) {
    case metric_t::piece_overlap_k: return rank_by<piece_overlap_points_k>("piece overlap", dataset, expansion, pool);
    case metric_t::capture_threats_k:
        return rank_by<capture_threats_points_k>("capture threats", dataset, expansion, pool);
    }
    std::unreachable();
}

/** Draws puzzles from other games for every query. */
ranking_t rank_randomly(dataset_t const& dataset) noexcept(false) {
    ranking_t random {"random pairs", neighbor_rows<nk::u32_t>(dataset.queries.size())};
    std::mt19937 generator;
    std::uniform_int_distribution<u32_t> any_row(0, static_cast<u32_t>(dataset.puzzles.size() - 1));
    for (auto const [query, puzzle] : nk::enumerate(dataset.queries))
        for (nk::u32_t& row : random.rows.row(query).as_vector()) {
            do {
                row = nk::u32_t {any_row(generator)};
            } while (game_of(dataset.puzzles[static_cast<u32_t>(row)]) == game_of(puzzle));
        }
    return random;
}

struct estimate_t {
    double percent, error;
};

estimate_t estimate(nk::vector_view<nk::f64_t> shares) noexcept(false) {
    nk::f64_t sum, squares;
    require(nk::reduce_moments(shares.data(), shares.size(), sizeof(nk::f64_t), &sum, &squares), "sum the shares");
    double const count = static_cast<double>(shares.size()), mean = static_cast<double>(sum) / count;
    return {100 * mean, 100 * std::sqrt((static_cast<double>(squares) / count - mean * mean) / count)};
}

/** For every query, the share of its neighbors having a tactic in common with it. */
nk::vector<nk::f64_t> shared_tactics(dataset_t const& dataset, ranking_t const& ranking) noexcept(false) {
    auto [shares, status] = nk::vector<nk::f64_t>::zeros(dataset.queries.size());
    require(status, "allocate the shares");
    for (auto const [query, puzzle] : nk::enumerate(dataset.queries)) {
        int found = 0;
        for (nk::u32_t const row : ranking.rows.row(query).as_vector())
            found += (dataset.puzzles[static_cast<u32_t>(row)].tactics & puzzle.tactics) != 0;
        shares[query] = nk::f64_t {static_cast<double>(found) / neighbors_k};
    }
    return std::move(shares);
}

/** Prints how often neighbors share a tactic, and the gain over the first metric. */
void print_scores(dataset_t const& dataset, std::span<ranking_t const> rankings) noexcept(false) {
    std::println("\n{:<22} {:>13} {:>16} {:>10}", "10 nearest", "Same tactic", "Over baseline", "Recall@10");
    nk::vector<nk::f64_t> const baseline = shared_tactics(dataset, rankings.front());
    auto const print_score = [&](ranking_t const& ranking) noexcept(false) {
        nk::vector<nk::f64_t> shares = shared_tactics(dataset, ranking);
        estimate_t const share = estimate(shares.view());
        for (auto&& [query, value] : nk::enumerate(shares)) value = value - baseline[query];
        estimate_t const gain = estimate(shares.view());
        std::println("{:<22} {:6.1f}% ± {:.1f} {:+10.1f} ± {:.1f} {:9.1f}%", ranking.name, share.percent, share.error,
                     gain.percent, gain.error, 100 * ranking.recall);
    };
    print_score(rank_randomly(dataset));
    for (ranking_t const& ranking : rankings) print_score(ranking);
}

/** Our pieces and those of the opponent, by the lower 4 bits of a square. */
constexpr std::array<std::string_view, 15> symbols_k = {"·", "♙", "♘", "♗", "♖", "♕", "♔", "·",
                                                        "·", "♟", "♞", "♝", "♜", "♛", "♚"};

/** Prints a query next to its nearest puzzle, the first pair sharing a tactic. */
void print_example(dataset_t const& dataset, ranking_t const& last) noexcept(false) {
    auto const nearest_to = [&](std::size_t query) noexcept -> puzzle_t const& {
        return dataset.puzzles[static_cast<u32_t>(nk::u32_t {last.rows[query, 0]})];
    };
    std::size_t row = 0;
    while (row + 1 != dataset.queries.size() && !(nearest_to(row).tactics & dataset.queries[row].tactics)) ++row;
    puzzle_t const &query = dataset.queries[row], &match = nearest_to(row);
    std::println("\nThe first query sharing a tactic with its nearest puzzle by {}.", last.name);
    std::println("White is to move, up the board:\n\n    {:<22}Nearest", "Query");
    std::array<board_t, 2> const boards = {board_of(query), board_of(match)};
    for (std::size_t const rank : std::views::iota(0uz, 8uz) | std::views::reverse) {
        for (board_t const& board : boards) {
            std::print("  {}", rank + 1);
            for (std::size_t const file : std::views::iota(0uz, 8uz))
                std::print(" {}", symbols_k[board.piece_at(rank * 8 + file)]);
            std::print("   ");
        }
        std::println();
    }
    std::println("    a b c d e f g h       a b c d e f g h\n");
    for (auto const [puzzle, board] : std::views::zip(std::array {query, match}, boards)) {
        columns_t const columns = columns_of(puzzle.line);
        std::print("  https://lichess.org/training/{}: {}\n  Hanging:", std::string_view {columns.id},
                   std::string_view {columns.themes});
        for (u64_t hanging = board.occupied() & board.state[0] & board.state[1]; hanging; hanging &= hanging - 1) {
            std::size_t const index = static_cast<std::size_t>(std::countr_zero(hanging));
            std::print(" {}{}{}", symbols_k[board.piece_at(index)], "abcdefgh"[index % 8], index / 8 + 1);
        }
        std::println();
    }
}

cxxopts::Options describe_options() noexcept(false) {
    cxxopts::Options options("chess", "Find chess puzzles that need the same tactic");
    auto const text = [](char const* fallback) noexcept(false) {
        return cxxopts::value<std::string>()->default_value(fallback);
    };
    auto const number = [](char const* fallback) noexcept(false) {
        return cxxopts::value<std::size_t>()->default_value(fallback);
    };
    options.add_options()                                                                                            //
        ("puzzles", "CSV file with Lichess puzzles", text("lichess_db_puzzle.csv"))                                  //
        ("count", "Puzzles to index", number("1000000"))                                                             //
        ("queries", "Held-out puzzles to search for, following the indexed ones", number("2000"))                    //
        ("metric", "Metrics, baseline first: piece-overlap, capture-threats", text("piece-overlap,capture-threats")) //
        ("expansion", "Puzzles a search keeps in sight per query", number("512"))                                    //
        ("threads", "CPU threads, or 0 for all cores", number("0"))                                                  //
        ("help", "Print this help");
    return options;
}

int main(int argc, char** argv) try {
    cxxopts::Options options = describe_options();
    cxxopts::ParseResult const arguments = options.parse(argc, argv);
    if (arguments.count("help")) {
        std::println("{}", options.help());
        return EXIT_SUCCESS;
    }
    std::size_t const count = arguments["count"].as<std::size_t>(), queries = arguments["queries"].as<std::size_t>();
    std::size_t const expansion = arguments["expansion"].as<std::size_t>();
    if (expansion < neighbors_k || expansion > count)
        throw std::invalid_argument(std::format("--expansion must be at least {}, and at most --count", neighbors_k));
    if (!queries) throw std::invalid_argument("Expected at least one query");
    st::vector<metric_t> metrics;
    sz::string_view_t const names = arguments["metric"].as<std::string>();
    for (sz::string_view_t const name : sz::split(names, ","))
        require(metrics.push_back(parse_metric(name)), "keep a metric");

    fs::path const path = arguments["puzzles"].as<std::string>();
    auto const [file, status] = us::util::mapped_file_t::read(path.string());
    if (failed(status)) throw std::invalid_argument(std::format("Can't open {}", path.string()));

    fu::topology_t topology;
    require(topology.harvest(), "detect the cores");
    fu::pool_t pool;
    std::size_t const threads = arguments["threads"].as<std::size_t>();
    require(pool.spawn(topology, threads ? threads : topology.logical_cores_count(), fu::caller_inclusive_k),
            "start the threads");
    st::vector<puzzle_t> const puzzles = load_puzzles(text_of(file.view()), count, queries);
    dataset_t const dataset {std::span {puzzles}.first(count), std::span {puzzles}.last(queries)};
    std::println("Searching {} puzzles for {} held-out ones", dataset.puzzles.size(), dataset.queries.size());

    st::vector<ranking_t> rankings;
    for (metric_t const metric : metrics)
        require(rankings.push_back(rank_by(metric, dataset, expansion, pool)), "keep the ranking");
    print_scores(dataset, rankings);
    print_example(dataset, rankings[rankings.size() - 1]);
    return EXIT_SUCCESS;
}
catch (std::exception const& error) {
    std::println(stderr, "{}", error.what());
    return EXIT_FAILURE;
}
