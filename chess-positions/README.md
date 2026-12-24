# Same Trap Twice

Abusing Vector Search for falling for the same chess trap twice.
For every test position, it looks for puzzles from other games that need the same tactic, without a chess engine.

Look at the knight on e4: in both games it takes on f6 with check, opens the diagonal for the queen on c2, and mate follows on h7.
Capitals are to move, up the board:

```text
    Query                 Nearest
  8 . . r q . r k .     8 . . r q . r k .
  7 p b . . b p p .     7 p b . . b p p .
  6 . p . . p n . p     6 . p . . . n . p
  5 . . p . . . N .     5 . P p . n . N .
  4 . . . n N . . P     4 . . . p N . . P
  3 P P . . P P . .     3 P . . . P . . .
  2 . B Q P . . P .     2 . B Q P . P P .
  1 . . K R . B . R     1 R . . . K B . R
    a b c d e f g h       a b c d e f g h
```

Lichess labels both, the [first](https://lichess.org/training/9y5Ie) and the [second](https://lichess.org/training/9d5mh), as "clearance" and "kingside attack".

## How It Works

A position becomes a row of yes-or-no answers, each stored as one bit: is there a white pawn on a1, a white pawn on b1, and so on.
With 12 kinds of pieces and 64 squares, that is 768 bits, or 96 bytes.
Boards are turned so that the side to move plays up, which makes a position and its color-flipped twin the same row.

The distance between two boards is the Jaccard distance: of all the bits set on either board, the share that isn't set on both.
Identical boards are at 0, and boards with nothing in common are at 1.
The demo tries it on two sets of bits:

- __Piece overlap__ marks the squares where pieces stand.
- __Attack overlap__ marks the squares that pieces attack or defend, so a bishop counts for its whole open diagonal.

[USearch](https://www.unum.cloud/engines/usearch) stores the bits as they are and links similar boards into a graph.
A search then walks from board to board towards the query, and meets only a small part of them.
The same index can also scan every board, which gives the exact answer to compare with:

```python
index = DenseIndex.init_ram(dimensions=768, metric=DenseMetric.JACCARD, quantization=Scalar.U1X8, connectivity=32)
index.on(executor).insert(keys, boards, dtype=Scalar.U1X8)  # A NumKong tensor of `uint1`
index.on(executor).search(queries, 512, dtype=Scalar.U1X8, traversal=Traversal.SCAN)
```

The bits live in two [NumKong](https://github.com/ashvardanian/NumKong) tensors, one for the pieces and one for the attacks.
[Numba](https://numba.pydata.org) compiles the loop that fills them.
USearch takes those tensors directly, so nothing is packed or converted on the way.

Once the text is read, that loop never looks at one square at a time.
A set of 64 squares fits one integer, a [bitboard](https://www.chessprogramming.org/Bitboards), so one shift moves all pieces of a kind at once:

- Pawns take with [two shifts](https://www.chessprogramming.org/Pawn_Attacks_(Bitboards)), and all knights jump with [a few more](https://www.chessprogramming.org/Knight_Pattern).
- Rooks, bishops and queens slide by 1, 2 and then 4 squares, so [three doublings](https://www.chessprogramming.org/Kogge-Stone_Algorithm) reach any distance and stop at the first piece.
- Turning the board [reverses the 8 bytes](https://www.chessprogramming.org/Flipping_Mirroring_and_Rotating) of each integer, as every rank is one byte.

The loop also plays the first move of every puzzle, as Lichess stores the position before the opponent's mistake.
[Hacker's Delight](https://www.hackersdelight.org) explains many more tricks like these.

## Results

Lichess labels every puzzle with themes, which the search never sees.
A neighbor counts if it shares a tactical theme with the query, such as a fork or a pin, while themes about length, phase or outcome are ignored.
These are the 10 nearest of 1,000,000 puzzles for 2,000 others, leaving out puzzles from the same game:

| Neighbors picked by        | Shared tactic | Error | Recall@10 | Search time |
| :------------------------- | ------------: | ----: | --------: | ----------: |
| Random pairs               |          8.1% |  0.2% |         … |           … |
| Piece overlap, exact scan  |         26.1% |  0.6% |    100.0% |      0.95 s |
| Piece overlap, graph walk  |         26.0% |  0.6% |     99.3% |      0.55 s |
| Attack overlap, exact scan |         30.4% |  0.6% |    100.0% |      0.93 s |
| Attack overlap, graph walk |         30.4% |  0.6% |     99.5% |      0.48 s |

> The error is one standard error over the queries, and recall is the share of neighbors as close as the exact ones.
> Search time covers all queries, with 512 candidates for each, on 4 threads of an Apple M5 Pro.

What pieces attack says more about a tactic than where they stand.
Both are far better than chance, and still most neighbors need a different tactic, so read the results as suggestions.

The graph answers faster than the scan and picks neighbors that are just as useful.
Building it takes a minute or two, though, so for a few thousand queries the exact scan finishes first.

A few things don't work:

- Built-in metrics treat all bits alike, so losing a queen costs as much as losing a pawn, and a piece one square away is as wrong as a missing one.
- A theme is a broad label, so two puzzles can both be forks and still look nothing alike.

## Running It

You need [uv](https://docs.astral.sh/uv/), CMake 4.3 and a C++23 compiler, as the libraries build from source in a few minutes.
Download the [Lichess puzzles](https://database.lichess.org/#puzzles), 300 MB packed and 1.2 GB unpacked:

```sh
curl -O https://database.lichess.org/lichess_db_puzzle.csv.zst
zstd -d lichess_db_puzzle.csv.zst
```

Then compare both sets of bits on a million puzzles, or only one of them on fewer:

```sh
uv run chess.py
uv run chess.py --metric attack-overlap --count 200000
```

Add `--expansion 128` to keep fewer candidates in sight, which is faster but misses more of the nearest puzzles.

The puzzles are in the public domain, released by Lichess under [Creative Commons CC0](https://creativecommons.org/publicdomain/zero/1.0/).

## In C++

What makes two chess positions alike?
In Python you pick the closest answer from a list, and all 768 bits count the same:

```python
index = DenseIndex.init_ram(dimensions=768, metric=DenseMetric.JACCARD, quantization=Scalar.U1X8, connectivity=32)
```

In C++ you write the answer.
USearch compiles any type of yours into its graph, and asks your metric which boards to link and where to walk:

```cpp
us::basic::ram_index<board_t, u32_t, u32_t, f32_t> index;
index.insert(boards, keys, metric, {}, context, {connectivity_k}, {expansion_k});
index.search(board, {expansion}, metric, context);
```

Our C++23 metric compares two boards square by square.
A square scores points for what is the same on both, and the distance is the share of all points that the boards don't have in common.
Stronger pieces score more, and those about to be captured score the most:

| Same piece on a square | In different states | Both alone | Both defended | Both attacked | Both hanging |
| :--------------------- | ------------------: | ---------: | ------------: | ------------: | -----------: |
| Pawn                   |                  16 |         28 |            22 |            44 |           96 |
| Knight or bishop       |                  28 |         40 |            34 |            68 |          132 |
| Rook                   |                  36 |         48 |            42 |            84 |          156 |
| Queen                  |                  48 |         60 |            54 |           108 |          192 |
| King                   |                  32 |         44 |            38 |             … |          144 |
| Other piece            |                   0 |         12 |             6 |            12 |           48 |

> The other piece is of the same side, and a king in check counts as hanging.

- __Alone__: no piece of either side reaches it.
- __Defended__: only its own side reaches it.
- __Attacked__: the opponent reaches it, but wins nothing by capturing it.
- __Hanging__: capturing it wins material, even if both sides then [recapture](https://www.chessprogramming.org/Static_Exchange_Evaluation), cheapest piece first.

An empty square scores 12 if both sides reach it on both boards, and 6 if only the same side does.
Squares within two steps of the same king on both boards count twice.
We call this metric __capture threats__.

A board is stored as bitboards, with one bit per square, so one XOR compares all 64 squares.
One mask then tells where both boards have the same piece, another where the states match, and a third what is near the same king.
The points of the query are split too, with one bitboard per binary digit, so adding them up only takes counting bits:

```cpp
for (std::size_t const bit : std::views::iota(0uz, 8uz)) {
    u64_t const scored = (same[bit] & piece & state) | (same_piece[bit] & piece & ~state) |
                         (same_state[bit] & state & ~piece);
    shared += (std::popcount(scored) + std::popcount(scored & near_king) * (points_.near_king - 1)) << bit;
}
```

With another table, the same code gives 1 point for the same piece on the same square.
That is the __piece overlap__ of the Python version.

Chessboards are a discrete surface without gradients, where one move can change everything.
A search moves to whichever neighbor is closer to the query, so the metric has to bring a slope of its own, with many small differences and few ties:

| Seen from a query           | Piece overlap | Capture threats |
| :-------------------------- | ------------: | --------------: |
| Distances to 100,000 boards |           193 |          56,230 |
| 10th nearest ties with 11th |         61.6% |            0.6% |
| Median after 1 random move  |          0.11 |            0.24 |
| Median after 4 random moves |          0.33 |            0.57 |
| Median after 8 random moves |          0.50 |            0.71 |
| Median of all boards        |          0.91 |            0.94 |

> Moves of both sides count, and the same side stays up the board.

On the same 1,000,000 puzzles and 2,000 queries as above, walking the graph:

| Neighbors picked by | Shared tactic | Error | Recall@10 | Graph search | Exact scan |
| :------------------ | ------------: | ----: | --------: | -----------: | ---------: |
| Random pairs        |          8.1% |  0.2% |         … |            … |          … |
| Piece overlap       |         26.0% |  0.6% |     99.4% |       0.37 s |      3.6 s |
| Capture threats     |         33.8% |  0.7% |     98.9% |       0.52 s |      5.6 s |

> On 4 threads of an Apple M5 Pro, where linking the graph took about 2 minutes per metric.

Compared query by query, capture threats gains 7.8 points, with an error of 0.5.
The points were picked on other puzzles.

If you write a metric of your own, watch for these:

- __Keep it smooth__, as above, symmetric, and zero only for equal values.
  The triangle inequality is proven for ours without the doubling near kings, and with it, none of 3 million triples of puzzles broke it.
- __Prepare the query once, and quickly.__
  USearch calls `reset` with a query, `push` with up to 64 candidates, and `drain` for all their distances, so look the points up in `reset`.
  Linking the graph also calls it for every neighbor it considers, so ours goes through pieces and states, not through squares.
- __Point, don't copy.__
  Candidates stay in place until `drain` returns.
- __Compare many squares at once.__
  Bitboards need no loop over squares and no branches, and fit a board into 72 bytes, where a byte per square and its king zone took 130.
- __Give every thread its own__, as a metric remembers its query and candidates.
- __Measure recall__ against a scan by the same metric.
  A graph that suits one metric may lose neighbors by another, and a wider walk brings them back.

Built-in metrics remain the faster choice for scanning plain bits, as USearch compares many queries with many boards at once.

The program compiles with GCC 15, Clang 22 and Apple Clang, while Windows is untested:

```sh
cmake -B build_release && cmake --build build_release --target chess
build_release/chess --count 200000
build_release/chess --count 200000 --metric capture-threats
```

Read [the article](https://ashvardanian.com/posts/abusing-vector-search/) for the idea behind these demos, and see [USearch](https://www.unum.cloud/engines/usearch) for the engine.
