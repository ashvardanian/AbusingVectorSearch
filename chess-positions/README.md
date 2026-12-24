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

- __Jaccard__ marks the squares where pieces stand.
- __Attacks__ marks the squares that pieces attack or defend, so a bishop counts for its whole open diagonal.

[USearch](https://www.unum.cloud/engines/usearch) stores the bits as they are and links similar boards into a graph.
A search then walks from board to board towards the query, and meets only a small part of them.
The same index can also scan every board, which gives the exact answer to compare with:

```python
index = DenseIndex.init_ram(dimensions=768, metric=DenseMetric.JACCARD, quantization=Scalar.U1X8, connectivity=32)
index.on(executor).insert(keys, boards, dtype=Scalar.U1X8)  # A NumKong tensor of `uint1`
index.on(executor).search(queries, 128, dtype=Scalar.U1X8, traversal=Traversal.SCAN)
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

| Neighbors picked by  | Shared tactic | Error | Recall@10 | Search time |
| :------------------- | ------------: | ----: | --------: | ----------: |
| Random pairs         |          8.0% |  0.2% |         … |           … |
| Jaccard, exact scan  |         26.1% |  0.6% |    100.0% |      1.02 s |
| Jaccard, graph       |         25.9% |  0.6% |     95.9% |      0.29 s |
| Attacks, exact scan  |         30.4% |  0.6% |    100.0% |      0.97 s |
| Attacks, graph       |         30.4% |  0.6% |     96.4% |      0.31 s |

> The error is one standard error over the queries, and recall is the share of neighbors as close as the exact ones.
> Search time covers all queries, on 4 threads of a busy Apple M5 Pro.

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
uv run chess.py --metric attacks --count 200000
```

The puzzles are in the public domain, released by Lichess under [Creative Commons CC0](https://creativecommons.org/publicdomain/zero/1.0/).

Read [the article](https://ashvardanian.com/posts/abusing-vector-search/) for the idea behind these demos, and see [USearch](https://www.unum.cloud/engines/usearch) for the engine.
