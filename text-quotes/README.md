# Half-Remembered Comments

You read a great comment on Hacker News last year, and now you remember half of it, misspelled.
Type what you have, and this finds the original by comparing the raw text, without running a neural network.
It works for any collection of short texts, such as chats, tickets or your own notes.

Here is a made-up comment, planted among real ones and found from a sloppy memory of it.
Notice that a misspelled word and a missing half of the sentence don't hide it, while the runner-up matches far less of the query.

```text
Please enter a search query: replaced our mesage queue with one postgres table, nobody was paged since
- 44% match: We replaced the message queue with a single Postgres table two years ago, and nobody has been paged about it since.
```

In a terminal, the parts that match are green.

## How It Works

Vector search needs two things: something to store, and a distance between any two of them.
Usually those are lists of numbers from a neural network, and the angle between them.
Here the stored thing is the text itself.

The distance slides a short window along your query, then a slightly longer one, and counts how many of those snippets a comment lacks.
A typo breaks only the few windows that cover it, and the case of the letters doesn't matter.
The rest of a long comment doesn't count against it, as you never claimed to quote all of it.

Comparing a query with every comment works, but takes longer with each new one.
USearch instead links every comment to similar ones, and walks that graph from neighbor to neighbor, comparing only a small part of the collection.
In USearch v3 the index takes the strings as they are:

```python
index = SequenceIndex.init_ram(SequenceMetric.UTF8_CONTAINMENT)
index.insert(np.arange(len(texts)), texts, expansion_factor=1024)
matches = index.search(["its getting alot more marketing heavy latly"], 3, expansion_factor=1024)
```

The `expansion_factor` is how many candidates a walk keeps in sight.
Raising it makes a walk slower, but damaged quotes need it, as they aren't truly close to anything.

StringZilla then finds all windows of the query in each result in one pass, and Rich colors them.
PyArrow holds the comments in one buffer that USearch reads without creating Python strings.

There is also a second way to compare, `--pieces tokens`, using a vocabulary trained on a lot of English.
It splits texts into the word pieces of BERT, an early language model, and marks them in a short row of bits per comment.
The Jaccard distance then divides the bits two texts don't share by all the bits either has.

The third way, `--pieces words`, ranks comments the way search servers do, by a formula called BM25.
Sharing a rare word with a comment counts for much more than sharing "the", and long comments need to share more.
Packages like `rank_bm25` count the words of every comment first, and keep those counts in Python dictionaries.
StringZilla v6 instead reads all the raw text once per query, looking for all of its words in the same pass:

```python
words = quote.rsplit(" ", keepseparator=True, skip_empty=True)
engine = sz.SubstringsEngine(words)
engine.bm25_scores(folded, weights, scores, average_document_length=average_length)
```

`rsplit` copies the words into one `sz.Strings`, which the engine takes as it is, so none of them becomes a Python string.
To weigh the words, all uses in the comments are counted once through `rsplit_iter`, which yields views and copies no text.
Each word keeps the space in front of it, which makes it match only where another one starts, so "paged" doesn't match "unpaged", but still matches "pagedown".

## Results

The score damages known comments in five ways, and counts how often the original ranks first.
"Walk" follows the graph, and "Scan" compares the query with every comment.

Windows were searched on the CPU and on the GPU through Metal, and the others on the CPU alone.
Words have no graph to walk:

| Damage                       | Windows, Walk | On Metal | Windows, Scan | Tokens, Walk | Tokens, Scan | Words, Walk | Words, Scan |
| :--------------------------- | ------------: | -------: | ------------: | -----------: | -----------: | ----------: | ----------: |
| 30% of the words replaced    |         99.1% |    98.9% |         99.8% |        87.3% |        99.7% |           … |      100.0% |
| 60% of the words replaced    |         59.0% |    59.1% |         64.8% |        59.5% |        72.9% |           … |       99.5% |
| Half of the words misspelled |        100.0% |    99.9% |        100.0% |       100.0% |       100.0% |           … |       99.9% |
| Only 6 words quoted          |         96.2% |    95.9% |        100.0% |        26.3% |        26.6% |           … |       97.5% |
| All words misspelled         |         99.1% |    98.7% |         99.9% |        89.3% |        89.7% |           … |       69.9% |

> 1,000 quotes per row among 87,523 comments, with 1,024 candidates per walk and 2,048 token bits per comment.

- __Short quotes need windows.__
  Jaccard distance punishes a comment for every word you left out, so tokens miss most short quotes, even with a full scan.
- __Heavy rewording needs words.__
  One rare word that you got right is often enough for BM25, while windows and tokens lose the comment among many similar ones.
- __Typos need windows.__
  Whole words must start the same, so BM25 fails once every word is misspelled, but most windows between the typos survive.
- __Paraphrases are out of reach.__
  Both compare spelling and not meaning, so "car" never finds "automobile".
- __Every window counts the same.__
  A rare name says more about a comment than "the best", but the built-in metrics of USearch can't weigh them differently, as BM25 does.

Comparing text costs more than comparing bits, and a graph doesn't always pay off at this size:

| Search        | Hardware      | Time per query |
| :------------ | :------------ | -------------: |
| Windows, walk | 4 CPU threads |          21 ms |
| Windows, walk | Metal         |         2.5 ms |
| Tokens, walk  | 4 CPU threads |         1.2 ms |
| Tokens, scan  | 4 CPU threads |         0.2 ms |
| Words, scan   | 4 CPU threads |          17 ms |

> Rough timings from batches of queries on a busy Apple M5 Pro.

Words need no graph, only a count of their uses, which takes about a second.
On one thread, StringZilla ranks the same comments about 5 times faster than `rank_bm25`, and more threads rank more quotes at once.

A full scan over the token bits is both faster and more accurate than walking their graph.
Metal makes comparing windows much faster, and finds the original about as often as the CPU.

## Running It

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/), and a C++23 compiler, as USearch and StringZilla build from source on the first run.
Building takes a minute or two.

The comments come from the [Hacker News posts by Fast Flash](https://huggingface.co/datasets/fast-flash/fast-flash-hackernews-posts), under the Apache 2.0 license.
The whole file takes 15 GB, and its first 80 MB are enough, as the script reads only the first 100,000 rows:

```sh
curl -L -r 0-79999999 -o posts.csv https://huggingface.co/datasets/fast-flash/fast-flash-hackernews-posts/resolve/main/posts.csv
```

Then ask away, or reproduce the table, a column per value of `--pieces` and `--traversal`:

```sh
uv run quotes.py
uv run quotes.py --task score --pieces windows --traversal walk
uv run quotes.py --task score --pieces windows --traversal scan
uv run quotes.py --task score --pieces tokens --traversal walk
uv run quotes.py --task score --pieces tokens --traversal scan
uv run quotes.py --task score --pieces words
```

Both traversals search the same index, so a scan tells what a walk misses.
`--threads` limits the CPU cores they use.

An Apple GPU also compares windows, and walks a graph of tokens, once USearch is built with its Metal kernels:

```sh
uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all quotes.py --devices metal:0
```

## In a Browser

The same search also runs inside a web page, where no quote ever leaves your machine.
USearch and StringZilla are compiled to WebAssembly, and `quotes.js` reads the first 10,000 rows of the same `posts.csv`.

You need CMake 4.3 or newer, Ninja, and [Emscripten](https://emscripten.org/docs/getting_started/downloads.html):

```sh
emcmake cmake -B build_release -G Ninja
cmake --build build_release --target quotes
python3 -m http.server --bind 127.0.0.1 --directory build_release
```

Then open [localhost:8000](http://127.0.0.1:8000), and type once the comments are indexed.

This folder belongs to the [Abusing Vector Search](https://ashvardanian.com/posts/abusing-vector-search/) article, built on [USearch](https://www.unum.cloud/engines/usearch).
