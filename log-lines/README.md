# The Odd Log Line

Pipe in a server log, and see which lines say the same thing, and which one is unlike anything before it.
It is abusing vector search for finding the one log line that matters, with no rules per system and no model to train.

Here are six made-up lines, where only the failing disk deserves your attention:

```text
08:14:02 web1 GET /cart/8841 took 12 ms
08:14:09 web1 accepted password for user alice from 192.0.2.17 port 50122 over ssh2
08:14:11 web1 GET /cart/1207 took 9 ms
08:15:02 web1 accepted password for user bob from 198.51.100.3 port 41200 over ssh2
08:15:31 web1 disk sda1 remounted read-only after 3 write errors
08:15:32 web1 GET /cart/5530 took 2114 ms
```

With `--skip-fields 2` hiding the time and the host, the last line of the output names it, and both logins share a group despite the different users:

```text
line 1 is new, 100% unlike the closest one before: GET /cart/8841 took 12 ms
line 2 is new, 92% unlike the closest one before: accepted password for user alice from 192.0.2.17 port 50122 over ssh2
line 5 is new, 90% unlike the closest one before: disk sda1 remounted read-only after 3 write errors

Most frequent of 3 groups:
       3x GET /cart/8841 took 12 ms
       2x accepted password for user alice from 192.0.2.17 port 50122 over ssh2
       1x disk sda1 remounted read-only after 3 write errors

Never repeated, strangest first:
     90% line 5: disk sda1 remounted read-only after 3 write errors
```

## How It Works

- __The vector__ of a line is 1,024 bits.
  Every word sets one of them, picked by its hash, and all words with digits count as the same word, which hides numbers, addresses and most identifiers.
- __The distance__ is Jaccard: of all the words in two lines, the share that only one of them has.
- __The index__ is a [USearch](https://github.com/unum-cloud/USearch) graph, which finds the closest earlier line without comparing to all of them.

[StringZilla](https://github.com/ashvardanian/StringZilla) masks all lines that have arrived in one pass over their text, then splits and hashes their words together.
Each masked line that was never seen then searches the index before it is inserted, so the log is read once, in order, and `tail -f` works too:

```python
encoded = self.memory.encode(sz.Strings(lines[int(line)] for line in unseen))
for row, line in enumerate(unseen):
    group, distance = self.memory.closest(encoded[row : row + 1])
    if distance > self.threshold:
        group = self.groups
        self.groups += 1
    if distance > 0:
        self.memory.insert(encoded[row : row + 1], group)
    self.seen[hashes[line]] = group
```

The number of the group is the key, and many lines may share a key, so the closest match answers with a group right away.
Exact repeats take their group from a dictionary, so the index only sees the variety of a log rather than its length.

Three more methods show what each choice is worth:

- `--traversal scan` compares the same bits to every stored line, so it never misses the closest one.
  [NumKong](https://github.com/ashvardanian/NumKong) counts the shared bits.
- `--features minhashes --traversal scan` takes all runs of 5 and 8 bytes instead of words.
  StringZilla shrinks them to 512 MinHashes, bytes that agree about as often as the two sets of runs overlap, and NumKong counts the ones that differ.
- `--features windows` gives USearch the text itself, and ranks earlier lines by the share of the new line's runs that they lack.

## Results

[LogHub](https://github.com/logpai/loghub) has samples from 16 systems, with every line labeled by the template that printed it.
I picked the words and the thresholds on half of the systems, and the table below comes from the other half, on an Apple M5 Pro.

- __Accuracy__ is the share of lines whose group holds all lines of one template and nothing else, averaged over systems.
- __Rare caught__ counts the templates printed only a few times whose first line was reported as new.
- __False alarms__ are lines reported as new after their template was already seen, per 1,000 lines.

| Lines are grouped if they are … | Accuracy |  Rare caught | False alarms | Lines per second |
| :------------------------------ | -------: | -----------: | -----------: | ---------------: |
| Equal with digits masked        |    53.1% |   298 of 298 |         86.8 |        6,314,022 |
| Equal with words masked         |    66.0% |   297 of 298 |         38.6 |        7,706,044 |
| Close by words, on a walk       |    72.7% |   287 of 298 |      __3.5__ |          421,643 |
| Close by words, in a scan       |    72.7% |   287 of 298 |      __3.5__ |        2,491,954 |
| Close by MinHashes, in a scan   |    66.0% |   297 of 298 |         38.5 |        2,125,457 |
| Close by byte runs, on a walk   |    62.5% |   293 of 298 |         38.1 |          123,204 |
| Grouped by Drain in Loki ¹      |    59.1% |   222 of 298 |          5.3 |        2,087,853 |
| Grouped by tuned Drain ²        |    84.0% |            … |            … |                … |

> ¹ The Go package in [Grafana Loki](https://github.com/grafana/loki) v3.7.11 with its defaults: a depth of 30, a similarity of 0.3 and up to 300 groups.
> It skips lines of fewer than 4 tokens, 1,664 of these 16,000, which count as groups of their own that are never reported.
>
> ² [Published by its authors](https://github.com/logpai/logparser/blob/main/logparser/Drain/README.md), not rerun here, with expressions and thresholds tuned for each system.

- __Search silences false alarms.__
  It raises 11 times fewer than masking the same words, but misses a few rare templates that were a word or two away from a common one.
- __A tuned parser groups better.__
  Drain wins on average with settings for each system, and on some systems even the masks beat the index.
  On the systems I tuned for, the index leads, but that is where its threshold was picked.
- __An untuned parser is fast, but groups worse.__
  Drain as Loki runs it outpaces the graph, though not the exact scan, and wins on OpenSSH and OpenStack.
  On average it trails the index, misses more rare templates and raises more false alarms.
- __Byte runs add nothing.__
  Both methods over them do best when they accept little more than equal lines.
- __Short lines split.__
  One changed word is a large share of a short line, so only longer ones forgive it.
- __A graph is more than most logs need.__
  Logs repeat themselves so much that few distinct lines are left to compare, and the exact scan is faster.
  The graph only pays off once a log has tens of thousands of distinct lines, and then it may miss the closest one.

Only the search goes line by line, as each new line must be remembered before the next.
That leaves no batch to share between threads or to send to a GPU, so there are no flags for them.

## Running It

You need [uv](https://docs.astral.sh/uv/), CMake 4.3 and a C++23 compiler, as the libraries build from source in a few minutes.
Pipe in any text log, skipping the columns that differ in every line:

```sh
cd log-lines
uv run logs.py --skip-fields 3 < /var/log/auth.log
```

To repeat the scores, download 6 MB of labeled samples, which are free for research or academic work only:

```sh
mkdir -p ~/Data/loghub-2k
for system in Android Apache BGL HDFS HPC Hadoop HealthApp Linux Mac OpenSSH OpenStack Proxifier Spark \
    Thunderbird Windows Zookeeper; do
    curl -fL --output-dir ~/Data/loghub-2k -O \
        "https://raw.githubusercontent.com/logpai/loghub/master/$system/${system}_2k.log_structured.csv"
done
uv run logs.py --labels ~/Data/loghub-2k
```

## In Go and Kubernetes

The Go version groups lines like the Python one, and also runs as a `kubectl` plugin.
It only compares words, and takes the same `--traversal walk` or `scan`.
It follows all pods that match a selector at once, with one goroutine reading each container and a single one owning the index:

```sh
kubectl oddlogs --selector app=web --namespace shop --since 1h
```

All pods share the groups, as replicas print the same lines, so a line is only shown if no pod has printed one like it:

```text
web-1 line 1 is new, 100% unlike the closest one before: GET /cart/0 took 0 ms
web-2 line 1001 is new, 100% unlike the closest one before: disk sda1 remounted read-only
```

Interrupt it for the summary.
Pods are listed once, so restart it to follow those created later.

Go can't compile the C++ engine, so CMake builds it once, in a few minutes, together with the other two libraries:

```sh
go mod download
build="$HOME/.cache/log-lines"
cmake -S "$(go list -m -f '{{.Dir}}' github.com/unum-cloud/usearch)" -B "$build" -D CMAKE_BUILD_TYPE=Release \
    -D USEARCH_DENSE_DTYPES=u1x8
cmake --build "$build" --target usearch_static numkong_static stringzilla_static --parallel
export CGO_LDFLAGS="-L$build"
export CGO_CFLAGS="-O2 -I$build/_deps/stringzilla-src/c -I$build/_deps/stringzilla-src/include"
go build -o ~/.local/bin/kubectl-oddlogs .
```

The `CGO_CFLAGS` line points Go at StringZilla's C headers, which its Go module doesn't include.
Any folder on your `PATH` will do for the binary.
Files and the standard input work as well, as in `kubectl-oddlogs --skip-fields 3 /var/log/auth.log`.

Read [the article](https://ashvardanian.com/posts/abusing-vector-search/) for more abuses, and [the USearch page](https://www.unum.cloud/engines/usearch) for the engine.
