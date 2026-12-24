// Log-lines groups the lines of a server log that say the same thing, and reports the ones unlike
// anything before them.
//
// Any word with a digit counts as the same word, and every word sets one of 1024 bits. USearch
// finds the closest earlier line by the Jaccard distance, or NumKong compares all of them with
// --traversal scan. A close line lends its group, and a distant one means that the new line is odd.
// Repeated lines are looked up in a map, so memory grows with the variety of a log.
//
//	kubectl-oddlogs --skip-fields 3 < /var/log/auth.log
//	kubectl-oddlogs --skip-fields 3 --traversal scan /var/log/*.log
//	kubectl oddlogs --selector app=web --namespace shop
//
// File: log-lines/logs.go
// Author: Ash Vardanian
// Date: December 23, 2026
package main

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"os/signal"
	"slices"
	"strings"
	"unicode/utf8"

	nk "github.com/ashvardanian/NumKong/golang"
	sz "github.com/ashvardanian/stringzilla/golang"
	us "github.com/unum-cloud/usearch/golang"
)

const (
	// bitsPerLine is enough for the few dozen words of a line to rarely share a bit.
	bitsPerLine     = 1024
	spaceCharacters = " \t\r\n\f"
	// wordSeparators end a word, and the punctuation around values also counts as words of its own.
	wordSeparators = spaceCharacters + `=:,;()[]"`
)

// batch is some lines of a source, such as a file or a pod, or how the source ended.
type lineBatch struct {
	source string
	number int // Of the first line
	text   string
	err    error
}

// group is lines that say the same thing, shown by the first of them.
type lineGroup struct {
	origin   string
	text     string
	distance float64
	count    int
}

// lineMemory remembers the bits of lines with their groups, and finds the closest line.
type lineMemory struct {
	// closest returns the group of that line and the distance to it, which is one if there is none.
	closest func(bits []byte) (group int, distance float64, err error)
	insert  func(bits []byte, group int) error
	close   func() error
}

// sendWholeLines passes on all whole lines of every read at once, until the source ends.
func sendWholeLines(source string, input io.Reader, batches chan<- lineBatch) error {
	buffer := make([]byte, 64<<10)
	text := ""
	for number := 1; ; {
		length, err := input.Read(buffer)
		text += string(buffer[:length])
		whole := strings.LastIndexByte(text, '\n') + 1
		if err != nil {
			whole = len(text)
		}
		batches <- lineBatch{source: source, number: number, text: text[:whole]}
		number += strings.Count(text[:whole], "\n")
		text = text[whole:]
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

// sendFileLines goes through files one after another, or the standard input if there are none.
func sendFileLines(paths []string, batches chan<- lineBatch) {
	defer close(batches)
	if len(paths) == 0 {
		batches <- lineBatch{err: sendWholeLines("", os.Stdin, batches)}
	}
	for _, path := range paths {
		file, err := os.Open(path)
		if err == nil {
			err = errors.Join(sendWholeLines(path, file, batches), file.Close())
		}
		batches <- lineBatch{err: err}
	}
}

// skipLeadingFields drops the leading columns of a line, like its date and host.
func skipLeadingFields(text string, fields uint) string {
	text = strings.Trim(text, spaceCharacters)
	for range fields {
		end := strings.IndexAny(text, spaceCharacters)
		if end < 0 {
			return ""
		}
		text = strings.TrimLeft(text[end:], spaceCharacters)
	}
	return text
}

// maskWordsWithDigits appends a text to a buffer, and replaces each of these words by one byte.
func maskWordsWithDigits(masked []byte, text string) []byte {
	for {
		digit := sz.IndexAny(text, "0123456789")
		if digit < 0 {
			return append(masked, text...)
		}
		start := sz.LastIndexAny(text[:digit], wordSeparators) + 1
		masked = append(append(masked, text[:start]...), '#')
		length := sz.IndexAny(text[digit:], wordSeparators)
		if length < 0 {
			return masked
		}
		text = text[digit+length:]
	}
}

// encodeWordsAsBits sets one bit per distinct word.
func encodeWordsAsBits(text string) []byte {
	bits := make([]byte, bitsPerLine/8)
	for len(text) > 0 {
		length := sz.IndexAny(text, wordSeparators)
		if length < 0 {
			length = int64(len(text))
		}
		// Separators that aren't spaces are words of one byte
		word := text[:max(length, 1)]
		text = text[len(word):]
		if strings.Contains(spaceCharacters, word) {
			continue
		}
		bit := sz.Hash(word, 0) % bitsPerLine
		bits[bit/8] |= 1 << (bit % 8)
	}
	return bits
}

// openGraphWalk keeps the bits in a USearch graph, which many lines of one group enter under the
// same key.
func openGraphWalk() (lineMemory, error) {
	index, err := us.DenseInitRam(us.DenseOptions{
		Dimensions:   bitsPerLine,
		Metric:       us.DenseMetricJaccard,
		Quantization: us.ScalarU1x8,
	}, nil)
	if err != nil {
		return lineMemory{}, err
	}
	arena, err := us.NewArena(nil)
	if err != nil {
		return lineMemory{}, errors.Join(err, index.Close())
	}
	// USearch tells bits from numbers of one byte by this type, and copies the row when inserting it
	row := make([]us.U1x8Scalar, bitsPerLine/8)
	refillRow := func(bits []byte) us.RowsView {
		for position, eight := range bits {
			row[position] = us.U1x8Scalar(eight)
		}
		return us.RowsOf(row, bitsPerLine)
	}
	closest := func(bits []byte) (int, float64, error) {
		matches, err := index.Search(refillRow(bits), 1, arena, nil)
		if err != nil {
			return 0, 1, err
		}
		keys, distances, err := matches.Query(0)
		if err != nil || len(keys) == 0 {
			return 0, 1, err
		}
		number, isInteger := keys[0].Uint64()
		if !isInteger {
			return 0, 1, fmt.Errorf("the index returned the key %s, which is no group", keys[0])
		}
		return int(number), distances[0], nil
	}
	insert := func(bits []byte, group int) error {
		return index.Insert([]us.Key{us.KeyFromUint64(uint64(group))}, refillRow(bits), nil)
	}
	return lineMemory{closest, insert, func() error { return errors.Join(arena.Close(), index.Close()) }}, nil
}

// openExactScan keeps the bits in rows, which NumKong compares to a new line in one call.
func openExactScan() lineMemory {
	var rows []byte
	var groups []int
	var distances []float32 // Reused by every line, with one per row
	closest := func(bits []byte) (int, float64, error) {
		if len(groups) == 0 {
			return 0, 1, nil
		}
		nk.JaccardsPackedU1(rows, nk.NewDotsPackedMatrixU1(bits, 1, bitsPerLine), distances, len(groups))
		smallest := slices.Min(distances)
		return groups[slices.Index(distances, smallest)], float64(smallest), nil
	}
	insert := func(bits []byte, group int) error {
		rows, groups, distances = append(rows, bits...), append(groups, group), append(distances, 0)
		return nil
	}
	return lineMemory{closest, insert, func() error { return nil }}
}

// groupArrivingLines prints every line that opens a group. A source that fails doesn't stop the
// others, and its error is returned once they end.
func groupArrivingLines(
	batches <-chan lineBatch, output io.Writer, memory lineMemory, threshold float64, fields uint,
) ([]lineGroup, error) {
	var found []lineGroup
	groups := map[string]int{} // By masked line
	var masked []byte
	var failures error
	for batch := range batches {
		failures = errors.Join(failures, batch.err)
		number := batch.number - 1
		for text := range strings.Lines(batch.text) {
			number++
			if !utf8.ValidString(text) {
				text = string([]rune(text))
			}
			text = skipLeadingFields(text, fields)
			if text == "" {
				continue
			}
			masked = maskWordsWithDigits(masked[:0], text)
			if group, isSeen := groups[string(masked)]; isSeen {
				found[group].count++
				continue
			}

			unseen := string(masked)
			bits := encodeWordsAsBits(unseen)
			owner, distance, err := memory.closest(bits)
			if err != nil {
				return found, err
			}
			if distance > threshold {
				owner = len(found)
				origin := strings.TrimSpace(fmt.Sprintf("%s line %d", batch.source, number))
				found = append(found, lineGroup{origin: origin, text: strings.Clone(text), distance: distance})
				_, err = fmt.Fprintf(output, "%s is new, %.0f%% unlike the closest one before: %s\n", origin, distance*100, text)
				if err != nil {
					return found, err
				}
			}
			groups[unseen] = owner
			found[owner].count++
			if distance == 0 {
				continue
			}
			if err := memory.insert(bits, owner); err != nil {
				return found, err
			}
		}
	}
	return found, failures
}

// printGroupSummary lists the most frequent groups, then the lines that never repeated, strangest
// first.
func printGroupSummary(output io.Writer, found []lineGroup, top uint) error {
	// Of lines equally strange, the latest one comes first
	lonely := slices.DeleteFunc(slices.Clone(found), func(group lineGroup) bool { return group.count > 1 })
	slices.Reverse(lonely)
	slices.SortStableFunc(lonely, func(left, right lineGroup) int { return cmp.Compare(right.distance, left.distance) })
	slices.SortStableFunc(found, func(left, right lineGroup) int { return cmp.Compare(right.count, left.count) })
	var text bytes.Buffer
	fmt.Fprintf(&text, "\nMost frequent of %d groups:\n", len(found))
	for _, group := range found[:min(top, uint(len(found)))] {
		fmt.Fprintf(&text, "%8dx %s\n", group.count, group.text)
	}
	fmt.Fprint(&text, "\nNever repeated, strangest first:\n")
	for _, group := range lonely[:min(top, uint(len(lonely)))] {
		fmt.Fprintf(&text, "%7.0f%% %s: %s\n", group.distance*100, group.origin, group.text)
	}
	_, err := text.WriteTo(output)
	return err
}

func groupLogsFromFlags() (err error) {
	traversal := flag.String("traversal", "walk", "how to find the closest line: walk a graph, or scan all lines")
	threshold := flag.Float64("threshold", 0.21, "largest distance within a group")
	fields := flag.Uint("skip-fields", 0, "leading columns to ignore, like the date and host")
	top := flag.Uint("top", 10, "groups and lines to list at the end")
	var options podLogOptions
	flag.StringVar(&options.selector, "selector", "", "read the logs of all pods with these labels, like app=web")
	flag.StringVar(&options.selector, "l", "", "short for --selector")
	var kubeContext, namespace string
	flag.StringVar(&namespace, "namespace", "", "namespace of the pods, instead of the context's own")
	flag.StringVar(&namespace, "n", "", "short for --namespace")
	flag.StringVar(&kubeContext, "context", "", "kubeconfig context, instead of the current one")
	flag.DurationVar(&options.since, "since", 0, "only read newer lines of pods than this, like 5m, or all if zero")
	flag.BoolVar(&options.follow, "follow", true, "keep reading pods until interrupted")
	flag.Parse()
	if options.selector != "" && flag.NArg() > 0 {
		return errors.New("pick either a selector of pods or files")
	}

	var memory lineMemory
	switch *traversal {
	case "walk":
		memory, err = openGraphWalk()
	case "scan":
		memory = openExactScan()
	default:
		err = fmt.Errorf("--traversal can walk or scan, but not %s", *traversal)
	}
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, memory.close()) }()

	batches := make(chan lineBatch)
	if options.selector == "" {
		go sendFileLines(flag.Args(), batches)
	} else {
		pods, err := connectToNamespace(kubeContext, namespace)
		if err != nil {
			return err
		}
		// An interrupt ends the reading, not the program, so that the summary is still printed
		interrupted, stop := signal.NotifyContext(context.Background(), os.Interrupt)
		defer stop()
		if err := sendPodLines(interrupted, pods, options, batches); err != nil {
			return err
		}
	}
	found, err := groupArrivingLines(batches, os.Stdout, memory, *threshold, *fields)
	return errors.Join(err, printGroupSummary(os.Stdout, found, *top))
}

func main() {
	log.SetFlags(0)
	if err := groupLogsFromFlags(); err != nil {
		log.Fatal(err)
	}
}
