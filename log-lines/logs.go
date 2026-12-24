// Log-lines groups the lines of a server log that say the same thing, and reports the ones unlike
// anything before them.
//
// Any word with a digit counts as the same word, and every word sets one of 1024 bits. USearch
// finds the closest earlier line by the Jaccard distance, or NumKong compares all of them with
// --exact. A close line lends its group, and a distant one means that the new line is odd.
// Repeated lines are looked up in a map, so memory grows with the variety of a log.
//
//	kubectl-oddlogs --skip-fields 3 < /var/log/auth.log
//	kubectl-oddlogs --skip-fields 3 --exact /var/log/*.log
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
	// wordBits is enough for the few dozen words of a line to rarely share a bit.
	wordBits = 1024
	spaces   = " \t\r\n\f"
	// separators end a word, and the punctuation around values also counts as words of its own.
	separators = spaces + `=:,;()[]"`
)

// batch is some lines of a source, such as a file or a pod, or how the source ended.
type batch struct {
	source string
	number int // Of the first line
	text   string
	err    error
}

// group is lines that say the same thing, shown by the first of them.
type group struct {
	origin   string
	text     string
	distance float64
	count    int
}

// sendLines passes on all whole lines of every read at once, until the source ends.
func sendLines(source string, input io.Reader, batches chan<- batch) error {
	buffer := make([]byte, 64<<10)
	text := ""
	for number := 1; ; {
		length, err := input.Read(buffer)
		text += string(buffer[:length])
		whole := strings.LastIndexByte(text, '\n') + 1
		if err != nil {
			whole = len(text)
		}
		batches <- batch{source: source, number: number, text: text[:whole]}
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

// sendFiles goes through files one after another, or the standard input if there are none.
func sendFiles(paths []string, batches chan<- batch) {
	defer close(batches)
	if len(paths) == 0 {
		batches <- batch{err: sendLines("", os.Stdin, batches)}
	}
	for _, path := range paths {
		file, err := os.Open(path)
		if err == nil {
			err = errors.Join(sendLines(path, file, batches), file.Close())
		}
		batches <- batch{err: err}
	}
}

// skipFields drops the leading columns of a line, like its date and host.
func skipFields(text string, fields uint) string {
	text = strings.Trim(text, spaces)
	for range fields {
		end := strings.IndexAny(text, spaces)
		if end < 0 {
			return ""
		}
		text = strings.TrimLeft(text[end:], spaces)
	}
	return text
}

// maskWords appends a text to a buffer with every word that holds a digit replaced by one byte.
func maskWords(masked []byte, text string) []byte {
	for {
		digit := sz.IndexAny(text, "0123456789")
		if digit < 0 {
			return append(masked, text...)
		}
		start := sz.LastIndexAny(text[:digit], separators) + 1
		masked = append(append(masked, text[:start]...), '#')
		length := sz.IndexAny(text[digit:], separators)
		if length < 0 {
			return masked
		}
		text = text[digit+length:]
	}
}

// hashWords sets one bit per distinct word.
func hashWords(text string) []byte {
	bits := make([]byte, wordBits/8)
	for len(text) > 0 {
		length := sz.IndexAny(text, separators)
		if length < 0 {
			length = int64(len(text))
		}
		// Separators that aren't spaces are words of one byte
		word := text[:max(length, 1)]
		text = text[len(word):]
		if !strings.Contains(spaces, word) {
			bit := sz.Hash(word, 0) % wordBits
			bits[bit/8] |= 1 << (bit % 8)
		}
	}
	return bits
}

// graphRow copies bits into the type by which USearch tells them from numbers of one byte.
func graphRow(bits []byte) us.RowsView {
	row := make([]us.U1x8Scalar, len(bits))
	for position, eight := range bits {
		row[position] = us.U1x8Scalar(eight)
	}
	return us.RowsOf(row, wordBits)
}

// searchGraph returns the group of the closest line and the distance to it, one if there is none.
func searchGraph(index *us.DenseIndex, arena *us.Arena, bits []byte) (int, float64, error) {
	matches, err := index.Search(graphRow(bits), 1, arena, nil)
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

// scanRows does the same with one call over the bits of all remembered lines.
func scanRows(rows []byte, owners []int, bits []byte) (int, float64) {
	if len(owners) == 0 {
		return 0, 1
	}
	distances := make([]float32, len(owners))
	nk.JaccardsPackedU1(rows, nk.NewDotsPackedMatrixU1(bits, 1, wordBits), distances, len(owners))
	smallest := slices.Min(distances)
	return owners[slices.Index(distances, smallest)], float64(smallest)
}

// groupLines prints every line that opens a group as it arrives. A source that fails doesn't stop
// the others, and its error is returned once they end.
func groupLines(
	batches <-chan batch, output io.Writer, exact bool, threshold float64, fields uint,
) (found []group, err error) {
	index, err := us.DenseInitRam(us.DenseOptions{
		Dimensions:   wordBits,
		Metric:       us.DenseMetricJaccard,
		Quantization: us.ScalarU1x8,
	}, nil)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, index.Close()) }()
	arena, err := us.NewArena(nil)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, arena.Close()) }()

	groups := map[string]int{} // By masked line
	var rows []byte            // The bits of remembered lines, if the search is exact
	var owners []int           // Their groups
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
			text = skipFields(text, fields)
			if text == "" {
				continue
			}
			masked = maskWords(masked[:0], text)
			if group, isSeen := groups[string(masked)]; isSeen {
				found[group].count++
				continue
			}

			unseen := string(masked)
			bits := hashWords(unseen)
			var owner int
			var distance float64
			if exact {
				owner, distance = scanRows(rows, owners, bits)
			} else {
				owner, distance, err = searchGraph(index, arena, bits)
			}
			if err != nil {
				return found, err
			}
			if distance > threshold {
				owner = len(found)
				origin := strings.TrimSpace(fmt.Sprintf("%s line %d", batch.source, number))
				found = append(found, group{origin: origin, text: strings.Clone(text), distance: distance})
				_, err = fmt.Fprintf(output, "%s is new, %.0f%% unlike the closest one before: %s\n", origin, distance*100, text)
				if err != nil {
					return found, err
				}
			}
			groups[unseen] = owner
			found[owner].count++
			switch {
			case distance == 0:
			case exact:
				rows = append(rows, bits...)
				owners = append(owners, owner)
			default:
				err = index.Insert([]us.Key{us.KeyFromUint64(uint64(owner))}, graphRow(bits), nil)
			}
			if err != nil {
				return found, err
			}
		}
	}
	return found, failures
}

// printGroups lists the most frequent groups, then the lines that never repeated, strangest first.
func printGroups(output io.Writer, found []group, top uint) error {
	// Of lines equally strange, the latest one comes first
	lonely := slices.DeleteFunc(slices.Clone(found), func(group group) bool { return group.count > 1 })
	slices.Reverse(lonely)
	slices.SortStableFunc(lonely, func(first, second group) int { return cmp.Compare(second.distance, first.distance) })
	slices.SortStableFunc(found, func(first, second group) int { return cmp.Compare(second.count, first.count) })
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

func run() error {
	exact := flag.Bool("exact", false, "compare to all remembered lines with NumKong, not through the USearch graph")
	threshold := flag.Float64("threshold", 0.21, "largest distance within a group")
	fields := flag.Uint("skip-fields", 0, "leading columns to ignore, like the date and host")
	top := flag.Uint("top", 10, "groups and lines to list at the end")
	var options podOptions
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

	batches := make(chan batch)
	if options.selector == "" {
		go sendFiles(flag.Args(), batches)
	} else {
		pods, err := connect(kubeContext, namespace)
		if err != nil {
			return err
		}
		// An interrupt ends the reading, not the program, so that the summary is still printed
		interrupted, stop := signal.NotifyContext(context.Background(), os.Interrupt)
		defer stop()
		if err := followPods(interrupted, pods, options, batches); err != nil {
			return err
		}
	}
	found, err := groupLines(batches, os.Stdout, *exact, *threshold, *fields)
	return errors.Join(err, printGroups(os.Stdout, found, *top))
}

func main() {
	log.SetFlags(0)
	if err := run(); err != nil {
		log.Fatal(err)
	}
}
