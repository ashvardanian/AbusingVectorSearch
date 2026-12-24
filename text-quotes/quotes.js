/**
 *  @file text-quotes/quotes.js
 *  @author Ash Vardanian
 *  @date December 24, 2026
 *  @brief Finds the Hacker News comments you half remember, inside the browser.
 *
 *  Mirrors `quotes.py`: loads fewer rows of the same `posts.csv`, indexes their texts, and answers
 *  quotes. The searching is in `quotes.cpp`, compiled to `build/quotes.js`, and no quote leaves
 *  the page. Posts are untrusted, so they only ever become text nodes.
 */
import createQuotes from "./build/quotes.js";

/** Characters in the shortest substrings compared, so shorter quotes cannot match anything. */
const WINDOW = 5;

/** Rows of the file to read, far fewer than in Python, as a page has one thread. */
const ROWS = 10_000;

/** Posts indexed between two updates of the progress. */
const BATCH = 100;

/** A field of the table with the separator after it, quoted if it holds commas or new lines. */
const CSV_FIELD = /(?:"([^"]*(?:""[^"]*)*)"|([^",\r\n]*))(,|\r?\n)/y;

const input = document.querySelector("input");
const status = document.querySelector("output");
const list = document.querySelector("ol");

/** Moves the complete rows of the text to the end of the list, and returns the rest of the text. */
function takeRows(csv, rows) {
  let end = 0;
  let row = [];
  CSV_FIELD.lastIndex = 0;
  for (let field; (field = CSV_FIELD.exec(csv));) {
    row.push(field[1]?.replaceAll('""', '"') ?? field[2]);
    if (field[3] === ",") continue;
    rows.push(row);
    row = [];
    end = CSV_FIELD.lastIndex;
  }
  return csv.slice(end);
}

/** Downloads only the part of the file with the rows, and keeps posts long enough to match. */
async function loadPosts() {
  const response = await fetch("posts.csv");
  if (!response.ok) throw new Error(`Downloading posts.csv failed with status ${response.status}`);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  const table = [];
  let rest = "";
  while (table.length <= ROWS) {
    const { done, value } = await reader.read();
    // The last line of a file may lack a line break
    rest = takeRows(rest + (done ? "\n" : value), table);
    if (done) break;
  }
  await reader.cancel();

  const [header = [], ...rows] = table.slice(0, ROWS + 1);
  const [id, text] = [header.indexOf("id"), header.indexOf("text")];
  if (id < 0 || text < 0) throw new Error("posts.csv has no `id` and `text` columns");
  return rows.filter((row) => [...row[text]].length > WINDOW).map((row) => ({ id: row[id], text: row[text] }));
}

/** Links all posts into a graph, letting the page redraw in between. */
async function indexWindows(module, posts) {
  const index = new module.Posts();
  for (let start = 0; start < posts.length; start += BATCH) {
    posts.slice(start, start + BATCH).forEach(({ text }, offset) => index.insert(start + offset, text));
    status.textContent = `Indexed ${Math.min(start + BATCH, posts.length)} of ${posts.length} posts`;
    await new Promise((resolve) => setTimeout(resolve));
  }
  return index;
}

/** Escapes a quote the way the texts of the posts are. */
function escapeHtml(text) {
  const entities = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#x27;" };
  return text.replace(/[&<>"']/g, (character) => entities[character]);
}

/** Turns entities into characters in an inert document, keeping tags as plain text. */
function unescapeHtml(text) {
  return new DOMParser().parseFromString(text.replaceAll("<", "&lt;"), "text/html").documentElement.textContent;
}

/** Shows a post as text, marking what it shares with the quote. */
function render(index, { id, text }, distance, quote) {
  const link = document.createElement("a");
  link.href = `https://news.ycombinator.com/item?id=${encodeURIComponent(id)}`;
  link.textContent = `${Math.round(100 * (1 - distance))}% match`;

  const paragraph = document.createElement("p");
  const shown = unescapeHtml(text.replaceAll("<p>", " ").replaceAll("\n", " "));
  for (const piece of index.highlight(shown, quote)) {
    const node = document.createElement(piece.matches ? "mark" : "span");
    node.textContent = piece.text;
    paragraph.append(node);
  }

  const item = document.createElement("li");
  item.append(link, paragraph);
  return item;
}

/** Shows the posts closest to what is typed. */
function ask(index, posts) {
  const quote = input.value;
  if ([...quote].length < WINDOW) return list.replaceChildren();
  const started = performance.now();
  const matches = index.search(escapeHtml(quote), 3);
  status.textContent = `Searched ${posts.length} posts in ${(performance.now() - started).toFixed(1)} ms`;
  list.replaceChildren(...matches.map(({ row, distance }) => render(index, posts[row], distance, quote)));
}

/** Runs an action, showing the reader why it failed. */
async function report(action) {
  try {
    await action();
  } catch (error) {
    status.textContent = `Something failed: ${error.message}`;
  }
}

await report(async () => {
  const [module, posts] = await Promise.all([createQuotes(), loadPosts()]);
  const index = await indexWindows(module, posts);
  status.textContent = `Ready to search ${posts.length} posts`;
  input.disabled = false;
  input.focus();
  input.addEventListener("input", () => report(() => ask(index, posts)));
});
