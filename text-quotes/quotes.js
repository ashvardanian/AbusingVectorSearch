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
const WINDOW_CHARACTERS = 5;

/** Far fewer than in Python, as a page has one thread. */
const ROWS_TO_READ = 10_000;

/** Posts indexed between two updates of the progress. */
const POSTS_PER_UPDATE = 100;

/** A field of the table with the separator after it, quoted if it holds commas or new lines. */
const CSV_FIELD_PATTERN = /(?:"([^"]*(?:""[^"]*)*)"|([^",\r\n]*))(,|\r?\n)/y;

const quoteInput = document.querySelector("input");
const statusOutput = document.querySelector("output");
const postList = document.querySelector("ol");

/** Moves the complete rows of the text to the end of a table, and returns the rest of the text. */
function takeCsvRows(csv, rows) {
  let end = 0;
  let row = [];
  CSV_FIELD_PATTERN.lastIndex = 0;
  for (let field; (field = CSV_FIELD_PATTERN.exec(csv));) {
    row.push(field[1]?.replaceAll('""', '"') ?? field[2]);
    if (field[3] === ",") continue;
    rows.push(row);
    row = [];
    end = CSV_FIELD_PATTERN.lastIndex;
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
  while (table.length <= ROWS_TO_READ) {
    const { done, value } = await reader.read();
    // The last line of a file may lack a line break
    rest = takeCsvRows(rest + (done ? "\n" : value), table);
    if (done) break;
  }
  await reader.cancel();

  const [header = [], ...rows] = table.slice(0, ROWS_TO_READ + 1);
  const [id, text] = [header.indexOf("id"), header.indexOf("text")];
  if (id < 0 || text < 0) throw new Error("posts.csv has no `id` and `text` columns");
  const posts = rows.map((row) => ({ id: row[id], text: row[text] }));
  return posts.filter(({ text }) => [...text].length > WINDOW_CHARACTERS);
}

/** Links all posts into a graph, letting the page redraw in between. */
async function indexWindows(module, posts) {
  const index = new module.PostIndex();
  for (let start = 0; start < posts.length; start += POSTS_PER_UPDATE) {
    const batch = posts.slice(start, start + POSTS_PER_UPDATE);
    batch.forEach(({ text }, offset) => index.insert(start + offset, text));
    statusOutput.textContent = `Indexed ${start + batch.length} of ${posts.length} posts`;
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
function renderPost(index, { id, text }, distance, quote) {
  const link = document.createElement("a");
  link.href = `https://news.ycombinator.com/item?id=${encodeURIComponent(id)}`;
  link.textContent = `${Math.round(100 * (1 - distance))}% match`;

  const paragraph = document.createElement("p");
  const shown = unescapeHtml(text.replaceAll("<p>", " ").replaceAll("\n", " "));
  for (const part of index.highlightSharedWindows(shown, quote)) {
    const node = document.createElement(part.matches ? "mark" : "span");
    node.textContent = part.text;
    paragraph.append(node);
  }

  const item = document.createElement("li");
  item.append(link, paragraph);
  return item;
}

/** Shows the posts closest to what is typed. */
function answerQuote(index, posts) {
  const quote = quoteInput.value;
  if ([...quote].length < WINDOW_CHARACTERS) return postList.replaceChildren();
  const started = performance.now();
  const matches = index.search(escapeHtml(quote), 3);
  statusOutput.textContent = `Searched ${posts.length} posts in ${(performance.now() - started).toFixed(1)} ms`;
  postList.replaceChildren(...matches.map(({ row, distance }) => renderPost(index, posts[row], distance, quote)));
}

/** Runs an action, showing the reader why it failed. */
async function runOrShowError(action) {
  try {
    await action();
  } catch (error) {
    statusOutput.textContent = `Something failed: ${error.message}`;
  }
}

await runOrShowError(async () => {
  const [module, posts] = await Promise.all([createQuotes(), loadPosts()]);
  const index = await indexWindows(module, posts);
  statusOutput.textContent = `Ready to search ${posts.length} posts`;
  quoteInput.disabled = false;
  quoteInput.focus();
  quoteInput.addEventListener("input", () => runOrShowError(() => answerQuote(index, posts)));
});
