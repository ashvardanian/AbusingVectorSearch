//! Expose the holdings of a portfolio that move as one, and the outside stocks each one shadows.
//!
//! This mirrors `stocks.py`, which explains the views and the data, and prints the same scores:
//!
//! - StringZilla splits every memory-mapped CSV from its last line back, as far as needed.
//! - NumKong centers, scales and multiplies the rows, which is the ground truth for USearch.
//! - USearch walks a graph over the rows, scoring only a few of them per query.
//! - ForkUnion hands files to all cores.
//!
//! Views store rows as `bf16`, or as the exact `i8` ranks of 256 days.
//!
//!     cargo run --release -- --stocks stocks --equities equities.csv
//!
//! File: stocks-covariance/stocks.rs
//! Author: Ash Vardanian
//! Date: December 24, 2026

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use clap::{Parser, ValueEnum};
use forkunion as fu;
use fu::prelude::*;
use memmap2::Mmap;
use nk::{Angular, Dots, DotsPackedOps, EachScale, ReduceMoments};
use numkong as nk;
use stringzilla as sz;
use sz::StringZillableBinary;
use us::DenseVerbs;
use usearch as us;

/// Prefixes of GPUs in `--devices`.
const GPU_VENDORS_BY_PREFIX: [(&str, us::GPUVendor); 3] =
    [("cuda", us::GPUVendor::Nvidia), ("rocm", us::GPUVendor::Amd), ("metal", us::GPUVendor::Apple)];

/// About a year of trading.
const WINDOW_DAYS: usize = 256;

/// Company whose trading days all others must share.
const CALENDAR_TICKER: &str = "AAPL";

/// Most similar companies to look for, besides the query itself.
const NEIGHBORS_PER_QUERY: usize = 10;

/// Similar companies to suggest for each one you hold.
const OUTSIDERS_PER_HOLDING: usize = 4;

/// Links per company, twice the default, to miss fewer neighbors.
const GRAPH_CONNECTIVITY: usize = 64;

/// Candidates kept during a walk, also to miss fewer neighbors.
const GRAPH_EXPANSION: usize = 256;

/// Queries multiplied by all rows at once, to never store all pairs.
const QUERIES_PER_BLOCK: usize = 64;

/// Position of the closing price in a line, after the date and three other prices.
const CSV_CLOSE_FIELD: usize = 4;

/// Funds hold other companies.
const FUND_NAME_PATTERN: &str = r"\bFunds?\b";

/// Matches "is a closed-end management investment company".
const FUND_SUMMARY_PATTERN: &str = r"\bis an? [^.]*(?:[Cc]losed?[- ][Ee]nd|[Mm]utual [Ff]und)";

/// Explains why rows of a view can't be read as slices.
const NOT_CONTIGUOUS: &str = "Rows have gaps between their numbers";

type AnyResult<Value> = Result<Value, Box<dyn Error + Send + Sync>>;

#[derive(Clone, Copy, ValueEnum)]
enum TraversalName {
    /// Follow the links of a graph past most rows
    Walk,
    /// Compare a query to all rows
    Scan,
}

/// Parses a delay from the command line, no longer than the window it shifts.
fn parse_delay_days(text: &str) -> Result<usize, String> {
    let days = text.parse().ok().filter(|days| (1..=WINDOW_DAYS).contains(days));
    days.ok_or_else(|| format!("needs a whole number of days from 1 to {WINDOW_DAYS}, not {text}"))
}

/// Expose twin holdings.
#[derive(Parser)]
struct Arguments {
    /// Directory with a CSV of prices per ticker
    #[arg(long, default_value = "stocks")]
    stocks: PathBuf,
    /// Table with industries of tickers
    #[arg(long, default_value = "equities.csv")]
    equities: PathBuf,
    /// Longest delay between a leader and its follower
    #[arg(long, default_value = "5", value_parser = parse_delay_days, allow_negative_numbers = true)]
    max_delay_days: usize,
    /// Where to search: cpu, or GPUs like metal:0 or cuda:0,cuda:1
    #[arg(long, default_value = "cpu")]
    devices: String,
    /// How USearch finds neighbors
    #[arg(long, default_value = "walk")]
    traversal: TraversalName,
    /// CPU threads, or 0 for all cores
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

/// A ticker with the hash of its industry.
#[derive(Default)]
struct Company {
    ticker: String,
    industry: u64,
}

/// Companies in alphabetical order, and their closing prices as rows of one matrix.
struct PriceHistory {
    companies: Vec<Company>,
    prices: nk::Matrix<f32>,
}

/// Maps a file into memory.
fn map_file(path: &Path) -> AnyResult<Mmap> {
    let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    // SAFETY: nothing rewrites the dataset while this program reads it
    Ok(unsafe { Mmap::map(&file)? })
}

/// Finds the position of a named column.
fn find_csv_column(headers: &csv::ByteRecord, name: &str) -> AnyResult<usize> {
    let position = headers.iter().position(|header| header == name.as_bytes());
    position.ok_or_else(|| format!("No column {name}").into())
}

/// Lists the tickers with a CSV of prices.
fn list_priced_tickers(stocks: &Path) -> AnyResult<HashSet<String>> {
    let mut tickers = HashSet::new();
    for entry in std::fs::read_dir(stocks).map_err(|error| format!("{}: {error}", stocks.display()))? {
        let mut name = entry?.file_name().into_string().map_err(|name| format!("Not UTF-8: {}", name.display()))?;
        if name.ends_with(".csv") {
            name.truncate(name.len() - ".csv".len());
            tickers.insert(name);
        }
    }
    Ok(tickers)
}

/// Texts in one buffer, each up to the offset where the next one begins.
struct TextColumn {
    bytes: Vec<u8>,
    offsets: Vec<u64>,
}

impl TextColumn {
    fn new() -> Self {
        TextColumn { bytes: Vec::new(), offsets: vec![0] }
    }

    fn push(&mut self, text: &[u8]) {
        self.bytes.extend(text);
        self.offsets.push(self.bytes.len() as u64);
    }

    /// Counts the matches of a pattern in every text.
    fn count_pattern_matches(&self, pattern: &str) -> AnyResult<Vec<usize>> {
        let stream = sz::Stream::default(sz::Capabilities::enabled_cpu());
        let mut setup = sz::RegexEngine::new(&[pattern], sz::CaseSensitivity::Cased, &stream)?;
        let texts = sz::StringsView::from_u64_tape(&self.bytes, &self.offsets)?;
        let mut counts = vec![0; texts.len()];
        let mut span = sz::VectorSpan::from_slice(&mut counts)?;
        stream.scope(|scope| setup.counts(scope, texts, &mut span))?;
        Ok(counts)
    }
}

/// Reads the industry of every company with prices, leaving out funds and unlabeled securities.
fn load_companies(equities: &Path, stocks: &Path) -> AnyResult<Vec<Company>> {
    if equities.extension().is_some_and(|extension| extension == "bz2") {
        return Err(format!("Unpack the table first: bunzip2 -c {} > equities.csv", equities.display()).into());
    }
    let mut tickers = list_priced_tickers(stocks)?;
    let file = map_file(equities)?;
    let mut table = csv::Reader::from_reader(&file[..]);
    let headers = table.byte_headers()?;
    let [symbol, name] = [find_csv_column(headers, "symbol")?, find_csv_column(headers, "name")?];
    let [summary, industry] = [find_csv_column(headers, "summary")?, find_csv_column(headers, "industry")?];

    let mut companies = Vec::with_capacity(tickers.len());
    let (mut names, mut summaries) = (TextColumn::new(), TextColumn::new());
    let mut record = csv::ByteRecord::new();
    while table.read_byte_record(&mut record)? {
        let Some(ticker) = tickers.take(str::from_utf8(&record[symbol])?) else { continue };
        if !record[industry].is_empty() {
            companies.push(Company { ticker, industry: sz::hash(&record[industry]) });
            names.push(&record[name]);
            summaries.push(&record[summary]);
        }
    }

    let funds = names
        .count_pattern_matches(FUND_NAME_PATTERN)?
        .into_iter()
        .zip(summaries.count_pattern_matches(FUND_SUMMARY_PATTERN)?);
    let mut order = vec![0; companies.len()];
    sz::argsort_by(&companies, |company| company.ticker.as_bytes(), &mut order, sz::ArgsortOptions::default())?;
    let is_fund: Vec<bool> = funds.map(|counts| counts != (0, 0)).collect();
    order.retain(|row| !is_fund[*row]);
    Ok(order.into_iter().map(|row| std::mem::take(&mut companies[row])).collect())
}

/// Splits a CSV of prices into dates and closing prices, from the last day back.
fn read_dates_and_closes(text: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    text.sz_rsplits(b"\n").skip_empty().filter_map(|line| {
        let mut fields = line.sz_splits(b",");
        Some((fields.next()?, fields.nth(CSV_CLOSE_FIELD - 1)?))
    })
}

/// Parses closing prices from the last day back, leaving zeros once a day is not in the calendar.
fn fill_closes_on_calendar(text: &[u8], calendar: &[&[u8]], row: &mut [f32]) -> AnyResult<()> {
    let days = read_dates_and_closes(text).zip(calendar).take_while(|((day, _), date)| day == *date);
    for (price, ((_, close), _)) in row.iter_mut().rev().zip(days) {
        *price = str::from_utf8(close)?.parse()?;
    }
    Ok(())
}

/// Tells if a price has no zeros and moved often enough, as a constant one has no correlation.
fn is_price_moving(row: &[f32]) -> bool {
    let changes = row.windows(2).filter(|pair| pair[0] != pair[1]).count();
    row.iter().all(|price| *price > 0.0) && changes > row.len() / 2
}

/// Fills one matrix with the prices of all companies that traded on every day of the calendar.
fn load_price_history(
    stocks: &Path,
    calendar: &[&[u8]],
    companies: Vec<Company>,
    pool: &mut fu::ThreadPool,
) -> AnyResult<PriceHistory> {
    let days = calendar.len();
    let mut prices = nk::Matrix::<f32>::zeros(&[companies.len(), days])?;
    let mut rows: Vec<&mut [f32]> = prices.as_mut_slice().chunks_exact_mut(days).collect();
    let rows = rows.as_mut_slice().into_par_iter().with_schedule(pool, DynamicScheduler);
    rows.for_each_fallible(|row, company, _| {
        let text = map_file(&stocks.join(&companies[company].ticker).with_added_extension("csv"))?;
        fill_closes_on_calendar(&text, calendar, row)
    })??;

    let mut listed = Vec::with_capacity(companies.len());
    for (row, company) in companies.into_iter().enumerate() {
        let row = row * days..(row + 1) * days;
        if is_price_moving(&prices.as_slice()[row.clone()]) {
            prices.as_mut_slice().copy_within(row, listed.len() * days);
            listed.push(company);
        }
    }
    prices.resize(&[listed.len(), days])?;
    Ok(PriceHistory { companies: listed, prices })
}

/// Fills every row of a matrix from the same row of another one.
fn fill_rows<Source: nk::StorageElement, Target: nk::StorageElement>(
    source: nk::MatrixView<Source>,
    mut target: nk::MatrixSpan<Target>,
    fill: fn(&[Source], &mut [Target]) -> Result<(), nk::Error>,
) -> AnyResult<()> {
    for (source, mut target) in source.axis_views(0)?.zip(target.axis_spans(0)?) {
        fill(
            source.as_contiguous_slice().ok_or(NOT_CONTIGUOUS)?,
            target.as_contiguous_slice_mut().ok_or(NOT_CONTIGUOUS)?,
        )?;
    }
    Ok(())
}

/// Centers a row and scales it to unit length, so that inner products become correlations.
fn normalize_row(row: &mut [f32]) -> Result<(), nk::Error> {
    let (sum, squares) = f32::reduce_moments(row, size_of::<f32>())?;
    let mean = sum / WINDOW_DAYS as f64;
    let scale = (squares - sum * mean).sqrt().recip();
    f32::each_scale_inplace(row, scale as f32, (-mean * scale) as f32)
}

/// Fills a row with the daily returns between prices, so that inner products are correlations.
fn fill_normalized_returns(prices: &[f32], row: &mut [f32]) -> Result<(), nk::Error> {
    row.iter_mut().zip(prices.windows(2)).for_each(|(value, pair)| *value = pair[1] / pair[0] - 1.0);
    normalize_row(row)
}

/// Fills a row with all prices but the first one, so that inner products follow covariance.
fn fill_centered_prices(prices: &[f32], row: &mut [f32]) -> Result<(), nk::Error> {
    let (sum, _) = f32::reduce_moments(&prices[1..], size_of::<f32>())?;
    f32::each_scale(&prices[1..], 1.0, (-sum / WINDOW_DAYS as f64) as f32, row)
}

/// Removes what the average stock did on each day from normalized returns.
fn remove_market_average(mut returns: nk::MatrixSpan<f32>) -> AnyResult<()> {
    let count = returns.shape()[0] as f64;
    let mut market = [0.0_f64; WINDOW_DAYS];
    for row in returns.as_view().axis_views(0)? {
        let row = row.as_contiguous_slice().ok_or(NOT_CONTIGUOUS)?;
        market.iter_mut().zip(row).for_each(|(total, value)| *total += f64::from(*value) / count);
    }
    for mut row in returns.axis_spans(0)? {
        let row = row.as_contiguous_slice_mut().ok_or(NOT_CONTIGUOUS)?;
        row.iter_mut().zip(&market).for_each(|(value, average)| *value -= *average as f32);
        normalize_row(row)?;
    }
    Ok(())
}

/// Numbers the days of a row from worst to best, so inner products follow rank correlation.
fn rank_days_by_return(returns: &[f32], ranks: &mut [i8]) -> Result<(), nk::Error> {
    let mut days: [(f32, u8); WINDOW_DAYS] = std::array::from_fn(|day| (returns[day], day as u8));
    // Equal returns keep the order of their days
    days.sort_unstable_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
    days.iter().zip(i8::MIN..=i8::MAX).for_each(|((_, day), place)| ranks[usize::from(*day)] = place);
    Ok(())
}

/// Views the prices of the days before `end`, and of one day more, as returns need it.
fn view_window_prices(prices: &nk::Matrix<f32>, end: usize) -> Result<nk::MatrixView<'_, f32>, nk::Error> {
    prices.view().slice((.., end - WINDOW_DAYS - 1..end))
}

/// Ranks normalized returns before `end` without the market, through a matrix of the same shape.
fn rank_window_without_market(
    prices: &nk::Matrix<f32>,
    end: usize,
    returns: &mut nk::Matrix<f32>,
    ranks: &mut nk::Matrix<i8>,
) -> AnyResult<()> {
    fill_rows(view_window_prices(prices, end)?, returns.span(), fill_normalized_returns)?;
    remove_market_average(returns.span())?;
    fill_rows(returns.view(), ranks.span(), rank_days_by_return)
}

/// What runs the searches, how to make an index they can use, and how a query visits its rows.
struct DeviceSetup {
    executor: us::Executor,
    init_index: fn(&us::DenseOptions, &[i32]) -> us::Result<us::DenseIndex>,
    ordinals: Vec<i32>,
    traversal: us::Traversal,
}

/// Splits names like `cuda:0,cuda:1` into the vendor they share and the numbers of its GPUs.
fn parse_gpus(devices: &str) -> Option<(us::GPUVendor, Vec<i32>)> {
    let names = devices.split(',').map(|name| name.split_once(':').unwrap_or((name, "0")));
    let (prefixes, numbers): (Vec<&str>, Vec<&str>) = names.unzip();
    let (_, vendor) = GPU_VENDORS_BY_PREFIX.into_iter().find(|(prefix, _)| *prefix == prefixes[0])?;
    let ordinals = numbers.iter().map(|number| number.parse().ok()).collect::<Option<Vec<i32>>>()?;
    prefixes.iter().all(|prefix| *prefix == prefixes[0]).then_some((vendor, ordinals))
}

/// Starts CPU threads, or opens GPUs of one vendor by names like `cuda:0,cuda:1`.
fn open_devices(devices: &str, traversal: TraversalName, threads: usize) -> AnyResult<DeviceSetup> {
    let traversal = match traversal {
        TraversalName::Walk => us::Traversal::Walk,
        TraversalName::Scan => us::Traversal::Scan,
    };
    if devices == "cpu" {
        let executor = us::Executor::for_ram(&[], None, threads, 0)?;
        // Idle threads would otherwise spin while the files load
        executor.drain(us::Mood::Parked)?;
        let init_index = us::DenseIndex::init_ram;
        return Ok(DeviceSetup { executor, init_index, ordinals: Vec::new(), traversal });
    }
    let (vendor, ordinals) =
        parse_gpus(devices).ok_or("--devices must be cpu, or GPUs of one vendor like metal:0 or cuda:0,cuda:1")?;
    if vendor != us::GPUVendor::Nvidia && traversal == us::Traversal::Scan {
        return Err(format!("USearch can't scan on {devices} yet, so add --traversal walk").into());
    }
    let executor =
        us::Executor::for_vram(&ordinals, None, 0).map_err(|error| format!("USearch can't open {devices}: {error}"))?;
    if us::Arena::new_in(&executor)?.describe()?.vendor != vendor {
        return Err(format!("USearch wasn't built for {devices}").into());
    }
    Ok(DeviceSetup { executor, init_index: us::DenseIndex::init_vram, ordinals, traversal })
}

/// Numbers all rows, to serve as their keys.
fn make_row_keys(count: usize) -> Vec<us::Key> {
    (0..count as u64).map(us::Key::from).collect()
}

/// Indexes rows under their row numbers.
fn index_stocks<Value: us::Element>(rows: &nk::Matrix<Value>, setup: &DeviceSetup) -> us::Result<us::DenseIndex> {
    let options = us::DenseOptions {
        dimensions: WINDOW_DAYS,
        metric: us::DenseMetric::Inner,
        quantization: Value::SCALAR,
        connectivity: GRAPH_CONNECTIVITY,
        ..us::DenseOptions::default()
    };
    let index = (setup.init_index)(&options, &setup.ordinals)?;
    index.on(&setup.executor).insert(&make_row_keys(rows.shape()[0]), rows)?;
    Ok(index)
}

/// Finds the closest rows to every query, except for the row with the same number.
fn find_neighbors_with_usearch<Value: us::Element>(
    index: &us::DenseIndex,
    queries: &nk::Matrix<Value>,
    setup: &DeviceSetup,
    arena: &mut us::Arena,
    neighbors: &mut [[usize; NEIGHBORS_PER_QUERY]],
) -> AnyResult<()> {
    let traversal = setup.traversal;
    let config =
        us::DenseSearchConfig { expansion_factor: GRAPH_EXPANSION, traversal, ..(NEIGHBORS_PER_QUERY + 1).into() };
    let matches = index.on(&setup.executor).search(queries, config, arena)?;
    for (query, (closest, found)) in neighbors.iter_mut().zip(matches.iter()?).enumerate() {
        let mut others = found.keys.iter().filter(|key| **key != us::Key::from(query as u64));
        for neighbor in closest {
            *neighbor = u64::try_from(*others.next().ok_or("Too few matches")?)? as usize;
        }
    }
    Ok(())
}

/// Keeps the columns of the highest products, except for one, in descending order.
fn select_highest_products<Product: PartialOrd + Copy>(products: &[Product], excluded: usize, closest: &mut [usize]) {
    let mut found = 0;
    for (begin, block) in (0..products.len()).step_by(64).zip(products.chunks(64)) {
        // Skipping whole blocks spares a branch per product, as few of them make it
        if found == closest.len() {
            let lowest = products[closest[found - 1]];
            if !block.iter().fold(false, |any, product| any | (*product > lowest)) {
                continue;
            }
        }
        for (column, product) in (begin..).zip(block) {
            let is_full = found == closest.len();
            if column == excluded || (is_full && *product <= products[closest[found - 1]]) {
                continue;
            }
            let place = closest[..found].partition_point(|other| products[*other] >= *product);
            found = closest.len().min(found + 1);
            closest[place..found].rotate_right(1);
            closest[place] = column;
        }
    }
}

/// Allocates what a block of queries needs to be multiplied by all rows.
fn allocate_product_block<Value: nk::StorageElement + Clone + Default>(
    rows: usize,
) -> Result<nk::Matrix<Value>, nk::Error> {
    nk::Matrix::full(&[QUERIES_PER_BLOCK, rows], Value::default())
}

/// Finds the closest rows to every query, except for the row with the same number, by multiplying
/// all pairs, one block of queries at a time.
fn find_neighbors_with_numkong<Value: Dots>(
    packed: &nk::DotsPackedMatrix<Value>,
    queries: &nk::Matrix<Value>,
    products: &mut nk::Matrix<Value::Accumulator>,
    neighbors: &mut [[usize; NEIGHBORS_PER_QUERY]],
) -> AnyResult<()>
where
    Value::Accumulator: PartialOrd + Copy,
{
    let count = queries.shape()[0];
    let mut neighbors = neighbors.iter_mut().enumerate();
    for begin in (0..count).step_by(QUERIES_PER_BLOCK) {
        let end = count.min(begin + QUERIES_PER_BLOCK);
        products.resize(&[end - begin, count])?;
        queries.view().slice((begin..end, ..))?.dots_packed_into(packed, products)?;
        for (products, (row, closest)) in products.axis_views(0)?.zip(&mut neighbors) {
            select_highest_products(products.as_contiguous_slice().ok_or(NOT_CONTIGUOUS)?, row, closest);
        }
    }
    Ok(())
}

/// Measures how often neighbors come from the same industry.
fn same_industry_share(neighbors: &[[usize; NEIGHBORS_PER_QUERY]], companies: &[Company]) -> f64 {
    let pairs =
        companies.iter().zip(neighbors).flat_map(|(company, others)| others.iter().map(move |row| (company, row)));
    let shared = pairs.filter(|(company, other)| companies[**other].industry == company.industry);
    shared.count() as f64 / neighbors.as_flattened().len() as f64
}

/// Measures which share of the exact neighbors is also among the approximate ones.
fn measure_neighbor_recall(
    approximate: &[[usize; NEIGHBORS_PER_QUERY]],
    exact: &[[usize; NEIGHBORS_PER_QUERY]],
) -> f64 {
    let queries = approximate.iter().zip(exact);
    let found = queries.flat_map(|(approximate, exact)| approximate.iter().filter(|row| exact.contains(row)));
    found.count() as f64 / exact.as_flattened().len() as f64
}

/// Averages the rank correlation of every leader with the followers matched to it.
fn average_rank_correlation(
    leaders: &nk::Matrix<i8>,
    followers: &nk::Matrix<i8>,
    neighbors: &[[usize; NEIGHBORS_PER_QUERY]],
) -> AnyResult<f64> {
    let ((leaders, _), (followers, _)) = (leaders.as_slice().as_chunks(), followers.as_slice().as_chunks());
    let mut total = 0.0;
    for (leader, matched) in leaders.iter().zip(neighbors) {
        for follower in matched {
            total += measure_rank_correlation(leader, &followers[*follower])?;
        }
    }
    Ok(total / neighbors.as_flattened().len() as f64)
}

/// Measures the rank correlation of two companies.
fn measure_rank_correlation(left: &[i8; WINDOW_DAYS], right: &[i8; WINDOW_DAYS]) -> Result<f64, nk::Error> {
    Ok(1.0 - f64::from(i8::angular(left, right)?))
}

/// Threads and memory to score one view after another.
struct ViewScorer<'a> {
    companies: &'a [Company],
    setup: &'a DeviceSetup,
    arena: us::Arena<'a>,
    exact: Vec<[usize; NEIGHBORS_PER_QUERY]>,
    approximate: Vec<[usize; NEIGHBORS_PER_QUERY]>,
}

impl<'a> ViewScorer<'a> {
    fn new(companies: &'a [Company], setup: &'a DeviceSetup) -> AnyResult<Self> {
        let [exact, approximate] =
            [vec![[0; NEIGHBORS_PER_QUERY]; companies.len()], vec![[0; NEIGHBORS_PER_QUERY]; companies.len()]];
        Ok(ViewScorer { companies, setup, arena: us::Arena::new_in(&setup.executor)?, exact, approximate })
    }

    /// Prints how often neighbors in one view share an industry, and how many USearch finds.
    fn print_scores<Value: Dots + us::Element>(
        &mut self,
        name: &str,
        rows: &nk::Matrix<Value>,
        products: &mut nk::Matrix<Value::Accumulator>,
    ) -> AnyResult<us::DenseIndex>
    where
        Value::Accumulator: PartialOrd + Copy,
    {
        find_neighbors_with_numkong(&nk::DotsPackedMatrix::new(rows)?, rows, products, &mut self.exact)?;
        let index = index_stocks(rows, self.setup)?;
        find_neighbors_with_usearch(&index, rows, self.setup, &mut self.arena, &mut self.approximate)?;
        // Idle threads would otherwise spin
        self.setup.executor.drain(us::Mood::Parked)?;

        let [exact, approximate] =
            [&self.exact, &self.approximate].map(|neighbors| 100.0 * same_industry_share(neighbors, self.companies));
        let recall = 100.0 * measure_neighbor_recall(&self.approximate, &self.exact);
        println!("{name:<34}{exact:>9.1}%{approximate:>9.1}%{recall:>9.1}%");
        Ok(index)
    }
}

/// Measures how often two random companies share an industry.
fn random_same_industry_share(companies: &[Company]) -> f64 {
    let mut sizes = HashMap::<u64, usize>::new();
    companies.iter().for_each(|company| *sizes.entry(company.industry).or_default() += 1);
    let pairs: usize = sizes.values().map(|size| size * (size - 1)).sum();
    pairs as f64 / (companies.len() * (companies.len() - 1)) as f64
}

/// Prints how often neighbors share an industry in every view, and keeps the last one, of ranks.
fn compare_price_views(
    history: &PriceHistory,
    ranks: &mut nk::Matrix<i8>,
    setup: &DeviceSetup,
) -> AnyResult<us::DenseIndex> {
    let chance = 100.0 * random_same_industry_share(&history.companies);
    println!("{:<34}{:>10}{:>10}{:>10}", "Same industry among 10 neighbors", "NumKong", "USearch", "Recall");
    println!("{:<34}{chance:>9.1}%{chance:>9.1}%", "Random pairs");

    let year = view_window_prices(&history.prices, history.prices.shape()[1])?;
    let mut rows = nk::Matrix::<f32>::zeros(ranks.shape())?;
    let mut narrowed = nk::Matrix::<nk::bf16>::zeros(ranks.shape())?;
    let mut products = allocate_product_block(history.companies.len())?;
    let mut scorer = ViewScorer::new(&history.companies, setup)?;
    fill_rows(year, rows.span(), fill_centered_prices)?;
    nk::cast(rows.as_slice(), narrowed.as_mut_slice())?;
    scorer.print_scores("Covariance of prices", &narrowed, &mut products)?;
    fill_rows(year, rows.span(), fill_normalized_returns)?;
    nk::cast(rows.as_slice(), narrowed.as_mut_slice())?;
    scorer.print_scores("Correlation of returns", &narrowed, &mut products)?;
    remove_market_average(rows.span())?;
    nk::cast(rows.as_slice(), narrowed.as_mut_slice())?;
    scorer.print_scores("Correlation without the market", &narrowed, &mut products)?;
    fill_rows(rows.view(), ranks.span(), rank_days_by_return)?;
    scorer.print_scores("Ranks without the market", ranks, &mut allocate_product_block(history.companies.len())?)
}

/// Prints how correlated the best leaders and followers of one year remain in the next one.
fn compare_trading_delays(
    prices: &nk::Matrix<f32>,
    next_followers: &nk::Matrix<i8>,
    max_delay_days: usize,
) -> AnyResult<()> {
    let (next_end, end) = (prices.shape()[1], prices.shape()[1] - WINDOW_DAYS);
    let shape = next_followers.shape();
    let mut returns = nk::Matrix::<f32>::zeros(shape)?;
    let [mut followers, mut leaders] = [nk::Matrix::<i8>::zeros(shape)?, nk::Matrix::<i8>::zeros(shape)?];
    let mut next_leaders = nk::Matrix::<i8>::zeros(shape)?;
    let mut neighbors = vec![[0; NEIGHBORS_PER_QUERY]; shape[0]];
    let mut products = allocate_product_block(shape[0])?;
    rank_window_without_market(prices, end, &mut returns, &mut followers)?;
    let packed = nk::DotsPackedMatrix::new(&followers)?;
    println!("\n{:<36}{:>10}{:>10}", "Rank correlation of 10 best matches", "That year", "Next year");
    for delay in 0..=max_delay_days {
        // Without a delay, both years are already ranked
        let (leaders, next_leaders) = if delay == 0 {
            (&followers, next_followers)
        } else {
            rank_window_without_market(prices, end - delay, &mut returns, &mut leaders)?;
            rank_window_without_market(prices, next_end - delay, &mut returns, &mut next_leaders)?;
            (&leaders, &next_leaders)
        };
        find_neighbors_with_numkong(&packed, leaders, &mut products, &mut neighbors)?;
        let found = average_rank_correlation(leaders, &followers, &neighbors)?;
        let kept = average_rank_correlation(next_leaders, next_followers, &neighbors)?;
        println!("Delay in trading days: {delay:<13}{found:>10.3}{kept:>10.3}");
    }
    Ok(())
}

/// Finds the row numbers of different tickers, or explains what is wrong with them.
fn find_portfolio_rows(portfolio: &str, companies: &[Company]) -> Result<Vec<usize>, String> {
    let (mut held, mut missing) = (Vec::new(), Vec::new());
    for ticker in portfolio.split_whitespace() {
        match companies.binary_search_by(|company| company.ticker.as_str().cmp(ticker)) {
            Ok(row) if held.contains(&row) => {}
            Ok(row) => held.push(row),
            Err(_) => missing.push(ticker),
        }
    }
    if !missing.is_empty() {
        return Err(format!("Missing {}, try again", missing.join(", ")));
    }
    if held.len() < 2 {
        return Err("Type at least two tickers".into());
    }
    Ok(held)
}

/// Asks for tickers until at least two different ones are known, or the input ends.
fn ask_for_portfolio(companies: &[Company]) -> AnyResult<Option<Vec<usize>>> {
    let mut line = String::new();
    loop {
        print!("\nType your tickers, like AAPL MSFT JPM BAC XOM CVX KO PEP: ");
        std::io::stdout().flush()?;
        line.clear();
        if std::io::stdin().read_line(&mut line)? == 0 {
            return Ok(None);
        }
        line.make_ascii_uppercase();
        match find_portfolio_rows(&line, companies) {
            Ok(held) => return Ok(Some(held)),
            Err(problem) => println!("{problem}"),
        }
    }
}

/// Prints how many unrelated stocks would swing as much as the average of all holdings.
fn print_portfolio_diversity(held: &[usize], history: &PriceHistory) -> AnyResult<()> {
    let year = view_window_prices(&history.prices, history.prices.shape()[1])?;
    let (mut returns, mut average) = ([0.0_f32; WINDOW_DAYS], [0.0_f64; WINDOW_DAYS]);
    for row in held {
        fill_normalized_returns(year.slice((*row, ..))?.as_contiguous_slice().ok_or(NOT_CONTIGUOUS)?, &mut returns)?;
        average.iter_mut().zip(&returns).for_each(|(total, value)| *total += f64::from(*value) / held.len() as f64);
    }
    // Averaging N unrelated rows of unit length leaves a vector with a squared length of 1 / N
    let unrelated = average.iter().map(|value| value * value).sum::<f64>().recip();
    let industries: HashSet<u64> = held.iter().map(|row| history.companies[*row].industry).collect();
    print!("{} holdings in {} industries ", held.len(), industries.len());
    println!("swing like {unrelated:.1} unrelated stocks\n");
    Ok(())
}

/// Finds the most correlated other holding.
fn find_closest_holding(row: usize, held: &[usize], ranks: &[[i8; WINDOW_DAYS]]) -> AnyResult<usize> {
    let (mut twin, mut highest) = (row, f64::NEG_INFINITY);
    for other in held.iter().filter(|other| **other != row) {
        let correlation = measure_rank_correlation(&ranks[row], &ranks[*other])?;
        if correlation > highest {
            (twin, highest) = (*other, correlation);
        }
    }
    Ok(twin)
}

/// Prints the closest other holding and the closest outside stocks for every holding.
fn print_closest_stocks(
    held: &[usize],
    ranks: &nk::Matrix<i8>,
    companies: &[Company],
    index: &us::DenseIndex,
    traversal: us::Traversal,
) -> AnyResult<()> {
    let is_outside = |key: us::Key| u64::try_from(key).is_ok_and(|row| !held.contains(&(row as usize)));
    let (ranks, _) = ranks.as_slice().as_chunks::<WINDOW_DAYS>();
    let mut arena = us::Arena::new()?;
    print!("{:<10}{:<18}", "Holding", "Closest holding");
    println!("Closest outside stocks, by rank correlation without the market");
    for row in held {
        let ranked = &ranks[*row];
        let predicate = Some(us::Predicate::each(&is_outside));
        let config = us::DenseSearchConfig { predicate, traversal, ..OUTSIDERS_PER_HOLDING.into() };
        let outsiders = index.search(&us::rows(ranked, WINDOW_DAYS)?, config, &mut arena)?.query(0)?;
        let twin = find_closest_holding(*row, held, ranks)?;
        let correlation = measure_rank_correlation(ranked, &ranks[twin])?;
        let twin = &companies[twin].ticker;
        print!("{:<10}{twin} {correlation:<width$.2}", companies[*row].ticker, width = 17 - twin.len().min(17));
        for (place, key) in outsiders.keys.iter().enumerate() {
            let outsider = u64::try_from(*key)? as usize;
            let correlation = measure_rank_correlation(ranked, &ranks[outsider])?;
            let separator = if place == 0 { "" } else { ", " };
            print!("{separator}{} {correlation:.2}", companies[outsider].ticker);
        }
        println!();
    }
    Ok(())
}

fn main() -> AnyResult<()> {
    let Arguments { stocks, equities, max_delay_days, devices, traversal, threads } = Arguments::parse();
    let setup = open_devices(&devices, traversal, threads)?;
    let companies = load_companies(&equities, &stocks)?;
    let calendar_text = map_file(&stocks.join(CALENDAR_TICKER).with_added_extension("csv"))?;
    // Enough for the returns of two windows, and for the longest delay before them
    let days = 2 * WINDOW_DAYS + max_delay_days + 1;
    // One day more than needed, as the oldest may be the header
    let mut calendar: Vec<&[u8]> = read_dates_and_closes(&calendar_text).map(|(date, _)| date).take(days + 1).collect();
    if calendar.len() <= days {
        return Err(format!("{CALENDAR_TICKER} has fewer than {days} days of prices, so lower --max-delay-days").into());
    }
    calendar.truncate(days);
    let threads = if threads == 0 { std::thread::available_parallelism()?.get() } else { threads };
    let mut pool = fu::ThreadPool::spawn(&fu::Topology::new()?, threads)?;
    let history = load_price_history(&stocks, &calendar, companies, &mut pool)?;
    drop(pool);
    let count = history.companies.len();
    let [first_date, last_date] = [str::from_utf8(calendar[WINDOW_DAYS - 1])?, str::from_utf8(calendar[0])?];
    println!("Comparing {count} companies from {first_date} to {last_date}\n");

    let mut ranks = nk::Matrix::<i8>::zeros(&[count, WINDOW_DAYS])?;
    let index = compare_price_views(&history, &mut ranks, &setup)?;
    compare_trading_delays(&history.prices, &ranks, max_delay_days)?;

    // Filters run on the CPU, so copy the index from wherever it was built
    let mut arena = us::Arena::new_in(&setup.executor)?;
    let index = us::DenseIndex::load_ram_buffer(index.on(&setup.executor).save_buffer(&mut arena)?.view()?)?;
    while let Some(held) = ask_for_portfolio(&history.companies)? {
        print_portfolio_diversity(&held, &history)?;
        print_closest_stocks(&held, &ranks, &history.companies, &index, setup.traversal)?;
    }
    Ok(())
}
