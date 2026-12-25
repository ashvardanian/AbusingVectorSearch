/**
 *  @file sparse-matmul/matmul.cpp
 *  @author Ash Vardanian
 *  @date December 23, 2026
 *  @brief Multiplies two sparse matrices by walking a graph instead of comparing all rows.
 *
 *  The product is <tt>C = A · Bᵀ</tt>, with M rows in @c A, N rows in @c B, and K columns in both.
 *  The rows of @c A are queries, the rows of @c B are indexed, and every entry of @c C is the inner
 *  product of two rows. The graph discovers which entries of @c C are worth computing:
 *
 *  - NumKong intersects two sorted rows of @c u16 columns, summing the products of the @c bf16
 *    weights they share, with the best kernel for the CPU it runs on.
 *  - USearch links the rows of @c B by that metric, and hands every product a walk computes to a
 *    fold, not only the largest ones.
 *  - ForkUnion spreads the rows over threads, both to build the graph and to multiply.
 *
 *  The exact product comes from Gustavson's algorithm, which only visits the rows of @c B sharing a
 *  column with a row of @c A. Compare the share of ‖C‖² a walk captures with the share of @c C it
 *  computes, as random sampling would capture just as much as it computes.
 *
 *  Expects unpacked CSR files of the BigANN sparse track, like SPLADE embeddings of MS MARCO, which
 *  are free for non-commercial use.
 *
 *  @code{.sh}
 *  cmake -B build_release && cmake --build build_release --target matmul
 *  build_release/matmul --left queries.dev.csr --right base_small.csr --expansion 16,32,64
 *  @endcode
 *
 *  @see Rows of B: https://storage.googleapis.com/ann-challenge-sparse-vectors/csr/base_small.csr.gz
 *  @see Rows of A: https://storage.googleapis.com/ann-challenge-sparse-vectors/csr/queries.dev.csr.gz
 */
#include <cstddef> // `std::size_t`
#include <cstdint> // `std::int32_t`, `std::uint32_t`
#include <cstdio>  // `std::fopen`, `std::fread`, `stderr`
#include <cstdlib> // `EXIT_SUCCESS`, `EXIT_FAILURE`

#include <algorithm>  // `std::ranges::partial_sort_copy`, `std::ranges::adjacent_find`, `std::ranges::min`
#include <array>      // `std::array`
#include <chrono>     // `std::chrono::steady_clock`
#include <exception>  // `std::exception`
#include <filesystem> // `std::filesystem::path`
#include <functional> // `std::greater`, `std::greater_equal`
#include <limits>     // `std::numeric_limits`
#include <memory>     // `std::unique_ptr`
#include <numeric>    // `std::iota`, `std::partial_sum`
#include <print>      // `std::print`, `std::println`
#include <ranges>     // `std::views::iota`, `std::views::take`, `std::views::zip`
#include <span>       // `std::span`
#include <stdexcept>  // `std::runtime_error`
#include <string>     // `std::string`
#include <vector>     // `std::vector`

#include <cxxopts.hpp> // `cxxopts::Options`, `cxxopts::value`

#include <forkunion/forkunion.hpp>     // `fu::pool_t`, `fu::topology_t`
#include <forkunion/types.hpp>         // `fu::failed`, `fu::div_ceil`, `fu::standard_yield_t`
#include <numkong/capabilities.h>      // `nk_capability_t`
#include <numkong/cast.hpp>            // `nk::cast`
#include <numkong/devices.hpp>         // `nk::default_capabilities`
#include <numkong/sparse.hpp>          // `nk::sparse_dot`
#include <numkong/tensor.hpp>          // `nk::matrix`
#include <numkong/types.hpp>           // `nk::bf16_t`, `nk::status_t`
#include <smashtable/basic_vector.hpp> // `st::vector`
#include <usearch/basic/ram_index.hpp> // `us::basic::ram_index`
#include <usearch/utilities/types.hpp> // `us::util::failed`, `us::util::walk_demand_t`

namespace fs = std::filesystem;
namespace fu = ashvardanian::forkunion;
namespace nk = ashvardanian::numkong;
namespace st = ashvardanian::smashtable;
namespace us = unum::usearch;

using steady_clock_t = std::chrono::steady_clock;
using time_point_t = steady_clock_t::time_point;
using file_t = std::unique_ptr<std::FILE, decltype([](std::FILE* file) noexcept { std::fclose(file); })>;

/** Entries of each row of @c C compared with the largest exact ones. */
constexpr std::size_t largest_entries_per_row_k = 10;

/** Throws the @p problem if a status of any library reports a failure. */
template <typename status_type_>
void require(status_type_ const& status, char const* problem) noexcept(false) {
    if (failed(status)) throw std::runtime_error(problem);
}

#pragma region Matrices

/** Entries of a row: <tt>weights[i]</tt> is in column <tt>columns[i]</tt>, and columns ascend. */
struct sparse_row_t {
    std::span<nk::u16_t const> columns;
    std::span<nk::bf16_t const> weights;
};

/**
 *  @brief Compressed sparse rows, with up to 65,536 columns to fit their numbers in 16 bits.
 *
 *  Row @c i spans positions from <tt>offsets[i]</tt> up to <tt>offsets[i + 1]</tt> of @c columns
 *  and @c weights. Columns strictly ascend within a row, as NumKong's intersections need, which
 *  @c read_matrix checks.
 */
struct sparse_matrix_t {
    std::size_t columns_count = 0;
    st::vector<std::size_t> offsets;
    st::vector<nk::u16_t> columns;
    st::vector<nk::bf16_t> weights;

    std::size_t rows_count() const noexcept { return offsets.size() - 1; }
    double density() const noexcept {
        return static_cast<double>(columns.size()) / static_cast<double>(rows_count() * columns_count);
    }
    sparse_row_t row(std::size_t index) const noexcept { return {slice(columns, index), slice(weights, index)}; }

    /** The part of @p values, one for every entry of the matrix, that belongs to a row. */
    template <typename value_type_>
    std::span<value_type_ const> slice(st::vector<value_type_> const& values, std::size_t index) const noexcept {
        return std::span(values).subspan(offsets[index], offsets[index + 1] - offsets[index]);
    }
};

/** An entry of a column, with its weight widened for summation. */
struct posting_t {
    std::uint32_t row;
    nk::f32_t weight;
};

/** The same layout by columns, with rows and weights interleaved, and ascending rows. */
struct transposed_matrix_t {
    st::vector<std::size_t> offsets;
    st::vector<posting_t> postings;

    std::span<posting_t const> column(std::size_t index) const noexcept {
        return std::span(postings).subspan(offsets[index], offsets[index + 1] - offsets[index]);
    }
};

template <typename value_type_>
void resize(st::vector<value_type_>& values, std::size_t count) noexcept(false) {
    require(values.resize(count), "Out of memory");
}

template <typename value_type_>
void read_values(file_t const& file, std::span<value_type_> values) noexcept(false) {
    if (!file || std::fread(values.data(), sizeof(value_type_), values.size(), file.get()) != values.size())
        throw std::runtime_error("The matrix is missing or too short");
}

/** Fills @p values with narrower copies of the file's, never holding all the wide ones. */
template <typename stored_type_, typename value_type_, typename narrow_type_>
void read_narrowed(file_t const& file, std::span<value_type_> values, narrow_type_ narrow) noexcept(false) {
    std::array<stored_type_, 4096> buffer;
    while (!values.empty()) {
        std::span<stored_type_> const stored = std::span(buffer).first((std::min)(buffer.size(), values.size()));
        read_values(file, stored);
        narrow(stored, values.first(stored.size()));
        values = values.subspan(stored.size());
    }
}

/** Reads 64-bit sizes and row offsets, then @c i32 columns and @c f32 weights, narrowing both. */
[[nodiscard]] sparse_matrix_t read_matrix(fs::path const& path) noexcept(false) {
    file_t const file {std::fopen(path.string().c_str(), "rb")};
    std::array<std::size_t, 3> sizes;
    read_values<std::size_t>(file, sizes);
    auto const [rows_count, columns_count, entries_count] = sizes;
    if (!rows_count || rows_count > (std::numeric_limits<std::uint32_t>::max)())
        throw std::runtime_error("Row numbers must fit in 32 bits");
    if (!columns_count || columns_count > 65536) throw std::runtime_error("Column numbers must fit in 16 bits");

    sparse_matrix_t matrix;
    matrix.columns_count = columns_count;
    resize(matrix.offsets, rows_count + 1);
    resize(matrix.columns, entries_count);
    resize(matrix.weights, entries_count);
    read_values(file, std::span(matrix.offsets));
    read_narrowed<std::int32_t>(file, std::span(matrix.columns), [&](auto stored, auto columns) noexcept(false) {
        for (auto [column, narrowed] : std::views::zip(stored, columns)) {
            if (column < 0 || static_cast<std::size_t>(column) >= matrix.columns_count)
                throw std::runtime_error("The matrix has columns out of range");
            narrowed = nk::u16_t {static_cast<std::uint16_t>(column)};
        }
    });
    read_narrowed<nk::f32_t>(file, std::span(matrix.weights), [](auto stored, auto weights) noexcept(false) {
        require(nk::cast<nk::f32_t, nk::bf16_t>(stored, weights), "Can't narrow the weights");
    });
    if (matrix.offsets.front() != 0 || matrix.offsets.back() != entries_count ||
        !std::ranges::is_sorted(matrix.offsets))
        throw std::runtime_error("The matrix has invalid row offsets");
    auto const has_disorder = [&](std::size_t row) noexcept {
        std::span<nk::u16_t const> const columns = matrix.row(row).columns;
        return std::ranges::adjacent_find(columns, std::greater_equal {}) != columns.end();
    };
    if (std::ranges::any_of(std::views::iota(0uz, matrix.rows_count()), has_disorder))
        throw std::runtime_error("The matrix has unsorted or repeated columns in a row");
    return matrix;
}

[[nodiscard]] st::vector<nk::f32_t> widen_weights(std::span<nk::bf16_t const> weights) noexcept(false) {
    st::vector<nk::f32_t> widened;
    resize(widened, weights.size());
    require(nk::cast<nk::bf16_t, nk::f32_t>(weights, widened), "Can't widen the weights");
    return widened;
}

[[nodiscard]] transposed_matrix_t transpose_matrix(sparse_matrix_t const& matrix) noexcept(false) {
    // One extra offset, so filling a column through the next one's offset leaves its own in place
    transposed_matrix_t transposed;
    resize(transposed.offsets, matrix.columns_count + 2);
    resize(transposed.postings, matrix.columns.size());
    st::vector<nk::f32_t> const weights = widen_weights(matrix.weights);
    for (nk::u16_t const column : matrix.columns) ++transposed.offsets[static_cast<std::size_t>(column) + 2];
    std::partial_sum(transposed.offsets.begin(), transposed.offsets.end(), transposed.offsets.begin());
    for (std::uint32_t const index : std::views::iota(0u, static_cast<std::uint32_t>(matrix.rows_count()))) {
        for (auto const [column, weight] : std::views::zip(matrix.row(index).columns, matrix.slice(weights, index)))
            transposed.postings[transposed.offsets[static_cast<std::size_t>(column) + 1]++] = {index, weight};
    }
    return transposed;
}

#pragma endregion Matrices

#pragma region Products

/** What one thread learned about its rows of @c C, on its own cache lines. */
struct alignas(fu::default_alignment_k) product_report_t {
    double squares = 0;
    std::size_t nonzeros = 0;
    std::size_t distances = 0;
    std::size_t matches = 0;

    void add(std::span<nk::f32_t const> products) noexcept {
        for (nk::f32_t const entry : products) {
            double const product = static_cast<double>(entry);
            squares += product * product;
            nonzeros += std::size_t {product != 0};
        }
    }

    /** Receives every product a walk computes; the metric negated them, which squares ignore. */
    us::util::walk_demand_t absorb(std::span<std::uint32_t const>, std::span<nk::f32_t const> products) noexcept {
        add(products);
        return us::util::walk_demand_t::continue_k;
    }

    void join(product_report_t const& other) noexcept {
        squares += other.squares;
        nonzeros += other.nonzeros;
        distances += other.distances;
        matches += other.matches;
    }
};

struct exact_product_t {
    product_report_t report;

    /** Rows of @c B behind the @c largest_entries_per_row_k largest entries of each row of @c C. */
    nk::matrix<nk::u32_t> top_rows;
};

template <typename scalar_type_>
[[nodiscard]] nk::matrix<scalar_type_> make_matrix(std::size_t rows, std::size_t columns) noexcept(false) {
    auto [made, status] = nk::matrix<scalar_type_>::zeros({rows, columns});
    require(status, "Out of memory");
    return std::move(made);
}

/** Views a row of a matrix as a standard range. */
template <typename matrix_type_>
[[nodiscard]] auto row_of(matrix_type_& rows, std::size_t row) noexcept {
    return std::span(rows.row(row).data(), rows.extent(1));
}

/** Fills a whole row of @c C, adding up the rows of @p b sharing each of the @p columns. */
void multiply_row(std::span<nk::u16_t const> columns, std::span<nk::f32_t const> weights, transposed_matrix_t const& b,
                  std::span<nk::f32_t> products) noexcept {
    std::ranges::fill(products, nk::f32_t {});
    for (auto const [column, weight] : std::views::zip(columns, weights))
        for (posting_t const posting : b.column(column)) products[posting.row] += weight * posting.weight;
}

/** Writes the positions of the largest @p products into @p top_rows, in descending order. */
void find_largest_products(std::span<nk::f32_t const> products, std::span<nk::u32_t> top_rows) noexcept {
    auto const product_of = [&](std::uint32_t row) noexcept { return products[row]; };
    std::ranges::partial_sort_copy(std::views::iota(0u, static_cast<std::uint32_t>(products.size())), top_rows,
                                   std::greater {}, product_of, product_of);
}

/** Multiplies by @p b already @p transposed. */
[[nodiscard]] exact_product_t multiply_every_match(sparse_matrix_t const& a, sparse_matrix_t const& b,
                                                   transposed_matrix_t const& transposed,
                                                   fu::pool_t& pool) noexcept(false) {
    st::vector<nk::f32_t> const weights = widen_weights(a.weights);
    exact_product_t product {{}, make_matrix<nk::u32_t>(a.rows_count(), largest_entries_per_row_k)};
    nk::matrix<nk::f32_t> products = make_matrix<nk::f32_t>(pool.threads_count(), b.rows_count());
    st::vector<product_report_t> reports;
    resize(reports, pool.threads_count());

    auto const multiply = [&](std::size_t row, fu::thread_in_domain_t at) noexcept {
        std::span<nk::f32_t> const thread_products = row_of(products, at.thread);
        product_report_t& report = reports[at.thread];
        multiply_row(a.row(row).columns, a.slice(weights, row), transposed, thread_products);
        report.add(thread_products);
        report.distances += thread_products.size();
        report.matches += largest_entries_per_row_k;
        find_largest_products(thread_products, row_of(product.top_rows, row));
    };
    require(pool.for_n_dynamic(a.rows_count(), multiply), "Can't use the threads");
    for (product_report_t const& report : reports) product.report.join(report);
    return product;
}

#pragma endregion Products

#pragma region Graph

/** Scores rows by their negated inner products, so that the largest entries of @c C are nearest. */
struct sparse_dot_metric_t {
    sparse_row_t query;

    /** Rows waiting to be scored; USearch drains a full array before pushing more. */
    std::array<sparse_row_t, 64> staged;
    std::size_t staged_count = 0;

    /** Resolved once, as rows are too short to ask the CPU about its features for each. */
    nk_capability_t capabilities = nk::default_capabilities();

    /** The first failure of the kernel, checked once all threads join. */
    nk::status_t status = nk::status_t::success_k;

    void reset(sparse_row_t row) noexcept {
        query = row;
        staged_count = 0;
    }
    us::basic::metric_staging_t push(sparse_row_t row) noexcept {
        if (staged_count == staged.size()) return us::basic::metric_staging_t::refused_k;
        staged[staged_count++] = row;
        return us::basic::metric_staging_t::staged_k;
    }
    void drain(std::span<nk::f32_t> distances, nk::f32_t) noexcept {
        for (auto [row, distance] : std::views::zip(std::span(staged).first(staged_count), distances)) {
            nk::f32_t product;
            nk::status_t const computed = nk::sparse_dot(query.columns.data(), row.columns.data(), query.weights.data(),
                                                         row.weights.data(), query.columns.size(), row.columns.size(),
                                                         &product, capabilities);
            distance = nk::failed(computed) ? nk::f32_t::finite_max() : -product;
            if (nk::succeeded(status)) status = computed;
        }
        staged_count = 0;
    }
};

/** The graph over views of the rows of @c B, with row numbers as keys. Waiting threads yield. */
using sparse_index_t =
    us::basic::ram_index<sparse_row_t, std::uint32_t, std::uint32_t, nk::f32_t, fu::standard_yield_t>;

/** What one thread reuses between walks. */
struct graph_worker_t {
    sparse_index_t::traversal_context_t context;
    sparse_dot_metric_t metric;
    product_report_t report;

    /** The first failure of a walk, checked once all threads join. */
    us::util::status_t status;

    void note(us::util::status_t latest) noexcept {
        if (us::util::succeeded(status)) status = latest;
    }
};

/** Throws the first failure that any of the @p workers kept. */
void check_workers(std::span<graph_worker_t const> workers) noexcept(false) {
    for (graph_worker_t const& worker : workers) {
        require(worker.metric.status, "Can't multiply sparse rows");
        require(worker.status, "Can't walk the graph");
    }
}

/** Links the rows of @p b, which must outlive the @p index viewing them. */
void link_rows_into_graph(sparse_index_t& index, sparse_matrix_t const& b, std::span<graph_worker_t> workers,
                          fu::pool_t& pool) noexcept(false) {
    require(index.reserve(b.rows_count()).status, "Can't reserve the index");

    // Batches end in the order they start, so tiny ones would leave threads waiting for each other
    constexpr std::size_t batch_k = 64;
    auto const insert = [&](std::size_t batch, fu::thread_in_domain_t at) noexcept {
        std::size_t const first = batch * batch_k, count = (std::min)(batch_k, b.rows_count() - first);
        std::array<sparse_row_t, batch_k> rows;
        std::array<std::uint32_t, batch_k> keys;
        std::iota(keys.begin(), keys.end(), static_cast<std::uint32_t>(first));
        std::ranges::transform(std::span(keys).first(count), rows.begin(),
                               [&](std::uint32_t key) noexcept { return b.row(key); });
        graph_worker_t& worker = workers[at.thread];
        worker.note(
            index.insert(std::span(rows).first(count), std::span(keys).first(count), worker.metric, {}, worker.context)
                .status);
    };
    require(pool.for_n_dynamic(fu::div_ceil(b.rows_count(), batch_k), insert), "Can't use the threads");
    check_workers(workers);
}

/** Walks the graph for one row of @c C, counting how many of its @p top_rows the walk found. */
void walk_graph_for_row(sparse_index_t& index, sparse_row_t row, std::size_t expansion,
                        std::span<nk::u32_t const> top_rows, graph_worker_t& worker) noexcept {
    auto const [found, status] = index.search<us::util::synchronization_t::immutable_k>(row, worker.report, {expansion},
                                                                                        worker.metric, worker.context);
    worker.note(status);
    if (us::util::failed(status)) return;
    worker.report.distances += found.telemetry.computed_distances;
    auto const is_among_largest = [&](sparse_index_t::scored_node_t const result) noexcept {
        return std::ranges::contains(top_rows, nk::u32_t {index.key_of(result.node_id).value});
    };
    worker.report.matches += static_cast<std::size_t>(std::ranges::count_if(
        worker.context.results | std::views::take((std::min)(found.count, largest_entries_per_row_k)),
        is_among_largest));
}

[[nodiscard]] product_report_t multiply_through_graph(sparse_matrix_t const& a, sparse_index_t& index,
                                                      std::size_t expansion, nk::matrix<nk::u32_t> const& top_rows,
                                                      std::span<graph_worker_t> workers,
                                                      fu::pool_t& pool) noexcept(false) {
    for (graph_worker_t& worker : workers) worker.report = {};
    auto const sample = [&](std::size_t row, fu::thread_in_domain_t at) noexcept {
        walk_graph_for_row(index, a.row(row), expansion, row_of(top_rows, row), workers[at.thread]);
    };
    require(pool.for_n_dynamic(a.rows_count(), sample), "Can't use the threads");
    check_workers(workers);
    product_report_t total;
    for (graph_worker_t const& worker : workers) total.join(worker.report);
    return total;
}

#pragma endregion Graph

#pragma region Program

[[nodiscard]] double seconds_since(time_point_t start) noexcept {
    return std::chrono::duration<double>(steady_clock_t::now() - start).count();
}

void start_threads(fu::pool_t& pool, std::size_t threads) noexcept(false) {
    fu::topology_t topology;
    require(topology.harvest(), "Can't inspect the CPU");
    if (!threads) threads = topology.logical_cores_count();
    require(pool.spawn(topology, threads, fu::caller_inclusive_k), "Can't start the threads");
}

void check_shapes(sparse_matrix_t const& a, sparse_matrix_t const& b) noexcept(false) {
    if (a.columns_count != b.columns_count) throw std::runtime_error("Matrices must have equally many columns");
    if (b.rows_count() < largest_entries_per_row_k) throw std::runtime_error("The right matrix has too few rows");
}

void print_shapes(sparse_matrix_t const& a, sparse_matrix_t const& b, product_report_t const& exact) noexcept(false) {
    double const pairs = static_cast<double>(a.rows_count() * b.rows_count());
    std::println("M = {}, N = {}, K = {}", a.rows_count(), b.rows_count(), b.columns_count);
    std::println("Density: A {:.3f}%, B {:.3f}%, C {:.1f}%", a.density() * 100, b.density() * 100,
                 static_cast<double>(exact.nonzeros) / pairs * 100);
}

/** Ends a line of the table, relative to the @p exact product of @p rows by @p columns. */
void print_product(product_report_t const& product, product_report_t const& exact, std::size_t rows,
                   std::size_t columns, double seconds) noexcept(false) {
    double const rows_multiplied = static_cast<double>(rows);
    double const distances_per_row = static_cast<double>(product.distances) / rows_multiplied;
    double const recall = static_cast<double>(product.matches) / static_cast<double>(rows * largest_entries_per_row_k);
    std::println("{:>12.0f}{:>11.2f}%{:>12.1f}%{:>14.1f}%{:>10.0f}", distances_per_row,
                 100 * distances_per_row / static_cast<double>(columns), 100 * recall,
                 100 * product.squares / exact.squares, rows_multiplied / seconds);
}

int main(int argc, char** argv) try {
    cxxopts::Options options("matmul", "Multiply sparse matrices by walking a graph");
    cxxopts::OptionAdder add_option = options.add_options();
    add_option("left", "CSR file with A", cxxopts::value<std::string>()->default_value("queries.dev.csr"));
    add_option("right", "CSR file with B", cxxopts::value<std::string>()->default_value("base_small.csr"));
    add_option("expansion", "Lengths of the walks, separated by commas",
               cxxopts::value<std::vector<std::size_t>>()->default_value("16,32,64,128,256,512"));
    add_option("threads", "CPU threads, 0 for all cores", cxxopts::value<std::size_t>()->default_value("0"));
    add_option("help", "Print this help");
    cxxopts::ParseResult const arguments = options.parse(argc, argv);
    if (arguments.count("help")) {
        std::println("{}", options.help());
        return EXIT_SUCCESS;
    }
    std::vector<std::size_t> const expansions = arguments["expansion"].as<std::vector<std::size_t>>();
    if ((std::ranges::min)(expansions) == 0) throw std::runtime_error("--expansion must be above zero");

    sparse_matrix_t const a = read_matrix(arguments["left"].as<std::string>());
    sparse_matrix_t const b = read_matrix(arguments["right"].as<std::string>());
    check_shapes(a, b);
    fu::pool_t pool;
    start_threads(pool, arguments["threads"].as<std::size_t>());

    time_point_t start = steady_clock_t::now();
    transposed_matrix_t const transposed = transpose_matrix(b);
    double const transposed_seconds = seconds_since(start);
    start = steady_clock_t::now();
    exact_product_t const exact = multiply_every_match(a, b, transposed, pool);
    double const exact_seconds = seconds_since(start);
    print_shapes(a, b, exact.report);

    st::vector<graph_worker_t> workers;
    resize(workers, pool.threads_count());
    sparse_index_t index;
    start = steady_clock_t::now();
    link_rows_into_graph(index, b, workers, pool);
    double const built_seconds = seconds_since(start);
    std::println("Transposed B in {:.2f} s, and built the graph in {:.1f} s on {} threads\n", transposed_seconds,
                 built_seconds, pool.threads_count());

    std::println("Way                  Entries/row  Computed C  Ten largest  Captured ‖C‖²    Rows/s");
    std::print("{:<20}", "Gustavson");
    print_product(exact.report, exact.report, a.rows_count(), b.rows_count(), exact_seconds);
    for (std::size_t const expansion : expansions) {
        start = steady_clock_t::now();
        product_report_t const sampled = multiply_through_graph(a, index, expansion, exact.top_rows, workers, pool);
        std::print("USearch, walk {:<6}", expansion);
        print_product(sampled, exact.report, a.rows_count(), b.rows_count(), seconds_since(start));
    }
    return EXIT_SUCCESS;
}
catch (std::exception const& error) {
    std::println(stderr, "{}", error.what());
    return EXIT_FAILURE;
}

#pragma endregion Program
