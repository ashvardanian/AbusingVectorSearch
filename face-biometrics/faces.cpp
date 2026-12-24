/**
 *  @file face-biometrics/faces.cpp
 *  @author Ash Vardanian
 *  @date December 23, 2026
 *  @brief Finds the person in a new photo among enrolled people, or says that they are a stranger.
 *
 *  - OpenCV finds the face and 5 landmarks on it with YuNet: the eyes, the tip of the nose and the
 *    corners of the mouth. It then turns the face upright.
 *  - ONNX Runtime embeds the upright faces with SFace, in batches on a GPU.
 *  - ForkUnion spreads the photos over threads, each with its own copy of the detector.
 *  - USearch keeps one @c f16 vector per enrolled photo, with the person as key.
 *  - The nearest enrolled photo names the person, unless it is farther than a threshold.
 *
 *  <tt>--features landmarks</tt> compares where the landmarks are instead of the embeddings, to see
 *  what a neural network adds. <tt>--traversal scan</tt> compares a face with every enrolled one,
 *  while @c walk follows a graph past most of them, for galleries too large to scan.
 *  <tt>--devices metal:0 --traversal walk</tt> embeds and searches on an Apple GPU, if configured
 *  with <tt>-D USEARCH_METAL_ARCH=all</tt>.
 *
 *  Scored on Labeled Faces in the Wild, where the second photo of a person called "somebody" is
 *  "somebody/somebody_0002.jpg". People with a single photo are strangers, never enrolled: half of
 *  them choose the threshold, half test it. Everyone else is enrolled by their first photos and
 *  looked up by their last one. Photos without a detected face count as failures to recognize a
 *  known person. The official pairs check the embeddings, as NumKong compares them directly, and
 *  SFace is known to tell 99.40% of them apart.
 *
 *  @code{.sh}
 *  cmake -B build_release && cmake --build build_release --target faces
 *  build_release/faces --photos lfw --pairs pairs.txt
 *  @endcode
 *
 *  @see Photos: https://ndownloader.figshare.com/files/5976018
 *  @see Pairs: https://ndownloader.figshare.com/files/5976006
 *  @see Models, under MIT and Apache 2.0: https://github.com/opencv/opencv_zoo
 */
#include <cmath>   // `std::hypot`, `std::sqrt`
#include <cstddef> // `std::byte`, `std::size_t`
#include <cstdint> // `std::uint64_t`
#include <cstdio>  // `std::fopen`, `std::fread`, `stderr`
#include <cstdlib> // `EXIT_SUCCESS`, `EXIT_FAILURE`

#include <algorithm>    // `std::ranges::sort`, `std::ranges::upper_bound`, `std::ranges::fold_left`
#include <array>        // `std::array`
#include <bit>          // `std::bit_cast`
#include <charconv>     // `std::from_chars`
#include <complex>      // `std::complex`, `std::norm`, `std::polar`, `std::arg`
#include <exception>    // `std::exception`
#include <filesystem>   // `std::filesystem::path`, `std::filesystem::recursive_directory_iterator`
#include <format>       // `std::format`
#include <functional>   // `std::plus`
#include <limits>       // `std::numeric_limits`
#include <memory>       // `std::unique_ptr`
#include <print>        // `std::println`
#include <ranges>       // `std::views::chunk_by`, `std::views::iota`, `std::views::transform`
#include <span>         // `std::span`
#include <stdexcept>    // `std::runtime_error`, `std::invalid_argument`
#include <string>       // `std::string`
#include <string_view>  // `std::string_view`
#include <system_error> // `std::errc`, `std::error_code`
#include <utility>      // `std::move`

#include <cxxopts.hpp>                // `cxxopts::Options`, `cxxopts::value`
#include <onnx/onnx_pb.h>             // `onnx::ModelProto`
#include <onnxruntime_cxx_api.h>      // `Ort::Session`, `Ort::Value`
#include <opencv2/core.hpp>           // `cv::Mat`, `cv::Ptr`, `cv::setNumThreads`
#include <opencv2/dnn.hpp>            // `cv::dnn::blobFromImage`
#include <opencv2/imgcodecs.hpp>      // `cv::imdecode`
#include <opencv2/objdetect/face.hpp> // `cv::FaceDetectorYN`, `cv::FaceRecognizerSF`

#include <forkunion/forkunion.hpp>     // `fu::pool_t`, `fu::topology_t`
#include <numkong/numkong.hpp>         // `nk::angular`, `nk::matrix`, `nk::enumerate`
#include <smashtable/basic_vector.hpp> // `st::vector`
#include <stringzilla/find.hpp>        // `sz::split`, `sz::partition`
#include <stringzilla/string.hpp>      // `sz::string_view_t`
#include <usearch/usearch.hpp>         // `us::dense_index_t`, `us::executor_t`, `us::arena_t`

namespace fs = std::filesystem;
namespace fu = ashvardanian::forkunion;
namespace nk = ashvardanian::numkong;
namespace st = ashvardanian::smashtable;
namespace sz = ashvardanian::stringzilla;
namespace us = unum::usearch;

using bytes_t = st::vector<std::byte>;
using bytes_view_t = std::span<std::byte const>;

/** Length of the vectors SFace produces. */
constexpr std::size_t embedding_dimensions_k = 128;

/** Width and height of the upright faces SFace takes. */
constexpr std::size_t upright_face_side_pixels_k = 112;

/** Faces a GPU embeds at once, while a CPU thread takes them one by one. */
constexpr std::size_t faces_per_gpu_batch_k = 8;

/** Found by YuNet, two coordinates each. */
constexpr std::size_t landmarks_per_face_k = 5;

/** Share of strangers we tolerate mistaking for an enrolled person. */
constexpr double tolerated_strangers_share_k = 0.01;

constexpr std::size_t verification_folds_k = 10;

constexpr std::uint64_t no_person_key_k = ~std::uint64_t {0};

constexpr double infinite_distance_k = std::numeric_limits<double>::infinity();

/** What faces are compared by. */
enum class face_features_t { embedding_k, landmarks_k };

/** What happened when a photo was described. */
enum class photo_outcome_t : unsigned char { failed_k, faceless_k, described_k };

/** One person's folder, and where their photos are in the album. */
struct person_t {
    std::string folder;
    std::size_t first_photo = 0;
    std::size_t photos_count = 0;

    std::size_t last_photo() const noexcept { return first_photo + photos_count - 1; }
};

/** Photos ordered by person, described by one row of @c vectors each, padded to whole batches. */
struct photo_album_t {
    st::vector<fs::path> photos;
    st::vector<person_t> people;
    st::vector<photo_outcome_t> outcomes;
    nk::matrix<nk::f32_t> vectors;
};

/** One thread's detector, which isn't safe to share, and the buffers it reuses. */
struct face_describer_t {
    cv::Ptr<cv::FaceDetectorYN> detector;

    /** Only turns faces upright, so all threads share it. */
    cv::Ptr<cv::FaceRecognizerSF const> aligner;
    bytes_t file;
    cv::Mat image, faces, upright;

    /** The axes are faces, channels, rows and columns. */
    nk::tensor<nk::f32_t, nk::aligned_allocator<nk::f32_t>, 4> batch;
};

/** The nearest enrolled person to a photo, or nobody. */
struct nearest_person_t {
    std::uint64_t person = no_person_key_k;
    double distance = infinite_distance_k;
};

/** Two photos of the official test, infinitely far apart if a face is missing. */
struct photo_pair_t {
    std::size_t first = 0;
    std::size_t second = 0;
    bool same_person = false;
    double distance = infinite_distance_k;
};

/** What runs SFace and the searches, both on the same devices. */
struct device_setup_t {
    Ort::Env environment {ORT_LOGGING_LEVEL_ERROR};

    /** One per device, shared by all threads. */
    st::vector<Ort::Session> sessions;
    std::size_t batch_size = 1;
    us::executor_t executor;
    us::dense_index_t index;
    usearch_traversal_t traversal = usearch_traversal_scan_k;
};

/** Throws the @p problem if a status of ForkUnion, NumKong or SmashTable reports a failure. */
template <typename status_type_>
void require(status_type_ const& status, char const* problem) noexcept(false) {
    if (failed(status)) throw std::runtime_error(problem);
}

void require(us::status_t status) noexcept(false) {
    if (status.failed()) throw std::runtime_error(status.note ? status.note : "USearch failed");
}

template <typename value_type_>
[[nodiscard]] value_type_ unwrap(us::expected<value_type_> result) noexcept(false) {
    auto& [value, status] = result;
    require(status);
    return std::move(value);
}

/** Reads a whole file into a reused buffer, answering if it could. */
[[nodiscard]] bool read_file(fs::path const& path, bytes_t& bytes) noexcept(false) {
    std::error_code error;
    std::size_t const size = fs::file_size(path, error);
    if (error || st::failed(bytes.resize(st::assume_uninitialized_t {}, size))) return false;
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> const file(std::fopen(path.string().c_str(), "rb"), &std::fclose);
    return file && std::fread(bytes.data(), 1, size, file.get()) == size;
}

[[nodiscard]] sz::string_view_t text_of(bytes_view_t bytes) noexcept {
    return {reinterpret_cast<char const*>(bytes.data()), bytes.size()};
}

/** Shows a table to USearch, whose own view it needs. */
[[nodiscard]] us::rows_view<float> rows_of(nk::matrix_view<nk::f32_t> rows) noexcept {
    return {&rows.data()->raw_, rows.extent(0), rows.extent(1), static_cast<std::size_t>(rows.stride_bytes(0))};
}

/** Shows a tensor to ONNX Runtime, which reads or fills it in place. */
template <std::size_t rank_>
[[nodiscard]] Ort::Value onnx_value_of(nk::tensor_span<nk::f32_t, rank_> tensor) noexcept(false) {
    std::array<std::int64_t, rank_> shape;
    for (auto const [axis, extent] : nk::enumerate(shape)) extent = static_cast<std::int64_t>(tensor.extent(axis));
    return Ort::Value::CreateTensor<float>(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault),
                                           &tensor.data()->raw_, tensor.numel(), shape.data(), shape.size());
}

[[nodiscard]] usearch_key_t key_of_person(std::uint64_t person) noexcept {
    return std::bit_cast<usearch_key_t>(std::array<std::uint64_t, 2> {person});
}

[[nodiscard]] std::uint64_t person_of_key(usearch_key_t key) noexcept {
    return std::bit_cast<std::array<std::uint64_t, 2>>(key).front();
}

[[nodiscard]] std::size_t parse_number(sz::string_view_t text) noexcept(false) {
    std::size_t number = 0;
    auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), number);
    if (error != std::errc {} || end != text.data() + text.size())
        throw std::invalid_argument(std::format("Expected a number, not \"{}\"", std::string_view {text}));
    return number;
}

#pragma region Devices

[[nodiscard]] std::size_t feature_dimensions(face_features_t features) noexcept {
    return features == face_features_t::embedding_k ? embedding_dimensions_k : landmarks_per_face_k * 2;
}

[[nodiscard]] usearch_traversal_t parse_traversal(sz::string_view_t name) noexcept(false) {
    if (name == "scan") return usearch_traversal_scan_k;
    if (name == "walk") return usearch_traversal_walk_k;
    throw std::invalid_argument("--traversal must be scan or walk");
}

constexpr char const* devices_problem_k = "--devices must be cpu, or GPUs of one vendor like metal:0 or cuda:0,cuda:1";

[[nodiscard]] usearch_gpu_vendor_t parse_gpu_vendor(sz::string_view_t name) noexcept(false) {
    if (name == "cuda") return usearch_gpu_vendor_nvidia_k;
    if (name == "metal") return usearch_gpu_vendor_apple_k;
    throw std::invalid_argument(devices_problem_k);
}

/** Loads SFace, making its weights constant and its batches @p batch_size faces large. */
[[nodiscard]] bytes_t load_sface(fs::path const& path, std::size_t batch_size) noexcept(false) {
    bytes_t bytes;
    onnx::ModelProto model;
    if (!read_file(path, bytes) || !model.ParseFromArray(bytes.data(), static_cast<int>(bytes.size())))
        throw std::runtime_error("Can't load the recognizer");
    onnx::GraphProto& graph = *model.mutable_graph();
    graph.mutable_input()->DeleteSubrange(1, graph.input_size() - 1); // what is listed as an input isn't constant
    for (onnx::ValueInfoProto* tensor : {graph.mutable_input(0), graph.mutable_output(0)})
        tensor->mutable_type()->mutable_tensor_type()->mutable_shape()->mutable_dim(0)->set_dim_value(
            static_cast<std::int64_t>(batch_size));
    require(bytes.resize(model.ByteSizeLong()), "Out of memory");
    if (!model.SerializeToArray(bytes.data(), static_cast<int>(bytes.size())))
        throw std::runtime_error("Can't prepare the recognizer");
    return bytes;
}

void add_sface_session(device_setup_t& setup, bytes_view_t network, Ort::SessionOptions& options) noexcept(false) {
    options.SetIntraOpNumThreads(1); // every photo already has its own thread
    require(setup.sessions.push_back(Ort::Session(setup.environment, network.data(), network.size(), options)),
            "Out of memory");
}

[[nodiscard]] device_setup_t open_cpu(fs::path const& recognizer, usearch_dense_metric_t metric, std::size_t dimensions,
                                      std::size_t threads) noexcept(false) {
    device_setup_t setup;
    setup.executor = unwrap(us::executor_t::for_ram({.threads = threads}));
    require(setup.executor.drain({.mood = usearch_mood_parked_k})); // or they spin while the photos are read
    setup.index = unwrap(us::dense_index_t::init_ram(
        {.metric = metric, .quantization = usearch_scalar_f16_k, .dimensions = dimensions}));
    Ort::SessionOptions options;
    add_sface_session(setup, load_sface(recognizer, setup.batch_size), options);
    return setup;
}

/** Opens GPUs of one vendor by names like "cuda:0,cuda:1", and only then loads SFace. */
[[nodiscard]] device_setup_t open_gpus(sz::string_view_t devices, fs::path const& recognizer,
                                       usearch_dense_metric_t metric, std::size_t dimensions) noexcept(false) {
    usearch_gpu_vendor_t const vendor = parse_gpu_vendor(sz::partition(devices, ":").before);
    st::vector<std::int32_t> ordinals;
    for (sz::string_view_t const device : sz::split(devices, ",")) {
        auto const parts = sz::partition(device, ":");
        if (parse_gpu_vendor(parts.before) != vendor) throw std::invalid_argument(devices_problem_k);
        std::size_t const ordinal = parts.after.empty() ? 0 : parse_number(parts.after);
        require(ordinals.push_back(static_cast<std::int32_t>(ordinal)), "Out of memory");
    }

    device_setup_t setup;
    setup.batch_size = faces_per_gpu_batch_k;
    usearch_vram_options_t const vram {.devices = ordinals.data(), .devices_count = ordinals.size()};
    auto [executor, status] = us::executor_t::for_vram({.vram = vram});
    if (status.failed())
        throw std::runtime_error(std::format("USearch can't open {}: {}", std::string_view {devices}, status.note));
    setup.executor = std::move(executor);
    us::arena_t const arena = unwrap(us::arena_t::make({.executor = setup.executor.handle()}));
    if (unwrap(arena.describe()).vendor != vendor)
        throw std::runtime_error(std::format("USearch wasn't built for {}", std::string_view {devices}));
    setup.index = unwrap(us::dense_index_t::init_vram(
        {.metric = metric, .quantization = usearch_scalar_f16_k, .dimensions = dimensions, .vram = vram}));

    bool const with_metal = vendor == usearch_gpu_vendor_apple_k;
    std::string_view const provider = with_metal ? "CoreMLExecutionProvider" : "CUDAExecutionProvider";
    if (!std::ranges::contains(Ort::GetAvailableProviders(), provider))
        throw std::runtime_error(std::format("ONNX Runtime wasn't built for {}", std::string_view {devices}));
    bytes_t const network = load_sface(recognizer, setup.batch_size);
    for (std::int32_t const ordinal : ordinals) {
        Ort::SessionOptions options;
        if (with_metal)
            options.AppendExecutionProvider("CoreML", {{"ModelFormat", "MLProgram"}, {"MLComputeUnits", "CPUAndGPU"}});
        else {
            OrtCUDAProviderOptions cuda;
            cuda.device_id = ordinal;
            options.AppendExecutionProvider_CUDA(cuda);
        }
        add_sface_session(setup, network, options);
    }
    return setup;
}

/** Puts SFace and an empty index on the CPU or GPUs that <tt>--devices</tt> names. */
[[nodiscard]] device_setup_t open_devices(cxxopts::ParseResult const& arguments,
                                          face_features_t features) noexcept(false) {
    std::string const& devices = arguments["devices"].as<std::string>();
    fs::path const recognizer = arguments["recognizer"].as<std::string>();
    usearch_traversal_t const traversal = parse_traversal(arguments["traversal"].as<std::string>());
    if (devices.starts_with("metal") && traversal == usearch_traversal_scan_k)
        throw std::invalid_argument(std::format("USearch can't scan on {} yet, so add --traversal walk", devices));
    usearch_dense_metric_t const metric = features == face_features_t::embedding_k ? usearch_dense_metric_angular_k
                                                                                   : usearch_dense_metric_euclidean_k;
    device_setup_t setup = devices == "cpu" ? open_cpu(recognizer, metric, feature_dimensions(features),
                                                       arguments["threads"].as<std::size_t>())
                                            : open_gpus(devices, recognizer, metric, feature_dimensions(features));
    setup.traversal = traversal;
    return setup;
}

#pragma endregion Devices

#pragma region Description

/** Finds the photos of every person, numbering people by the position of their folder. */
[[nodiscard]] photo_album_t list_photos(fs::path const& root, face_features_t features,
                                        std::size_t batch_size) noexcept(false) {
    photo_album_t album;
    for (fs::directory_entry const& entry :
         fs::recursive_directory_iterator(root, fs::directory_options::follow_directory_symlink)) {
        if (entry.path().extension() != ".jpg") continue;
        require(album.photos.push_back(fs::path {entry.path()}), "Out of memory");
    }
    std::ranges::sort(album.photos);

    auto const in_one_folder = [](fs::path const& first, fs::path const& second) noexcept(false) {
        return first.parent_path() == second.parent_path();
    };
    for (auto const photos : album.photos | std::views::chunk_by(in_one_folder))
        require(album.people.push_back({.folder = photos.front().parent_path().filename().string(),
                                        .first_photo = static_cast<std::size_t>(photos.data() - album.photos.data()),
                                        .photos_count = photos.size()}),
                "Out of memory");

    std::size_t const rows = fu::round_up_to_multiple(album.photos.size(), batch_size);
    auto [vectors, status] = nk::matrix<nk::f32_t>::zeros({rows, feature_dimensions(features)});
    require(status, "Out of memory");
    require(album.outcomes.resize(album.photos.size()), "Out of memory");
    album.vectors = std::move(vectors);
    return album;
}

/** Turns the @p face upright, and writes its red, green and blue planes straight into the batch. */
void write_upright_face(face_describer_t& describer, cv::Mat const& face, std::size_t place) noexcept(false) {
    describer.aligner->alignCrop(describer.image, face, describer.upright);
    std::array<int, 4> const shape {1, 3, upright_face_side_pixels_k, upright_face_side_pixels_k};
    cv::Mat planes(shape.size(), shape.data(), CV_32F, describer.batch.row(place).data());
    cv::dnn::blobFromImage(describer.upright, planes, 1, {}, {}, true);
}

/** Centers the landmarks, turns the eyes level, and scales the vector to unit length. */
void normalize_landmarks(cv::Mat const& face, nk::vector_span<nk::f32_t> vector) noexcept(false) {
    std::array<std::complex<float>, landmarks_per_face_k> points;
    for (auto const [point, place] : nk::enumerate(points)) {
        float const* coordinates = face.ptr<float>() + 4 + point * 2; // after the box
        place = {coordinates[0], coordinates[1]};
    }

    std::complex<float> const center = std::ranges::fold_left(points, std::complex<float> {}, std::plus {}) /
                                       static_cast<float>(landmarks_per_face_k);
    float squares = 0;
    for (std::complex<float> const& point : points) squares += std::norm(point - center);
    std::complex<float> const turn = std::polar(1 / std::sqrt(squares), -std::arg(points[1] - points[0]));
    for (auto const [point, place] : nk::enumerate(points)) {
        std::complex<float> const placed = (place - center) * turn;
        vector[point * 2] = nk::f32_t {placed.real()};
        vector[point * 2 + 1] = nk::f32_t {placed.imag()};
    }
}

/** Prepares or describes the most central face, as people in the background may be larger. */
[[nodiscard]] photo_outcome_t describe_face(face_describer_t& describer, fs::path const& photo,
                                            face_features_t features, nk::vector_span<nk::f32_t> vector,
                                            std::size_t place) noexcept(false) {
    if (!read_file(photo, describer.file)) return photo_outcome_t::failed_k;
    cv::Mat const encoded(1, static_cast<int>(describer.file.size()), CV_8U, describer.file.data());
    if (cv::imdecode(encoded, cv::IMREAD_COLOR, &describer.image).empty()) return photo_outcome_t::failed_k;

    describer.detector->setInputSize(describer.image.size());
    if (!describer.detector->detect(describer.image, describer.faces)) return photo_outcome_t::failed_k;
    if (describer.faces.empty()) return photo_outcome_t::faceless_k;

    cv::Point2f const middle(static_cast<float>(describer.image.cols) / 2,
                             static_cast<float>(describer.image.rows) / 2);
    auto offset_from_center = [&](int face) noexcept(false) {
        float const* box = describer.faces.ptr<float>(face); // left, top, width, height
        return std::hypot(box[0] + box[2] / 2 - middle.x, box[1] + box[3] / 2 - middle.y);
    };
    int const central = (std::ranges::min)(std::views::iota(0, describer.faces.rows), {}, offset_from_center);
    cv::Mat const face = describer.faces.row(central);
    if (features == face_features_t::embedding_k) write_upright_face(describer, face, place);
    else normalize_landmarks(face, vector);
    return photo_outcome_t::described_k;
}

/** Embeds a whole batch of faces, writing straight into their rows of @p vectors. */
void embed_faces(face_describer_t& describer, Ort::Session& session,
                 nk::matrix_span<nk::f32_t> vectors) noexcept(false) {
    char const *const input = "data", *const output = "fc1";
    Ort::Value const faces = onnx_value_of(describer.batch.span());
    Ort::Value embeddings = onnx_value_of(vectors);
    session.Run(Ort::RunOptions {}, &input, &faces, 1, &output, &embeddings, 1);
}

/** Describes all photos, failing if any can't be read. */
void describe_photos(photo_album_t& album, face_features_t features, device_setup_t& setup,
                     std::span<face_describer_t> describers, fu::pool_t& pool) noexcept(false) {
    auto const describe_batch = [&](std::size_t batch, fu::thread_in_domain_t at) noexcept {
        std::size_t const first = batch * setup.batch_size;
        std::size_t const last = (std::min)(first + setup.batch_size, album.photos.size());
        face_describer_t& describer = describers[at.thread];
        try {
            for (std::size_t const photo : std::views::iota(first, last))
                album.outcomes[photo] = describe_face(describer, album.photos[photo], features,
                                                      album.vectors.row(photo).as_vector(), photo - first);
            if (features == face_features_t::embedding_k)
                embed_faces(describer, setup.sessions[at.thread % setup.sessions.size()],
                            album.vectors[nk::range(first, first + setup.batch_size), nk::slice]);
        }
        catch (std::exception const&) {
            // Leaving a worker thread with an exception would end the process
            std::ranges::fill(std::span(album.outcomes).subspan(first, last - first), photo_outcome_t::failed_k);
        }
    };
    require(pool.for_n_dynamic(fu::div_ceil(album.photos.size(), setup.batch_size), describe_batch),
            "Can't use the threads");

    auto const failed = std::ranges::count(album.outcomes, photo_outcome_t::failed_k);
    if (failed) throw std::runtime_error(std::format("Can't read or describe {} photos", failed));
    std::println("Found no face in {} of {} photos of {} people",
                 std::ranges::count(album.outcomes, photo_outcome_t::faceless_k), album.photos.size(),
                 album.people.size());
}

#pragma endregion Description

#pragma region Identification

/** Stores the first photos of everyone with more than one, under their person, and counts them. */
[[nodiscard]] std::size_t enroll_people(device_setup_t const& setup, photo_album_t const& album,
                                        std::size_t photos_per_person) noexcept(false) {
    st::vector<usearch_key_t> keys;
    auto [vectors, status] = nk::matrix<nk::f32_t>::uninitialized({album.photos.size(), album.vectors.extent(1)});
    require(status, "Out of memory");
    for (auto const [number, person] : nk::enumerate(album.people)) {
        std::size_t const count = (std::min)(photos_per_person, person.photos_count - 1);
        for (std::size_t const photo : std::views::iota(person.first_photo, person.first_photo + count)) {
            if (album.outcomes[photo] != photo_outcome_t::described_k) continue;
            require(vectors.row(keys.size()).copy_from(album.vectors.row(photo)), "Can't copy a vector");
            require(keys.push_back(key_of_person(number)), "Out of memory");
        }
    }
    require(setup.index.on(setup.executor).insert<float>(keys, rows_of(vectors[nk::range(0, keys.size()), nk::slice])));
    return keys.size();
}

/** Finds the nearest enrolled person to every photo in the album. */
[[nodiscard]] st::vector<nearest_person_t> find_nearest_people(device_setup_t const& setup,
                                                               photo_album_t const& album) noexcept(false) {
    us::arena_t arena = unwrap(us::arena_t::make({.executor = setup.executor.handle()}));
    usearch_matches_view_t const matches = unwrap(
        setup.index.on(setup.executor)
            .search<float>(rows_of(album.vectors[nk::range(0, album.photos.size()), nk::slice]), 1, arena,
                           {.traversal = setup.traversal}));
    st::vector<nearest_person_t> nearest_people;
    require(nearest_people.resize(album.photos.size()), "Out of memory");
    for (auto const [photo, outcome] : nk::enumerate(album.outcomes)) {
        if (outcome != photo_outcome_t::described_k || !matches.counts[photo]) continue;
        nearest_people[photo] = {person_of_key(matches.keys[photo]), matches.scores[photo]};
    }
    return nearest_people;
}

void print_share(char const* what, std::size_t part, std::size_t whole) noexcept(false) {
    std::println("{:<42} {:>5} of {:>5}  {:6.2f}%", what, part, whole,
                 100 * static_cast<double>(part) / static_cast<double>(whole));
}

/** Prints how often known people are named and strangers are turned away. */
void score_identification(photo_album_t const& album, std::span<nearest_person_t const> nearest_people,
                          std::size_t enrolled) noexcept(false) {
    // Every other stranger chooses the threshold, and the rest test it
    st::vector<double> calibration, test;
    for (person_t const& person : album.people) {
        if (person.photos_count > 1) continue;
        st::vector<double>& half = calibration.size() == test.size() ? calibration : test;
        require(half.push_back(double {nearest_people[person.first_photo].distance}), "Out of memory");
    }
    if (test.empty()) throw std::runtime_error("At least two people must have a single photo");
    std::ranges::sort(calibration);
    double const threshold =
        calibration[static_cast<std::size_t>(static_cast<double>(calibration.size()) * tolerated_strangers_share_k)];
    std::println("Enrolled {} photos, accepting distances below {:.3f}", enrolled, threshold);

    std::size_t known = 0, ranked = 0, named = 0, misnamed = 0;
    for (auto const [number, person] : nk::enumerate(album.people)) {
        if (person.photos_count == 1) continue;
        nearest_person_t const nearest = nearest_people[person.last_photo()];
        bool const right = nearest.person == number, accepted = nearest.distance < threshold;
        ++known;
        ranked += right;
        named += right && accepted;
        misnamed += !right && accepted;
    }
    print_share("Known people ranked first", ranked, known);
    print_share("Known people ranked first and accepted", named, known);
    print_share("Known people accepted as somebody else", misnamed, known);
    auto const greeted = std::ranges::count_if(test, [&](double distance) { return distance < threshold; });
    print_share("Unseen strangers accepted as somebody", static_cast<std::size_t>(greeted), test.size());
}

#pragma endregion Identification

#pragma region Verification

/** Finds photo @p number of the person whose photos are in @p folder. */
[[nodiscard]] std::size_t locate_photo(photo_album_t const& album, std::string_view folder,
                                       sz::string_view_t number) noexcept(false) {
    person_t const* person = std::ranges::lower_bound(album.people, folder, {}, &person_t::folder);
    std::size_t const parsed = parse_number(number);
    if (person == album.people.end() || person->folder != folder || !parsed || parsed > person->photos_count)
        throw std::runtime_error("The pairs name a photo that isn't there");
    return person->first_photo + parsed - 1;
}

/** Reads tab-separated lines like "a 1 2" for one person, or "a 1 b 2" for two. */
[[nodiscard]] st::vector<photo_pair_t> read_photo_pairs(photo_album_t const& album,
                                                        fs::path const& path) noexcept(false) {
    bytes_t bytes;
    if (!read_file(path, bytes)) throw std::runtime_error("Can't read the pairs");
    st::vector<photo_pair_t> pairs;
    for (sz::string_view_t const line : sz::split(text_of(bytes), "\n")) {
        std::array<sz::string_view_t, 4> fields;
        std::size_t count = 0;
        for (sz::string_view_t const field : sz::split(line, "\t"))
            if (count != fields.size()) fields[count++] = field;
        auto const& [folder, number, other, other_number] = fields;
        if (count < 3) continue; // the first line holds the number of folds
        photo_pair_t pair {.first = locate_photo(album, folder, number), .same_person = count == 3};
        pair.second = pair.same_person ? locate_photo(album, folder, other) : locate_photo(album, other, other_number);
        require(pairs.push_back(std::move(pair)), "Out of memory");
    }
    return pairs;
}

/** Compares the faces of every pair. */
void compare_photo_pairs(photo_album_t const& album, std::span<photo_pair_t> pairs) noexcept(false) {
    for (photo_pair_t& pair : pairs) {
        if (album.outcomes[pair.first] != photo_outcome_t::described_k) continue;
        if (album.outcomes[pair.second] != photo_outcome_t::described_k) continue;
        auto const [distance, status] = nk::angular<nk::f32_t>(album.vectors.row(pair.first).as_vector(),
                                                               album.vectors.row(pair.second).as_vector());
        require(status, "NumKong can't compare two embeddings");
        pair.distance = static_cast<double>(distance);
    }
}

[[nodiscard]] std::size_t count_pairs_told_apart(std::span<photo_pair_t const> pairs, double threshold) noexcept {
    auto const told_apart = std::ranges::count_if(
        pairs, [&](photo_pair_t const& pair) { return (pair.distance < threshold) == pair.same_person; });
    return static_cast<std::size_t>(told_apart);
}

/** Prints the accuracy of the official test, choosing each fold's threshold on the other ones. */
void score_verification(std::span<photo_pair_t const> pairs) noexcept(false) {
    std::size_t const fold_size = pairs.size() / verification_folds_k;
    auto const count_in_fold = [&](std::size_t fold) noexcept {
        std::span<photo_pair_t const> const held_out = pairs.subspan(fold * fold_size, fold_size);
        auto told_apart_elsewhere = [&](double threshold) noexcept {
            return count_pairs_told_apart(pairs, threshold) - count_pairs_told_apart(held_out, threshold);
        };
        auto thresholds = std::views::iota(0, 1000) | std::views::transform([](int step) { return 1 - step / 1000.0; });
        return count_pairs_told_apart(held_out, (std::ranges::max)(thresholds, {}, told_apart_elsewhere));
    };
    std::size_t const told_apart = std::ranges::fold_left(
        std::views::iota(0uz, verification_folds_k) | std::views::transform(count_in_fold), 0uz, std::plus {});
    print_share("Official pairs told apart", told_apart, pairs.size());
}

#pragma endregion Verification

[[nodiscard]] cxxopts::Options describe_arguments() noexcept(false) {
    cxxopts::Options options("faces", "Find the person in a new photo, or say that they are a stranger.");
    cxxopts::OptionAdder add = options.add_options();
    add("photos", "Folder with one folder of photos per person", cxxopts::value<std::string>()->default_value("lfw"));
    add("pairs", "Official verification pairs, to also check the embeddings", cxxopts::value<std::string>());
    add("detector", "YuNet model", cxxopts::value<std::string>()->default_value("face_detection_yunet_2026may.onnx"));
    add("recognizer", "SFace model",
        cxxopts::value<std::string>()->default_value("face_recognition_sface_2021dec.onnx"));
    add("confidence", "Lowest detector score that counts as a face", cxxopts::value<float>()->default_value("0.6"));
    add("features", "What faces are compared by: embedding or landmarks",
        cxxopts::value<std::string>()->default_value("embedding"));
    add("photos-per-person", "Photos to enroll, keeping the last one out",
        cxxopts::value<std::size_t>()->default_value("1"));
    add("traversal", "How to find the nearest person: scan or walk",
        cxxopts::value<std::string>()->default_value("scan"));
    add("devices", "Where to embed and search: cpu, or GPUs like metal:0 or cuda:0,cuda:1",
        cxxopts::value<std::string>()->default_value("cpu"));
    add("threads", "CPU threads, or 0 for all cores", cxxopts::value<std::size_t>()->default_value("0"));
    add("help", "Print this message");
    return options;
}

[[nodiscard]] face_features_t parse_features(sz::string_view_t name) noexcept(false) {
    if (name == "embedding") return face_features_t::embedding_k;
    if (name == "landmarks") return face_features_t::landmarks_k;
    throw std::invalid_argument("--features must be embedding or landmarks");
}

/** Loads one copy of the detector on every thread of the @p pool. */
[[nodiscard]] st::vector<face_describer_t> make_face_describers(cxxopts::ParseResult const& arguments,
                                                                std::size_t batch_size,
                                                                fu::pool_t& pool) noexcept(false) {
    cv::setNumThreads(1); // every photo already has its own thread
    std::string const& detector = arguments["detector"].as<std::string>();
    float const confidence = arguments["confidence"].as<float>();
    cv::Ptr<cv::FaceRecognizerSF const> const aligner = cv::FaceRecognizerSF::create(
        arguments["recognizer"].as<std::string>(), "");
    st::vector<face_describer_t> describers;
    require(describers.resize(pool.threads_count()), "Out of memory");
    auto const load = [&](std::size_t thread) noexcept {
        try {
            auto [batch, status] = decltype(face_describer_t::batch)::zeros(
                {batch_size, 3, upright_face_side_pixels_k, upright_face_side_pixels_k});
            require(status, "Out of memory");
            describers[thread].batch = std::move(batch);
            describers[thread].aligner = aligner;
            describers[thread].detector = cv::FaceDetectorYN::create(detector, "", {}, confidence);
        }
        catch (std::exception const&) {
            describers[thread].detector.reset(); // reported after the join
        }
    };
    require(pool.for_threads(load), "Can't use the threads");
    if (std::ranges::any_of(describers, &cv::Ptr<cv::FaceDetectorYN>::empty, &face_describer_t::detector))
        throw std::runtime_error("Can't load the detector");
    return describers;
}

/** Lists and describes the photos, stopping its threads before USearch needs its own. */
[[nodiscard]] photo_album_t load_photo_album(cxxopts::ParseResult const& arguments, face_features_t features,
                                             device_setup_t& setup) noexcept(false) {
    photo_album_t album = list_photos(arguments["photos"].as<std::string>(), features, setup.batch_size);
    fu::topology_t topology;
    require(topology.harvest(), "Can't inspect the CPU");
    std::size_t const requested = arguments["threads"].as<std::size_t>();
    fu::pool_t pool;
    require(pool.spawn(topology, requested ? requested : topology.logical_cores_count(), fu::caller_inclusive_k),
            "Can't start the threads");
    st::vector<face_describer_t> describers = make_face_describers(arguments, setup.batch_size, pool);
    describe_photos(album, features, setup, describers, pool);
    return album;
}

void run(cxxopts::ParseResult const& arguments) noexcept(false) {
    face_features_t const features = parse_features(arguments["features"].as<std::string>());
    device_setup_t setup = open_devices(arguments, features);
    photo_album_t const album = load_photo_album(arguments, features, setup);
    if (arguments.count("pairs") && features == face_features_t::embedding_k) {
        st::vector<photo_pair_t> pairs = read_photo_pairs(album, arguments["pairs"].as<std::string>());
        compare_photo_pairs(album, pairs);
        score_verification(pairs);
    }
    std::size_t const enrolled = enroll_people(setup, album, arguments["photos-per-person"].as<std::size_t>());
    score_identification(album, find_nearest_people(setup, album), enrolled);
}

int main(int count, char** values) {
    try {
        cxxopts::Options options = describe_arguments();
        cxxopts::ParseResult const arguments = options.parse(count, values);
        if (arguments.count("help")) std::println("{}", options.help());
        else run(arguments);
        return EXIT_SUCCESS;
    }
    catch (std::exception const& error) {
        std::println(stderr, "{}", error.what());
        return EXIT_FAILURE;
    }
}
