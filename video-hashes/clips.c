/**
 *  @file video-hashes/clips.c
 *  @author Ash Vardanian
 *  @date December 24, 2026
 *  @brief Finds the video a short clip was cut from, even if it was cropped, captioned, compressed
 *      or sped up.
 *
 *  Mirrors @c clips.py in C23 with the extensions that GCC and Clang share, and no neural network:
 *
 *  - FFmpeg decodes the videos, crops every frame to 6 views, and shrinks each to 8x8 gray pixels.
 *  - Every pixel is compared to its neighbors: +1 if the next one is brighter, -1 if darker, 0 if
 *    the same.
 *  - USearch indexes every view on its own, with all views of a video sharing one key.
 *  - NumKong compares every clip to all indexed views, to count how often the graph picks another
 *    video.
 *  - ForkUnion spreads the files over threads.
 *
 *  Every fourth video stays out of the index, and its clips should match nothing. The damaged clips
 *  come from the first run of @c clips.py. To search on a GPU, configure USearch with its kernels,
 *  as in <tt>-D USEARCH_CUDA_ARCH=all</tt> or <tt>-D USEARCH_METAL_ARCH=all</tt>.
 *
 *  @code{.sh}
 *  cmake -B build && cmake --build build --target clips
 *  build/clips --videos videos --clips clips
 *  build/clips --clip viral.mp4
 *  @endcode
 */
#include <errno.h>     // `EAGAIN`, `EINVAL`, `ENAMETOOLONG`, `ENOMEM`
#include <limits.h>    // `PATH_MAX`
#include <math.h>      // `lround`
#include <stdckdint.h> // `ckd_mul`
#include <stddef.h>    // `size_t`, `ptrdiff_t`
#include <stdint.h>    // `int32_t`, `int64_t`, `INT64_MIN`
#include <stdio.h>     // `printf`, `fprintf`, `snprintf`, `sscanf`, `fputs`, `stderr`
#include <stdlib.h>    // `aligned_alloc`, `calloc`, `realloc`, `free`, `strtoul`, `EXIT_SUCCESS`, `EXIT_FAILURE`
#include <string.h>    // `memcpy`, `memmove`, `memset`, `strchr`, `strcmp`, `strlen`

#include <dirent.h> // `scandir`, `alphasort`, `struct dirent`
#include <getopt.h> // `getopt_long`, `struct option`, `optarg`

#include <libavcodec/avcodec.h>     // `avcodec_receive_frame`, `avcodec_send_packet`
#include <libavcodec/packet.h>      // `av_packet_side_data_get`, `AVPacket`
#include <libavfilter/avfilter.h>   // `avfilter_graph_parse2`, `avfilter_graph_config`
#include <libavfilter/buffersink.h> // `av_buffersink_get_frame`
#include <libavfilter/buffersrc.h>  // `av_buffersrc_add_frame`, `av_buffersrc_close`
#include <libavformat/avformat.h>   // `avformat_open_input`, `av_read_frame`
#include <libavutil/avutil.h>       // `AV_NOPTS_VALUE`, `AV_TIME_BASE_Q`
#include <libavutil/display.h>      // `av_display_rotation_get`
#include <libavutil/error.h>        // `AVERROR`, `av_err2str`
#include <libavutil/frame.h>        // `AVFrame`, `av_frame_alloc`
#include <libavutil/log.h>          // `av_log_set_level`
#include <libavutil/mathematics.h>  // `av_rescale_q`
#include <libavutil/mem.h>          // `av_calloc`, `av_freep`

#include <forkunion/forkunion.h> // `fu_pool_t`, `fu_topology_t`, `fu_pool_for_n_dynamic`
#include <numkong/numkong.h>     // `nk_dots_packed_i8_best`, `nk_reduce_minmax_i32_best`
#include <usearch/usearch.h>     // `usearch_dense_index_t`, `usearch_dense_maxsim`

/** Pixels per side of the gray square that every picture shrinks to. */
constexpr size_t picture_side_k = 8;

/** Pairs of neighboring pixels in a picture, half of them down and half across. */
constexpr size_t signs_k = 2 * picture_side_k * (picture_side_k - 1);

/** Random clips that @c clips.py cuts from every video. */
constexpr size_t clips_per_video_k = 3;

/** Candidates kept by every walk of the graph, as more rarely change which video wins. */
constexpr size_t expansion_k = 64;

/** Rounds of repairs to a graph built on the GPU, as later ones change little. */
constexpr size_t refinements_k = 3;

/** Most GPUs to spread the index over. */
constexpr size_t most_devices_k = 16;

/** Smallest ratio between the scores of the best video and the runner-up to trust the best. */
constexpr double least_lead_k = 1.2;

/** FFmpeg filters that turn a file into one tiny picture per frame, sampled at a fixed rate. */
static char const whole_filters_k[] = "fps=4,format=gray,scale=8:8:flags=area";

/** The same for every frame as a whole, its center and its corners, stacked in one tall picture. */
static char const views_filters_k[] =
    "fps=4,format=gray,split=6[view0][view1][view2][view3][view4][view5];"             //
    "[view0]null,scale=8:8:flags=area[view0];"                                         //
    "[view1]crop=iw*0.85:ih*0.85:(iw-ow)*0.5:(ih-oh)*0.5,scale=8:8:flags=area[view1];" //
    "[view2]crop=iw*0.85:ih*0.85:(iw-ow)*0:(ih-oh)*0,scale=8:8:flags=area[view2];"     //
    "[view3]crop=iw*0.85:ih*0.85:(iw-ow)*1:(ih-oh)*0,scale=8:8:flags=area[view3];"     //
    "[view4]crop=iw*0.85:ih*0.85:(iw-ow)*0:(ih-oh)*1,scale=8:8:flags=area[view4];"     //
    "[view5]crop=iw*0.85:ih*0.85:(iw-ow)*1:(ih-oh)*1,scale=8:8:flags=area[view5];"     //
    "[view0][view1][view2][view3][view4][view5]vstack=6";

/** Kinds of damage, each a folder of clips made by @c clips.py. */
static char const* const damages_k[] = {
    "only cut", "compressed", "captioned", "1.5x faster", "1.5x slower", "cropped", "all but slower",
};

constexpr size_t damages_count_k = sizeof(damages_k) / sizeof(damages_k[0]);

/** One picture, with -1, 0 or +1 for every pair of neighboring pixels. */
typedef nk_i8_t picture_t[signs_k];

/** One row of pixels, compared all at once. */
typedef nk_u8_t pixels_t __attribute__((vector_size(8)));
static_assert(sizeof(pixels_t) == picture_side_k, "A vector holds one row of a picture");

typedef enum method_t { method_maxsim_k, method_votes_k } method_t;

typedef struct options_t {
    char const* videos;
    char const* clips;
    char const* clip;
    char const* devices;
    size_t clip_frames;
    size_t threads;
    method_t method;
    usearch_traversal_t traversal;
} options_t;

/** A growing matrix that is reused, never shrunk. */
typedef struct pictures_t {
    picture_t* rows;
    size_t count;
    size_t capacity;
} pictures_t;

/** One thread's pictures of all files it read, and its part of the exact comparison. */
typedef struct worker_t {
    pictures_t pictures;
    size_t agreed;
    nk_status_t status;
} worker_t;

/** A whole video or a damaged clip of it, where its pictures are, and what they matched. */
typedef struct footage_t {
    size_t origin;
    size_t number;

    /** One of @c damages_k, or @c nullptr for a file that nobody damaged. */
    char const* damage;

    worker_t* worker;
    size_t first;
    size_t count;

    /** Where an indexed video starts in @c session_t::packed. */
    size_t packed;

    /** The likeliest source, and whether it leads far enough to trust. */
    size_t answer;
    bool trusted;

    /** Zero, or a negative code of FFmpeg. */
    int status;
} footage_t;

/** One file on its way through FFmpeg. */
typedef struct decoder_t {
    AVFormatContext* container;
    AVCodecContext* codec;
    AVFilterGraph* graph;
    AVPacket* packet;
    AVFrame* frame;
    AVFrame* tiny;
    AVStream* stream;
    char const* filters;

    /** End of the last decoded frame, in the time base of the stream. */
    int64_t end;
} decoder_t;

/** Everything that outlives a function, freed by @c close_session. */
typedef struct session_t {
    options_t options;
    struct dirent** names;
    size_t videos_count;
    size_t clips_count;

    /** All videos, followed by all clips, sorted by damage. */
    footage_t* footage;

    fu_topology_t topology;
    fu_pool_t pool;
    worker_t* workers;
    size_t workers_count;

    usearch_executor_t executor;
    usearch_arena_t arena;
    usearch_dense_index_t index;
    pictures_t queries;

    /** All indexed videos, rearranged for the fastest kernels of this CPU. */
    unsigned char* packed;

    /** Inner products of a clip and a video, for every thread. */
    nk_i32_t* products;
    size_t products_per_worker;
    nk_capability_t capabilities;
} session_t;

/** Functions below return what failed, or @c nullptr. */
typedef char const* failure_t;

static failure_t const out_of_memory_k = "Out of memory";
static failure_t const no_threads_k = "Can't use the threads";

/** Whether a video stays out of the index, so that its clips should match nothing. */
static bool is_held_out(size_t video) { return video % 4 == 3; }

/** Adds room for more pictures, and returns the first of them. */
[[nodiscard]] static picture_t* append_pictures(pictures_t* pictures, size_t count) {
    size_t const needed = pictures->count + count;
    if (needed > pictures->capacity) {
        size_t const capacity = needed + pictures->capacity;
        size_t bytes = 0;
        if (ckd_mul(&bytes, capacity, sizeof(picture_t))) return nullptr;
        picture_t* const rows = realloc(pictures->rows, bytes);
        if (!rows) return nullptr;
        pictures->rows = rows;
        pictures->capacity = capacity;
    }
    pictures->count = needed;
    return pictures->rows + needed - count;
}

static void close_decoder(decoder_t* decoder) {
    avfilter_graph_free(&decoder->graph);
    avcodec_free_context(&decoder->codec);
    avformat_close_input(&decoder->container);
    av_packet_free(&decoder->packet);
    av_frame_free(&decoder->frame);
    av_frame_free(&decoder->tiny);
}

[[nodiscard]] static int open_decoder(decoder_t* decoder, char const* path) {
    decoder->packet = av_packet_alloc();
    decoder->frame = av_frame_alloc();
    decoder->tiny = av_frame_alloc();
    if (!decoder->packet || !decoder->frame || !decoder->tiny) return AVERROR(ENOMEM);
    int status = avformat_open_input(&decoder->container, path, nullptr, nullptr);
    if (status < 0) return status;
    status = avformat_find_stream_info(decoder->container, nullptr);
    if (status < 0) return status;

    AVCodec const* codec = nullptr;
    int const stream = av_find_best_stream(decoder->container, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
    if (stream < 0) return stream;
    decoder->stream = decoder->container->streams[stream];
    decoder->codec = avcodec_alloc_context3(codec);
    if (!decoder->codec) return AVERROR(ENOMEM);
    status = avcodec_parameters_to_context(decoder->codec, decoder->stream->codecpar);
    if (status < 0) return status;
    decoder->codec->pkt_timebase = decoder->stream->time_base;
    // Files are read in parallel already
    decoder->codec->thread_count = 1;
    return avcodec_open2(decoder->codec, codec, nullptr);
}

/** Filters that turn videos of phones held sideways upright, as players do. */
static char const* upright_filters(AVCodecParameters const* parameters) {
    static char const* const quarters[] = {"", "transpose=cclock,", "hflip,vflip,", "transpose=clock,"};
    AVPacketSideData const* const matrix = av_packet_side_data_get(
        parameters->coded_side_data, parameters->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
    if (!matrix) return quarters[0];
    return quarters[lround(av_display_rotation_get((int32_t const*)matrix->data) / 90) & 3];
}

/** Describes frames like the first one to the filters, as its format is certain. */
[[nodiscard]] static int open_filters(decoder_t* decoder) {
    AVFrame const* const frame = decoder->frame;
    AVRational const time_base = decoder->stream->time_base;
    AVRational const rate = av_guess_frame_rate(decoder->container, decoder->stream, nullptr);
    char text[2048];
    int const length = snprintf(
        text, sizeof(text),
        "buffer@source=width=%d:height=%d:pix_fmt=%d:time_base=%d/%d:frame_rate=%d/%d:colorspace=%d:range=%d," //
        "%s%s,buffersink@sink",
        frame->width, frame->height, frame->format, time_base.num, time_base.den, rate.num, rate.den, frame->colorspace,
        frame->color_range, upright_filters(decoder->stream->codecpar), decoder->filters);
    if (length < 0 || (size_t)length >= sizeof(text)) return AVERROR(EINVAL);

    decoder->graph = avfilter_graph_alloc();
    if (!decoder->graph) return AVERROR(ENOMEM);
    decoder->graph->nb_threads = 1;
    [[gnu::cleanup(avfilter_inout_free)]] AVFilterInOut* inputs = nullptr;
    [[gnu::cleanup(avfilter_inout_free)]] AVFilterInOut* outputs = nullptr;
    int const status = avfilter_graph_parse2(decoder->graph, text, &inputs, &outputs);
    return status < 0 ? status : avfilter_graph_config(decoder->graph, nullptr);
}

/** Hands the next packet of the video to the codec, or tells it that there are no more. */
[[nodiscard]] static int feed_codec(decoder_t* decoder) {
    int status = av_read_frame(decoder->container, decoder->packet);
    if (status == AVERROR_EOF) return avcodec_send_packet(decoder->codec, nullptr);
    if (status < 0) return status;
    if (decoder->packet->stream_index == decoder->stream->index)
        status = avcodec_send_packet(decoder->codec, decoder->packet);
    av_packet_unref(decoder->packet);
    return status;
}

/** Hands the next frame to the filters, or tells them when the last one ended. */
[[nodiscard]] static int feed_filters(decoder_t* decoder) {
    AVFrame* const frame = decoder->frame;
    int status = avcodec_receive_frame(decoder->codec, frame);
    if (status == AVERROR(EAGAIN)) return feed_codec(decoder);
    if (status == AVERROR_EOF && !decoder->graph) return AVERROR_EOF;
    if (status == AVERROR_EOF)
        return av_buffersrc_close(avfilter_graph_get_filter(decoder->graph, "buffer@source"), decoder->end,
                                  AV_BUFFERSRC_FLAG_PUSH);
    if (status < 0) return status;

    // Many files start a few frames after zero, which would shift the sampled frames
    int64_t const start = decoder->container->start_time;
    frame->pts = frame->best_effort_timestamp;
    if (start != AV_NOPTS_VALUE) frame->pts -= av_rescale_q(start, AV_TIME_BASE_Q, decoder->stream->time_base);
    decoder->end = frame->pts + frame->duration;
    if (!decoder->graph) status = open_filters(decoder);
    if (status < 0) return status;
    return av_buffersrc_add_frame(avfilter_graph_get_filter(decoder->graph, "buffer@source"), frame);
}

/** Tells for the first @p count pixels if the next one is brighter, +1, or darker, -1. */
static void compare_pixels(nk_u8_t const* here, nk_u8_t const* next, nk_i8_t* signs, size_t count) {
    pixels_t left, right;
    memcpy(&left, here, sizeof(left));
    memcpy(&right, next, sizeof(right));
    // True is -1 in every lane
    auto const steps = (right < left) - (right > left);
    memcpy(signs, &steps, count);
}

/** Takes one tall picture from the filters, and keeps the signs of every view in it. */
[[nodiscard]] static int take_views(decoder_t* decoder, pictures_t* pictures) {
    AVFrame* const tiny = decoder->tiny;
    int const status = decoder->graph
                           ? av_buffersink_get_frame(avfilter_graph_get_filter(decoder->graph, "buffersink@sink"), tiny)
                           : AVERROR(EAGAIN);
    if (status == AVERROR(EAGAIN)) return feed_filters(decoder);
    if (status < 0) return status;
    picture_t* const views = append_pictures(pictures, (size_t)tiny->height / picture_side_k);
    if (!views) return AVERROR(ENOMEM);
    for (size_t top = 0; top != (size_t)tiny->height; ++top) {
        nk_u8_t const* const pixels = tiny->data[0] + (ptrdiff_t)top * tiny->linesize[0];
        size_t const row = top % picture_side_k;
        nk_i8_t* const down = views[top / picture_side_k];
        nk_i8_t* const across = down + signs_k / 2;
        if (row + 1 != picture_side_k)
            compare_pixels(pixels, pixels + tiny->linesize[0], down + row * picture_side_k, picture_side_k);
        compare_pixels(pixels, pixels + 1, across + row * (picture_side_k - 1), picture_side_k - 1);
    }
    av_frame_unref(tiny);
    return 0;
}

/** Appends the signs of all sampled frames of one file. */
[[nodiscard]] static int read_pictures(char const* path, char const* filters, pictures_t* pictures) {
    [[gnu::cleanup(close_decoder)]] decoder_t decoder = {.filters = filters};
    int status = open_decoder(&decoder, path);
    while (status >= 0) status = take_views(&decoder, pictures);
    // Without a single frame there is nothing to compare, and no filters
    return status == AVERROR_EOF && decoder.graph ? 0 : status;
}

/** Writes the path of a video or a clip, and returns its length. */
static int compose_path(session_t const* session, footage_t const* file, char* path) {
    options_t const* const options = &session->options;
    char const* const name = session->names[file->origin]->d_name;
    if (file->damage)
        return snprintf(path, PATH_MAX, "%s/%s/%s-%zu.mp4", options->clips, file->damage, name, file->number);
    if (file == session->footage + session->videos_count) return snprintf(path, PATH_MAX, "%s", options->clip);
    return snprintf(path, PATH_MAX, "%s/%s.webm", options->videos, name);
}

/** Reads one file on any thread, and keeps an even selection of the frames of a clip. */
static void read_footage(fu_lambda_context_t context, size_t task, size_t thread, size_t) {
    session_t* const session = context;
    footage_t* const file = session->footage + task;
    file->worker = session->workers + thread;
    pictures_t* const pictures = &file->worker->pictures;
    file->first = pictures->count;
    char path[PATH_MAX];
    if (compose_path(session, file, path) >= PATH_MAX) {
        file->status = AVERROR(ENAMETOOLONG);
        return;
    }
    bool const is_clip = task >= session->videos_count;
    file->status = read_pictures(path, is_clip ? whole_filters_k : views_filters_k, pictures);
    file->count = pictures->count - file->first;

    size_t const most = session->options.clip_frames;
    if (!is_clip || file->count <= most) return;
    picture_t* const rows = pictures->rows + file->first;
    for (size_t frame = 1; frame < most; ++frame)
        memmove(rows[frame], rows[frame * (file->count - 1) / (most - 1)], sizeof(picture_t));
    file->count = most;
    pictures->count = file->first + most;
}

/** Reads all videos and clips, and names the first one that failed. */
[[nodiscard]] static failure_t read_all(session_t* session) {
    size_t const count = session->videos_count + session->clips_count;
    if (fu_pool_for_n_dynamic(session->pool, count, read_footage, session) != fu_success_k) return no_threads_k;
    fu_pool_sleep(session->pool, 0);
    for (footage_t const* file = session->footage; file != session->footage + count; ++file) {
        if (file->status == 0) continue;
        char path[PATH_MAX];
        compose_path(session, file, path);
        fprintf(stderr, "%s: %s\n", path, av_err2str(file->status));
        return "Can't read all files";
    }
    return nullptr;
}

/** Finds the numbers of GPUs named like <tt>cuda:0,cuda:1</tt>. */
[[nodiscard]] static failure_t find_devices(char const* names, int32_t* devices, size_t* count) {
    static char const* const vendors[] = {
        [usearch_gpu_vendor_unknown_k] = "",
        [usearch_gpu_vendor_nvidia_k] = "cuda",
        [usearch_gpu_vendor_amd_k] = "rocm",
        [usearch_gpu_vendor_apple_k] = "metal",
    };
    usearch_outcome_t outcome = {};
    usearch_gpu_device_t listed[most_devices_k];
    size_t available = 0;
    usearch_gpu_devices(&(usearch_gpu_devices_t) {.outcome = &outcome,
                                                  .devices = listed,
                                                  .devices_capacity = most_devices_k,
                                                  .devices_count = &available});
    if (outcome.message) return outcome.message;
    if (available > most_devices_k) available = most_devices_k;

    for (char const* name = names; name; name = strchr(name, ','), name += name != nullptr) {
        char vendor[8];
        unsigned ordinal = 0;
        if (*count == most_devices_k || sscanf(name, "%7[a-z]:%u", vendor, &ordinal) != 2)
            return "Devices are named like cpu, or cuda:0,cuda:1";
        size_t device = 0;
        while (device != available &&
               (listed[device].vendor_ordinal != ordinal || strcmp(vendors[listed[device].vendor], vendor) != 0))
            ++device;
        if (device == available) return "USearch wasn't built for such a device, or can't find it";
        devices[(*count)++] = (int32_t)device;
    }
    return nullptr;
}

/** Allocates an empty index and the threads or device streams that will drive it. */
[[nodiscard]] static failure_t open_index(session_t* session) {
    usearch_outcome_t outcome = {};
    int32_t devices[most_devices_k];
    usearch_vram_options_t vram = {.devices = devices};
    if (strcmp(session->options.devices, "cpu") == 0) {
        usearch_executor_for_ram(&(usearch_executor_for_ram_t) {.executor = &session->executor,
                                                                .outcome = &outcome,
                                                                .threads = session->options.threads});
        if (outcome.message) return outcome.message;
        usearch_dense_init_ram(&(usearch_dense_init_ram_t) {.index = &session->index,
                                                            .outcome = &outcome,
                                                            .metric = usearch_dense_metric_inner_k,
                                                            .quantization = usearch_scalar_i8_k,
                                                            .dimensions = signs_k});
    }
    else {
        failure_t const failure = find_devices(session->options.devices, devices, &vram.devices_count);
        if (failure) return failure;
        usearch_executor_for_vram(
            &(usearch_executor_for_vram_t) {.executor = &session->executor, .outcome = &outcome, .vram = vram});
        if (outcome.message) return outcome.message;
        usearch_dense_init_vram(&(usearch_dense_init_vram_t) {.index = &session->index,
                                                              .outcome = &outcome,
                                                              .metric = usearch_dense_metric_inner_k,
                                                              .quantization = usearch_scalar_i8_k,
                                                              .dimensions = signs_k,
                                                              .vram = vram});
    }
    if (outcome.message) return outcome.message;
    usearch_arena_init(
        &(usearch_arena_init_t) {.arena = &session->arena, .executor = session->executor, .outcome = &outcome});
    return outcome.message;
}

static usearch_rows_view_t view_rows(picture_t const* rows) {
    return (usearch_rows_view_t) {rows, sizeof(picture_t), signs_k, usearch_scalar_i8_k};
}

/** Indexes pictures under the numbers of their videos, one video at a time. */
[[nodiscard]] static failure_t build_index(session_t* session) {
    usearch_outcome_t outcome = {};
    for (footage_t const* file = session->footage; file != session->footage + session->videos_count; ++file) {
        if (is_held_out(file->origin)) continue;
        usearch_key_t key = {};
        memcpy(&key, &file->origin, sizeof(file->origin));
        // Without a stride, all rows share the first key
        usearch_dense_insert(
            &(usearch_dense_insert_t) {.index = session->index,
                                       .executor = session->executor,
                                       .outcome = &outcome,
                                       .count = file->count,
                                       .keys = {&key, 0},
                                       .vectors = view_rows(file->worker->pictures.rows + file->first)});
        if (outcome.message) return outcome.message;
    }
    if (strcmp(session->options.devices, "cpu") == 0) return nullptr;
    // Still scenes repeat one picture many times, and the GPU leaves such groups out of the graph
    for (size_t round = 0; round != refinements_k && !outcome.message; ++round)
        usearch_dense_refine(
            &(usearch_dense_refine_t) {.index = session->index, .executor = session->executor, .outcome = &outcome});
    return outcome.message;
}

/** Sums the similarities of all frames of a clip to their nearest pictures in the same video. */
[[nodiscard]] static failure_t match_by_maxsim(session_t* session, footage_t* clips, size_t count, size_t frames) {
    usearch_outcome_t outcome = {};
    usearch_matches_tape_view_t matches = {};
    usearch_dense_maxsim(&(usearch_dense_maxsim_t) {.index = session->index,
                                                    .executor = session->executor,
                                                    .outcome = &outcome,
                                                    .count = count,
                                                    .queries = view_rows(session->queries.rows),
                                                    .rows_per_query = frames,
                                                    .matches = &matches,
                                                    .arena = session->arena,
                                                    .wanted = 2,
                                                    .expansion_factor = expansion_k,
                                                    .traversal = session->options.traversal});
    if (outcome.message) return outcome.message;
    for (size_t clip = 0; clip != count; ++clip) {
        size_t const best = matches.offsets[clip], found = matches.offsets[clip + 1] - best;
        if (!found) return "USearch found no video for a clip";
        double const second = found > 1 ? matches.scores[best + 1] : 0;
        memcpy(&clips[clip].answer, &matches.keys[best], sizeof(clips[clip].answer));
        clips[clip].trusted = matches.scores[best] > least_lead_k * second;
    }
    return nullptr;
}

/** Lets each frame of a clip vote for the video of its nearest indexed picture. */
[[nodiscard]] static failure_t match_by_votes(session_t* session, footage_t* clips, size_t count, size_t frames) {
    usearch_outcome_t outcome = {};
    usearch_matches_view_t matches = {};
    usearch_dense_search(&(usearch_dense_search_t) {.index = session->index,
                                                    .executor = session->executor,
                                                    .outcome = &outcome,
                                                    .count = count * frames,
                                                    .queries = view_rows(session->queries.rows),
                                                    .matches = &matches,
                                                    .arena = session->arena,
                                                    .wanted = 1,
                                                    .expansion_factor = expansion_k,
                                                    .traversal = session->options.traversal});
    if (outcome.message) return outcome.message;
    [[gnu::cleanup(av_freep)]] size_t* votes = av_calloc(session->videos_count, sizeof(size_t));
    if (!votes) return out_of_memory_k;
    for (footage_t* clip = clips; clip != clips + count; ++clip) {
        size_t const row = (size_t)(clip - clips) * frames;
        memset(votes, 0, session->videos_count * sizeof(size_t));
        for (size_t frame = row; frame != row + clip->count; ++frame) {
            if (!matches.counts[frame]) continue;
            size_t video = 0;
            memcpy(&video, &matches.keys[frame * matches.columns], sizeof(video));
            ++votes[video];
        }
        size_t first = 0, second = 0;
        for (size_t video = 0; video != session->videos_count; ++video) {
            if (votes[video] > first) second = first, first = votes[video], clip->answer = video;
            else if (votes[video] > second) second = votes[video];
        }
        clip->trusted = (double)first > least_lead_k * (double)second;
    }
    return nullptr;
}

/** Traces clips of about the same length in one batch. */
[[nodiscard]] static failure_t match_clips(session_t* session, footage_t* clips, size_t count) {
    size_t frames = 1;
    for (footage_t const* clip = clips; clip != clips + count; ++clip)
        if (clip->count > frames) frames = clip->count;
    // Rows of zeros pad all clips to one length, adding nothing to the score of any video
    session->queries.count = 0;
    picture_t* row = append_pictures(&session->queries, count * frames);
    if (!row) return out_of_memory_k;
    memset(row, 0, count * frames * sizeof(picture_t));
    for (footage_t const* clip = clips; clip != clips + count; ++clip, row += frames)
        memcpy(row, clip->worker->pictures.rows + clip->first, clip->count * sizeof(picture_t));

    bool const is_maxsim = session->options.method == method_maxsim_k;
    failure_t const failure = (is_maxsim ? match_by_maxsim : match_by_votes)(session, clips, count, frames);
    if (failure) return failure;
    // Idle threads would spin
    usearch_outcome_t outcome = {};
    usearch_executor_drain(&(usearch_executor_drain_t) {.executor = session->executor, .outcome = &outcome});
    return outcome.message;
}

/** Rearranges the pictures of all indexed videos, and allocates products for every thread. */
[[nodiscard]] static failure_t pack_videos(session_t* session) {
    footage_t* const videos_end = session->footage + session->videos_count;
    size_t most_pictures = 0, most_frames = 0, bytes = 0;
    for (footage_t* video = session->footage; video != videos_end; ++video) {
        if (is_held_out(video->origin)) continue;
        nk_size_t packed = 0;
        nk_status_t const status = nk_dots_pack_size_i8_best(video->count, signs_k, session->capabilities, &packed);
        if (status != nk_success_k) return nk_status_name(status);
        video->packed = bytes;
        bytes += (packed + nk_default_alignment_k - 1) / nk_default_alignment_k * nk_default_alignment_k;
        if (video->count > most_pictures) most_pictures = video->count;
    }
    for (footage_t const* clip = videos_end; clip != videos_end + session->clips_count; ++clip)
        if (clip->count > most_frames) most_frames = clip->count;
    session->packed = aligned_alloc(nk_default_alignment_k, bytes);
    session->products = calloc(session->workers_count, most_frames * most_pictures * sizeof(nk_i32_t));
    if (!session->packed || !session->products) return out_of_memory_k;
    session->products_per_worker = most_frames * most_pictures;

    for (footage_t const* video = session->footage; video != videos_end; ++video) {
        if (is_held_out(video->origin)) continue;
        nk_status_t const status = nk_dots_pack_i8_best(video->worker->pictures.rows[video->first], video->count,
                                                        signs_k, sizeof(picture_t), session->packed + video->packed, 0,
                                                        video->count, session->capabilities, nullptr);
        if (status != nk_success_k) return nk_status_name(status);
    }
    return nullptr;
}

/** Adds up the best products of every frame of a clip with one packed video. */
[[nodiscard]] static nk_status_t score_video(session_t const* session, footage_t const* clip, footage_t const* video,
                                             nk_i32_t* products, int64_t* score) {
    nk_status_t status = nk_dots_packed_i8_best(
        clip->worker->pictures.rows[clip->first], session->packed + video->packed, products, clip->count, video->count,
        signs_k, sizeof(picture_t), video->count * sizeof(nk_i32_t), nullptr, 0, session->capabilities, nullptr);
    *score = 0;
    for (size_t frame = 0; frame != clip->count && status == nk_success_k; ++frame, products += video->count) {
        nk_i32_t least = 0, most = 0;
        nk_size_t least_at = 0, most_at = 0;
        status = nk_reduce_minmax_i32_best(products, video->count, sizeof(nk_i32_t), &least, &least_at, &most, &most_at,
                                           session->capabilities, nullptr);
        *score += most;
    }
    return status;
}

/** Compares one clip to all indexed pictures, and counts if the search found the same video. */
static void check_answer(fu_lambda_context_t context, size_t task, size_t thread, size_t) {
    session_t const* const session = context;
    worker_t* const worker = session->workers + thread;
    footage_t const* const videos_end = session->footage + session->videos_count;
    nk_i32_t* const products = session->products + thread * session->products_per_worker;
    int64_t best = INT64_MIN;
    size_t closest = 0;
    for (footage_t const* video = session->footage; video != videos_end; ++video) {
        if (is_held_out(video->origin)) continue;
        int64_t score = 0;
        nk_status_t const status = score_video(session, videos_end + task, video, products, &score);
        if (status != nk_success_k) worker->status = status;
        if (score > best) best = score, closest = video->origin;
    }
    worker->agreed += closest == videos_end[task].answer;
}

static void configure_worker(fu_lambda_context_t context, size_t thread, size_t) {
    session_t const* const session = context;
    session->workers[thread].status = nk_configure_thread_cpu(session->capabilities);
}

/** Prints how often the answers match an exact MaxSim over all pictures. */
[[nodiscard]] static failure_t print_agreement(session_t* session) {
    nk_status_t const status = nk_capabilities_enabled_cpu(&session->capabilities);
    if (status != nk_success_k) return nk_status_name(status);
    failure_t const failure = pack_videos(session);
    if (failure) return failure;
    if (fu_pool_for_threads(session->pool, configure_worker, session) != fu_success_k ||
        fu_pool_for_n_dynamic(session->pool, session->clips_count, check_answer, session) != fu_success_k)
        return no_threads_k;
    size_t agreed = 0;
    for (worker_t const* worker = session->workers; worker != session->workers + session->workers_count; ++worker) {
        if (worker->status != nk_success_k) return nk_status_name(worker->status);
        agreed += worker->agreed;
    }
    printf("Agrees with an exact MaxSim on %.1f%% of %zu clips\n",
           100.0 * (double)agreed / (double)session->clips_count, session->clips_count);
    return nullptr;
}

/** Prints how often one kind of damage hides the source of a clip, or makes up a wrong one. */
static void print_scores(footage_t const* clips, size_t count) {
    size_t unknown = 0, first = 0, trusted = 0, alarms = 0;
    for (footage_t const* clip = clips; clip != clips + count; ++clip) {
        bool const is_unknown = is_held_out(clip->origin), is_first = clip->answer == clip->origin;
        unknown += is_unknown;
        alarms += is_unknown && clip->trusted;
        first += is_first;
        trusted += is_first && clip->trusted;
    }
    double const known = (double)(count - unknown);
    printf("%-16s%13.1f%%%13.1f%%%13.1f%%\n", clips->damage, 100.0 * (double)first / known,
           100.0 * (double)trusted / known, 100.0 * (double)alarms / (double)unknown);
}

static int is_video(struct dirent const* entry) {
    size_t const length = strlen(entry->d_name);
    return length > 5 && strcmp(entry->d_name + length - 5, ".webm") == 0;
}

/** Lists the videos as @c clips.py numbers them, and either the one clip to trace, or the damaged
 *  clips of one half of the videos, as the other only served to pick @c least_lead_k. */
[[nodiscard]] static failure_t list_footage(session_t* session) {
    int const found = scandir(session->options.videos, &session->names, is_video, alphasort);
    if (found <= 0) return "Found no videos, so run `download.py` first";
    size_t const videos_count = session->videos_count = (size_t)found;
    size_t const most_clips = videos_count * clips_per_video_k * damages_count_k;
    session->footage = calloc(videos_count + most_clips, sizeof(footage_t));
    if (!session->footage) return out_of_memory_k;
    footage_t* file = session->footage;
    for (size_t video = 0; video != videos_count; ++video) {
        char* const name = session->names[video]->d_name;
        name[strlen(name) - 5] = '\0';
        *file++ = (footage_t) {.origin = video};
    }
    session->clips_count = 1;
    if (session->options.clip) return nullptr;
    for (size_t damage = 0; damage != damages_count_k; ++damage)
        for (size_t task = 0; task != videos_count * clips_per_video_k; ++task) {
            size_t const video = task / clips_per_video_k;
            if (video % 8 < 4) continue;
            *file++ = (footage_t) {.origin = video, .number = task % clips_per_video_k, .damage = damages_k[damage]};
        }
    session->clips_count = (size_t)(file - session->footage) - videos_count;
    return session->clips_count ? nullptr : "Too few videos to score";
}

[[nodiscard]] static failure_t open_pool(session_t* session) {
    session->workers_count = session->options.threads;
    if (fu_topology_new(&session->topology) != fu_success_k) return "Can't inspect the CPU";
    if (!session->workers_count && fu_logical_cores_count(session->topology, &session->workers_count) != fu_success_k)
        return "Can't count the cores";
    session->workers = calloc(session->workers_count, sizeof(worker_t));
    if (!session->workers) return out_of_memory_k;
    if (fu_pool_new("clips", fu_capabilities_all_k, &session->pool) != fu_success_k ||
        fu_pool_spawn(session->topology, session->pool, session->workers_count, fu_caller_inclusive_k) != fu_success_k)
        return no_threads_k;
    return nullptr;
}

static void close_session(session_t* session) {
    usearch_arena_free(session->arena);
    usearch_dense_free(session->index);
    usearch_executor_free(session->executor);
    fu_pool_delete(session->pool);
    fu_topology_delete(session->topology);
    for (size_t video = 0; video != session->videos_count; ++video) free(session->names[video]);
    for (size_t thread = 0; session->workers && thread != session->workers_count; ++thread)
        free(session->workers[thread].pictures.rows);
    free(session->names);
    free(session->footage);
    free(session->workers);
    free(session->queries.rows);
    free(session->packed);
    free(session->products);
}

/** Indexes whole videos, then traces one clip, or counts how many damaged ones find a source. */
[[nodiscard]] static failure_t run(options_t options) {
    [[gnu::cleanup(close_session)]] session_t session = {.options = options};
    failure_t failure = list_footage(&session) ?: open_pool(&session) ?: read_all(&session);
    failure = failure ?: open_index(&session) ?: build_index(&session);
    if (failure) return failure;
    footage_t* const clips = session.footage + session.videos_count;
    if (options.clip) {
        failure = match_clips(&session, clips, 1);
        if (!failure)
            printf("%s https://commons.wikimedia.org/?curid=%s\n",
                   clips->trusted ? "Cut from" : "Unsure, but closest to", session.names[clips->answer]->d_name);
        return failure;
    }
    printf("%-16s%14s%14s%14s\n", "Damage", "Ranked first", "And trusted", "False alarms");
    size_t const count = session.clips_count / damages_count_k;
    for (footage_t* batch = clips; batch != clips + session.clips_count; batch += count) {
        failure = match_clips(&session, batch, count);
        if (failure) return failure;
        print_scores(batch, count);
    }
    return print_agreement(&session);
}

static char const usage_k[] = "Find sources of video clips\n\n"                                                      //
                              "  --videos PATH          directory with the videos (default: videos)\n"               //
                              "  --clips PATH           directory with the damaged clips (default: clips)\n"         //
                              "  --clip PATH            video file to trace, instead of scoring the damaged clips\n" //
                              "  --clip-frames COUNT    most frames of a clip to compare (default: 100)\n"           //
                              "  --method maxsim|votes  how frames agree on a video (default: maxsim)\n"             //
                              "  --traversal walk|scan  follow the graph, or compare everything (default: walk)\n"   //
                              "  --devices NAMES        cpu, or GPUs like cuda:0,cuda:1 or metal:0 (default: cpu)\n" //
                              "  --threads COUNT        CPU threads, or 0 for all cores (default: 0)\n";

/** Reads a whole number, or refuses anything else. */
[[nodiscard]] static bool parse_count(char const* text, size_t* count) {
    char* end = nullptr;
    *count = strtoul(text, &end, 10);
    return *text >= '0' && *text <= '9' && *end == '\0';
}

/** Reads the value of one flag, or refuses it. */
[[nodiscard]] static bool parse_option(options_t* options, int flag, char const* value) {
    switch (flag) {
    case 'v': options->videos = value; return true;
    case 's': options->clips = value; return true;
    case 'c': options->clip = value; return true;
    case 'd': options->devices = value; return true;
    case 'f': return parse_count(value, &options->clip_frames) && options->clip_frames;
    case 't': return parse_count(value, &options->threads);
    case 'm':
        options->method = strcmp(value, "votes") == 0 ? method_votes_k : method_maxsim_k;
        return strcmp(value, options->method == method_votes_k ? "votes" : "maxsim") == 0;
    case 'r':
        return usearch_traversal_from_name((usearch_bytes_view_t) {(usearch_byte_t const*)value, strlen(value)},
                                           &options->traversal) == usearch_status_success_k;
    default: return false;
    }
}

int main(int argc, char** argv) {
    static struct option const flags[] = {
        {"videos", required_argument, nullptr, 'v'},  {"clips", required_argument, nullptr, 's'},
        {"clip", required_argument, nullptr, 'c'},    {"clip-frames", required_argument, nullptr, 'f'},
        {"method", required_argument, nullptr, 'm'},  {"traversal", required_argument, nullptr, 'r'},
        {"devices", required_argument, nullptr, 'd'}, {"threads", required_argument, nullptr, 't'},
        {"help", no_argument, nullptr, 'h'},          {},
    };
    options_t options = {.videos = "videos", .clips = "clips", .devices = "cpu", .clip_frames = 100};
    for (int flag = 0; (flag = getopt_long(argc, argv, "", flags, nullptr)) != -1;) {
        if (parse_option(&options, flag, optarg)) continue;
        fputs(usage_k, flag == 'h' ? stdout : stderr);
        return flag == 'h' ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    av_log_set_level(AV_LOG_ERROR);
    failure_t const failure = run(options);
    if (failure) fprintf(stderr, "%s\n", failure);
    return failure ? EXIT_FAILURE : EXIT_SUCCESS;
}
