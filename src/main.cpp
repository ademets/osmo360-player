// Copyright (c) 2026 Alexander Demets
// SPDX-License-Identifier: MIT

#define GLFW_INCLUDE_NONE
#include <epoxy/gl.h>
#include <GLFW/glfw3.h>

#include <fontconfig/fontconfig.h>
#include <ft2build.h>
#include FT_FREETYPE_H

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/pixdesc.h>
}

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr double kDefaultRoll = 3.14159265358979323846;

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

Vec3 operator+(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3 operator-(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3 operator*(Vec3 v, float s) {
    return {v.x * s, v.y * s, v.z * s};
}

float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(Vec3 a, Vec3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

Vec3 normalize(Vec3 v) {
    const float len = std::sqrt(std::max(dot(v, v), 0.000001f));
    return {v.x / len, v.y / len, v.z / len};
}

Vec3 rotate_shader_x(Vec3 v, double radians) {
    const float c = static_cast<float>(std::cos(radians));
    const float s = static_cast<float>(std::sin(radians));
    return {v.x, c * v.y + s * v.z, -s * v.y + c * v.z};
}

Vec3 rotate_shader_y(Vec3 v, double radians) {
    const float c = static_cast<float>(std::cos(radians));
    const float s = static_cast<float>(std::sin(radians));
    return {c * v.x - s * v.z, v.y, s * v.x + c * v.z};
}

Vec3 rotate_shader_view(Vec3 v, double yaw, double pitch) {
    return rotate_shader_y(rotate_shader_x(v, pitch), yaw);
}

struct Mat4 {
    std::array<float, 16> m{};

    float& at(int row, int col) {
        return m[static_cast<std::size_t>(col * 4 + row)];
    }

    float at(int row, int col) const {
        return m[static_cast<std::size_t>(col * 4 + row)];
    }
};

enum class FrameFormat {
    Unknown,
    P010,
    Nv12,
    Yuv420p10,
    Yuv420p8
};

FrameFormat frame_format_from_av(AVPixelFormat format) {
    switch (format) {
        case AV_PIX_FMT_P010LE:
            return FrameFormat::P010;
        case AV_PIX_FMT_NV12:
            return FrameFormat::Nv12;
        case AV_PIX_FMT_YUV420P10LE:
            return FrameFormat::Yuv420p10;
        case AV_PIX_FMT_YUV420P:
            return FrameFormat::Yuv420p8;
        default:
            return FrameFormat::Unknown;
    }
}

std::string frame_format_name(FrameFormat format) {
    switch (format) {
        case FrameFormat::P010:
            return "p010";
        case FrameFormat::Nv12:
            return "nv12";
        case FrameFormat::Yuv420p10:
            return "yuv420p10";
        case FrameFormat::Yuv420p8:
            return "yuv420p";
        default:
            return "unknown";
    }
}

bool is_interleaved_chroma(FrameFormat format) {
    return format == FrameFormat::P010 || format == FrameFormat::Nv12;
}

int frame_bit_depth(FrameFormat format) {
    return format == FrameFormat::P010 || format == FrameFormat::Yuv420p10 ? 10 : 8;
}

int frame_plane_count(FrameFormat format) {
    if (format == FrameFormat::P010 || format == FrameFormat::Nv12) {
        return 2;
    }
    if (format == FrameFormat::Yuv420p10 || format == FrameFormat::Yuv420p8) {
        return 3;
    }
    return 0;
}

float frame_sample_scale(FrameFormat format) {
    return format == FrameFormat::Yuv420p10 ? 64.0f : 1.0f;
}

struct AvFrameDeleter {
    void operator()(AVFrame* frame) const {
        if (frame) {
            av_frame_free(&frame);
        }
    }
};

using UniqueAvFrame = std::unique_ptr<AVFrame, AvFrameDeleter>;

Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 out;
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            float value = 0.0f;
            for (int k = 0; k < 4; ++k) {
                value += a.at(row, k) * b.at(k, col);
            }
            out.at(row, col) = value;
        }
    }
    return out;
}

Mat4 perspective(float fov_y_radians, float aspect, float near_z, float far_z) {
    const float f = 1.0f / std::tan(fov_y_radians * 0.5f);
    Mat4 out;
    out.at(0, 0) = f / aspect;
    out.at(1, 1) = f;
    out.at(2, 2) = (far_z + near_z) / (near_z - far_z);
    out.at(2, 3) = (2.0f * far_z * near_z) / (near_z - far_z);
    out.at(3, 2) = -1.0f;
    return out;
}

Mat4 look_at(Vec3 eye, Vec3 center, Vec3 up_hint) {
    const Vec3 f = normalize(center - eye);
    const Vec3 s = normalize(cross(f, up_hint));
    const Vec3 u = cross(s, f);

    Mat4 out;
    out.at(0, 0) = s.x;
    out.at(0, 1) = s.y;
    out.at(0, 2) = s.z;
    out.at(0, 3) = -dot(s, eye);
    out.at(1, 0) = u.x;
    out.at(1, 1) = u.y;
    out.at(1, 2) = u.z;
    out.at(1, 3) = -dot(u, eye);
    out.at(2, 0) = -f.x;
    out.at(2, 1) = -f.y;
    out.at(2, 2) = -f.z;
    out.at(2, 3) = dot(f, eye);
    out.at(3, 3) = 1.0f;
    return out;
}

struct FrameImage {
    int width = 0;
    int height = 0;
    double pts_seconds = 0.0;
    FrameFormat format = FrameFormat::Unknown;
    AVFrame* frame = nullptr;

    FrameImage() = default;
    FrameImage(const FrameImage&) = delete;
    FrameImage& operator=(const FrameImage&) = delete;

    FrameImage(FrameImage&& other) noexcept {
        *this = std::move(other);
    }

    FrameImage& operator=(FrameImage&& other) noexcept {
        if (this != &other) {
            reset();
            width = other.width;
            height = other.height;
            pts_seconds = other.pts_seconds;
            format = other.format;
            frame = other.frame;
            other.width = 0;
            other.height = 0;
            other.pts_seconds = 0.0;
            other.format = FrameFormat::Unknown;
            other.frame = nullptr;
        }
        return *this;
    }

    ~FrameImage() {
        reset();
    }

    void reset() {
        if (frame) {
            av_frame_free(&frame);
        }
        width = 0;
        height = 0;
        pts_seconds = 0.0;
        format = FrameFormat::Unknown;
    }

    void take(AVFrame* owned_frame, double pts) {
        if (!owned_frame) {
            throw std::runtime_error("decoded frame is null");
        }
        const auto detected = frame_format_from_av(static_cast<AVPixelFormat>(owned_frame->format));
        if (detected == FrameFormat::Unknown) {
            const char* name = av_get_pix_fmt_name(static_cast<AVPixelFormat>(owned_frame->format));
            av_frame_free(&owned_frame);
            throw std::runtime_error(std::string("Unsupported decoded pixel format: ") + (name ? name : "unknown"));
        }

        reset();
        frame = owned_frame;
        width = frame->width;
        height = frame->height;
        pts_seconds = pts;
        format = detected;
    }
};

struct VideoStreamInfo {
    int stream_index = -1;
    std::string decoder;
    std::string codec;
    std::string pixel_format;
    int width = 0;
    int height = 0;
    double fps = 0.0;
    int64_t bit_rate = 0;
    bool nvdec = false;
};

struct MediaInfo {
    std::string file_name;
    double duration = 0.0;
    bool has_audio = false;
    std::array<VideoStreamInfo, 2> video;
};

struct FrameTimings {
    double frame_ms = 0.0;
    double decode_ms = 0.0;
    double demux_ms = 0.0;
    double send_ms = 0.0;
    double receive_ms = 0.0;
    double transfer_ms = 0.0;
    double frame_ref_ms = 0.0;
    double upload_ms = 0.0;
    double draw_ms = 0.0;
    double swap_ms = 0.0;
    double fps = 0.0;
    double video_fps = 0.0;
    double queue_depth = 0.0;
    int queue_capacity = 0;
    int starve_count = 0;
    std::string video_path = "cpu-yuv-shader";
};

struct DecodeTimings {
    double demux_ms = 0.0;
    double send_ms = 0.0;
    double receive_ms = 0.0;
    double transfer_ms = 0.0;
    double frame_ref_ms = 0.0;
};

void add_decode_timings(DecodeTimings& dst, const DecodeTimings& src) {
    dst.demux_ms += src.demux_ms;
    dst.send_ms += src.send_ms;
    dst.receive_ms += src.receive_ms;
    dst.transfer_ms += src.transfer_ms;
    dst.frame_ref_ms += src.frame_ref_ms;
}

struct PacketItem {
    AVPacket* packet = nullptr;
    DecodeTimings timings;

    PacketItem() = default;
    PacketItem(const PacketItem&) = delete;
    PacketItem& operator=(const PacketItem&) = delete;

    PacketItem(PacketItem&& other) noexcept {
        *this = std::move(other);
    }

    PacketItem& operator=(PacketItem&& other) noexcept {
        if (this != &other) {
            reset();
            packet = other.packet;
            timings = other.timings;
            other.packet = nullptr;
            other.timings = {};
        }
        return *this;
    }

    ~PacketItem() {
        reset();
    }

    void reset() {
        if (packet) {
            av_packet_free(&packet);
        }
        timings = {};
    }
};

struct DecodedFrameItem {
    FrameImage frame;
    DecodeTimings timings;
    double decode_ms = 0.0;
};

struct FramePair {
    FrameImage lens0;
    FrameImage lens1;
    DecodeTimings decode_timings;
    double decode_ms = 0.0;
};

enum class UploadMode {
    Direct,
    Pbo
};

enum class DecodeMode {
    Sequential,
    Parallel
};

struct AppOptions {
    std::string path;
    bool benchmark = false;
    int benchmark_frames = 300;
    UploadMode upload_mode = UploadMode::Direct;
    DecodeMode decode_mode = DecodeMode::Sequential;
};

struct BenchmarkStats {
    int frames = 0;
    double wall_ms = 0.0;
    double decode_ms = 0.0;
    double demux_ms = 0.0;
    double send_ms = 0.0;
    double receive_ms = 0.0;
    double transfer_ms = 0.0;
    double frame_ref_ms = 0.0;
    double upload_ms = 0.0;
    double draw_ms = 0.0;
    double swap_ms = 0.0;

    void add(const FrameTimings& timings) {
        ++frames;
        wall_ms += timings.frame_ms;
        decode_ms += timings.decode_ms;
        demux_ms += timings.demux_ms;
        send_ms += timings.send_ms;
        receive_ms += timings.receive_ms;
        transfer_ms += timings.transfer_ms;
        frame_ref_ms += timings.frame_ref_ms;
        upload_ms += timings.upload_ms;
        draw_ms += timings.draw_ms;
        swap_ms += timings.swap_ms;
    }

    double average(double value) const {
        return frames > 0 ? value / static_cast<double>(frames) : 0.0;
    }
};

struct DecoderQueueStats {
    int depth = 0;
    int capacity = 0;
    uint64_t produced = 0;
    uint64_t consumed = 0;
};

struct LiveStatsWindow {
    using Clock = std::chrono::steady_clock;

    explicit LiveStatsWindow(Clock::time_point start) : window_start(start) {}

    void add(const FrameTimings& timings, bool presented_new_frame, bool starved) {
        ++render_frames;
        draw_ms += timings.draw_ms;
        swap_ms += timings.swap_ms;
        frame_ms += timings.frame_ms;
        queue_depth_sum += timings.queue_depth;
        queue_capacity = timings.queue_capacity;
        if (starved) {
            ++starve_count;
        }
        if (presented_new_frame) {
            ++video_frames;
            decode_ms += timings.decode_ms;
            demux_ms += timings.demux_ms;
            send_ms += timings.send_ms;
            receive_ms += timings.receive_ms;
            transfer_ms += timings.transfer_ms;
            frame_ref_ms += timings.frame_ref_ms;
            upload_ms += timings.upload_ms;
        }
    }

    bool ready(Clock::time_point now) const {
        return std::chrono::duration<double>(now - window_start).count() >= 0.25;
    }

    FrameTimings publish(Clock::time_point now, const std::string& path_label) {
        const double elapsed = std::max(std::chrono::duration<double>(now - window_start).count(), 0.000001);
        FrameTimings result;
        result.video_path = path_label;
        result.fps = static_cast<double>(render_frames) / elapsed;
        result.video_fps = static_cast<double>(video_frames) / elapsed;
        result.frame_ms = average(frame_ms, render_frames);
        result.draw_ms = average(draw_ms, render_frames);
        result.swap_ms = average(swap_ms, render_frames);
        result.decode_ms = average(decode_ms, video_frames);
        result.demux_ms = average(demux_ms, video_frames);
        result.send_ms = average(send_ms, video_frames);
        result.receive_ms = average(receive_ms, video_frames);
        result.transfer_ms = average(transfer_ms, video_frames);
        result.frame_ref_ms = average(frame_ref_ms, video_frames);
        result.upload_ms = average(upload_ms, video_frames);
        result.queue_depth = average(queue_depth_sum, render_frames);
        result.queue_capacity = queue_capacity;
        result.starve_count = starve_count;
        reset(now);
        return result;
    }

private:
    static double average(double value, int count) {
        return count > 0 ? value / static_cast<double>(count) : 0.0;
    }

    void reset(Clock::time_point start) {
        window_start = start;
        render_frames = 0;
        video_frames = 0;
        decode_ms = 0.0;
        demux_ms = 0.0;
        send_ms = 0.0;
        receive_ms = 0.0;
        transfer_ms = 0.0;
        frame_ref_ms = 0.0;
        upload_ms = 0.0;
        frame_ms = 0.0;
        draw_ms = 0.0;
        swap_ms = 0.0;
        queue_depth_sum = 0.0;
        queue_capacity = 0;
        starve_count = 0;
    }

    Clock::time_point window_start;
    int render_frames = 0;
    int video_frames = 0;
    double decode_ms = 0.0;
    double demux_ms = 0.0;
    double send_ms = 0.0;
    double receive_ms = 0.0;
    double transfer_ms = 0.0;
    double frame_ref_ms = 0.0;
    double upload_ms = 0.0;
    double frame_ms = 0.0;
    double draw_ms = 0.0;
    double swap_ms = 0.0;
    double queue_depth_sum = 0.0;
    int queue_capacity = 0;
    int starve_count = 0;
};

struct ViewBasis {
    Vec3 forward;
    Vec3 right;
    Vec3 up;
};

ViewBasis make_view_basis(double yaw, double pitch, double fov_y, double aspect) {
    const float t = static_cast<float>(std::tan(fov_y * 3.14159265358979323846 / 360.0));
    const float aspect_scale = static_cast<float>(aspect) * t;
    return {
        rotate_shader_view({0.0f, 0.0f, 1.0f}, yaw, pitch),
        rotate_shader_view({aspect_scale, 0.0f, 0.0f}, yaw, pitch),
        rotate_shader_view({0.0f, -t, 0.0f}, yaw, pitch)
    };
}

struct GpuStats {
    bool available = false;
    std::string error;
    double gpu_util = 0.0;
    double decoder_util = 0.0;
    double memory_util = 0.0;
    double temperature = 0.0;
    double power_draw = 0.0;
    double memory_used = 0.0;
    double memory_total = 0.0;
    double graphics_clock = 0.0;
    double video_clock = 0.0;
};

template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(std::size_t capacity)
        : capacity_(std::max<std::size_t>(capacity, 1)) {}

    BoundedQueue(const BoundedQueue&) = delete;
    BoundedQueue& operator=(const BoundedQueue&) = delete;

    bool push(T item) {
        std::unique_lock<std::mutex> lock(mutex_);
        space_ready_.wait(lock, [&] {
            return closed_ || queue_.size() < capacity_;
        });
        if (closed_) {
            return false;
        }
        queue_.push_back(std::move(item));
        data_ready_.notify_one();
        return true;
    }

    bool pop(T& out) {
        std::unique_lock<std::mutex> lock(mutex_);
        data_ready_.wait(lock, [&] {
            return closed_ || !queue_.empty();
        });
        if (queue_.empty()) {
            return false;
        }
        out = std::move(queue_.front());
        queue_.pop_front();
        space_ready_.notify_one();
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        data_ready_.notify_all();
        space_ready_.notify_all();
    }

    int size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return static_cast<int>(queue_.size());
    }

    int capacity() const {
        return static_cast<int>(capacity_);
    }

private:
    std::size_t capacity_ = 1;
    mutable std::mutex mutex_;
    std::condition_variable data_ready_;
    std::condition_variable space_ready_;
    std::deque<T> queue_;
    bool closed_ = false;
};

std::string av_error(int err) {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> buf{};
    av_strerror(err, buf.data(), buf.size());
    return std::string(buf.data());
}

void check_av(int err, const char* what) {
    if (err < 0) {
        throw std::runtime_error(std::string(what) + ": " + av_error(err));
    }
}

std::string trim(std::string s) {
    const auto begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return {};
    }
    const auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) {
        out.push_back(trim(item));
    }
    return out;
}

double parse_double_or_zero(const std::string& text) {
    try {
        return std::stod(text);
    } catch (...) {
        return 0.0;
    }
}

double rational_to_double(AVRational r) {
    if (r.num == 0 || r.den == 0) {
        return 0.0;
    }
    return av_q2d(r);
}

std::string format_time(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) {
        seconds = 0.0;
    }
    const auto total = static_cast<int64_t>(std::llround(seconds));
    const auto h = total / 3600;
    const auto m = (total % 3600) / 60;
    const auto s = total % 60;
    std::ostringstream out;
    if (h > 0) {
        out << h << ':' << std::setw(2) << std::setfill('0') << m << ':' << std::setw(2) << s;
    } else {
        out << m << ':' << std::setw(2) << std::setfill('0') << s;
    }
    return out.str();
}

std::string format_mbps(int64_t bits_per_second) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << (static_cast<double>(bits_per_second) / 1'000'000.0) << " Mbps";
    return out.str();
}

std::string format_ms(double ms) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << ms << " ms";
    return out.str();
}

int parse_positive_int(const std::string& text, const char* option_name) {
    try {
        std::size_t parsed = 0;
        const int value = std::stoi(text, &parsed);
        if (parsed != text.size() || value <= 0) {
            throw std::invalid_argument("invalid");
        }
        return value;
    } catch (...) {
        throw std::runtime_error(std::string("invalid positive integer for ") + option_name + ": " + text);
    }
}

void print_usage() {
    std::cerr << "usage: osmo360-player [--benchmark[=frames]] [--upload=direct|pbo] [--decode=sequential|parallel] /path/to/video.OSV\n";
}

UploadMode parse_upload_mode(const std::string& text) {
    if (text == "direct") {
        return UploadMode::Direct;
    }
    if (text == "pbo") {
        return UploadMode::Pbo;
    }
    throw std::runtime_error("invalid upload mode: " + text + " (expected direct or pbo)");
}

DecodeMode parse_decode_mode(const std::string& text) {
    if (text == "sequential") {
        return DecodeMode::Sequential;
    }
    if (text == "parallel") {
        return DecodeMode::Parallel;
    }
    throw std::runtime_error("invalid decode mode: " + text + " (expected sequential or parallel)");
}

AppOptions parse_args(int argc, char** argv) {
    AppOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            std::exit(0);
        }
        if (arg == "--benchmark") {
            options.benchmark = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                options.benchmark_frames = parse_positive_int(argv[++i], "--benchmark");
            }
            continue;
        }
        constexpr const char* benchmark_prefix = "--benchmark=";
        if (arg.rfind(benchmark_prefix, 0) == 0) {
            options.benchmark = true;
            options.benchmark_frames = parse_positive_int(arg.substr(std::string(benchmark_prefix).size()), "--benchmark");
            continue;
        }
        constexpr const char* upload_prefix = "--upload=";
        if (arg.rfind(upload_prefix, 0) == 0) {
            options.upload_mode = parse_upload_mode(arg.substr(std::string(upload_prefix).size()));
            continue;
        }
        if (arg == "--pbo-upload") {
            options.upload_mode = UploadMode::Pbo;
            continue;
        }
        constexpr const char* decode_prefix = "--decode=";
        if (arg.rfind(decode_prefix, 0) == 0) {
            options.decode_mode = parse_decode_mode(arg.substr(std::string(decode_prefix).size()));
            continue;
        }
        if (!arg.empty() && arg[0] == '-') {
            throw std::runtime_error("unknown option: " + arg);
        }
        if (!options.path.empty()) {
            throw std::runtime_error("multiple input paths provided");
        }
        options.path = arg;
    }
    if (options.path.empty()) {
        print_usage();
        throw std::runtime_error("missing input path");
    }
    return options;
}

const char* upload_mode_name(UploadMode mode) {
    switch (mode) {
        case UploadMode::Direct:
            return "direct";
        case UploadMode::Pbo:
            return "pbo";
    }
    return "unknown";
}

const char* decode_mode_name(DecodeMode mode) {
    switch (mode) {
        case DecodeMode::Sequential:
            return "sequential";
        case DecodeMode::Parallel:
            return "parallel";
    }
    return "unknown";
}

class StreamDecoder {
public:
    StreamDecoder() = default;
    StreamDecoder(const StreamDecoder&) = delete;
    StreamDecoder& operator=(const StreamDecoder&) = delete;

    ~StreamDecoder() {
        if (ctx_) {
            avcodec_free_context(&ctx_);
        }
        if (frame_) {
            av_frame_free(&frame_);
        }
    }

    void open(AVFormatContext* fmt, int stream_index, bool prefer_nvdec) {
        fmt_ = fmt;
        stream_index_ = stream_index;
        stream_ = fmt->streams[stream_index];

        const AVCodec* codec = nullptr;
        if (prefer_nvdec && stream_->codecpar->codec_id == AV_CODEC_ID_HEVC) {
            codec = avcodec_find_decoder_by_name("hevc_cuvid");
            if (codec) {
                using_nvdec_ = true;
            }
        }
        if (!codec) {
            codec = avcodec_find_decoder(stream_->codecpar->codec_id);
            using_nvdec_ = false;
        }
        if (!codec) {
            throw std::runtime_error("No decoder found for stream " + std::to_string(stream_index));
        }

        ctx_ = avcodec_alloc_context3(codec);
        if (!ctx_) {
            throw std::runtime_error("Could not allocate codec context");
        }
        check_av(avcodec_parameters_to_context(ctx_, stream_->codecpar), "avcodec_parameters_to_context");
        ctx_->pkt_timebase = stream_->time_base;
        check_av(avcodec_open2(ctx_, codec, nullptr), "avcodec_open2");

        info_.stream_index = stream_index;
        info_.decoder = codec->name ? codec->name : "unknown";
        info_.codec = avcodec_get_name(stream_->codecpar->codec_id);
        info_.pixel_format = ctx_->pix_fmt >= 0 ? av_get_pix_fmt_name(ctx_->pix_fmt) : "unknown";
        info_.width = stream_->codecpar->width;
        info_.height = stream_->codecpar->height;
        info_.fps = rational_to_double(stream_->avg_frame_rate.num ? stream_->avg_frame_rate : stream_->r_frame_rate);
        info_.bit_rate = stream_->codecpar->bit_rate;
        info_.nvdec = using_nvdec_;

        frame_ = av_frame_alloc();
        if (!frame_) {
            throw std::runtime_error("Could not allocate AVFrame");
        }

        std::cerr << "video stream " << stream_index
                  << ": decoder=" << codec->name
                  << " source=" << stream_->codecpar->width << "x" << stream_->codecpar->height
                  << " pix_fmt=" << (ctx_->pix_fmt >= 0 ? av_get_pix_fmt_name(ctx_->pix_fmt) : "unknown")
                  << (using_nvdec_ ? " (NVDEC/CUVID)" : " (software)")
                  << "\n";
    }

    int stream_index() const {
        return stream_index_;
    }

    bool using_nvdec() const {
        return using_nvdec_;
    }

    const VideoStreamInfo& info() const {
        return info_;
    }

    void send_packet(const AVPacket* packet, DecodeTimings& timings) {
        const auto start = std::chrono::steady_clock::now();
        int err = avcodec_send_packet(ctx_, packet);
        const auto done = std::chrono::steady_clock::now();
        timings.send_ms += std::chrono::duration<double, std::milli>(done - start).count();
        if (err == AVERROR(EAGAIN)) {
            return;
        }
        check_av(err, "avcodec_send_packet");
    }

    void flush() {
        if (!flushed_) {
            check_av(avcodec_send_packet(ctx_, nullptr), "avcodec_send_packet(flush)");
            flushed_ = true;
        }
    }

    bool receive(FrameImage& out, DecodeTimings& timings) {
        const auto receive_start = std::chrono::steady_clock::now();
        int err = avcodec_receive_frame(ctx_, frame_);
        const auto receive_done = std::chrono::steady_clock::now();
        timings.receive_ms += std::chrono::duration<double, std::milli>(receive_done - receive_start).count();
        if (err == AVERROR(EAGAIN) || err == AVERROR_EOF) {
            return false;
        }
        check_av(err, "avcodec_receive_frame");

        const int64_t pts = frame_->best_effort_timestamp;
        UniqueAvFrame owned(av_frame_alloc());
        if (!owned) {
            throw std::runtime_error("Could not allocate output AVFrame");
        }

        if (is_hardware_frame(static_cast<AVPixelFormat>(frame_->format))) {
            const auto transfer_start = std::chrono::steady_clock::now();
            check_av(av_hwframe_transfer_data(owned.get(), frame_, 0), "av_hwframe_transfer_data");
            const auto transfer_done = std::chrono::steady_clock::now();
            timings.transfer_ms += std::chrono::duration<double, std::milli>(transfer_done - transfer_start).count();
            const auto ref_start = std::chrono::steady_clock::now();
            check_av(av_frame_copy_props(owned.get(), frame_), "av_frame_copy_props");
            const auto ref_done = std::chrono::steady_clock::now();
            timings.frame_ref_ms += std::chrono::duration<double, std::milli>(ref_done - ref_start).count();
        } else {
            const auto ref_start = std::chrono::steady_clock::now();
            check_av(av_frame_ref(owned.get(), frame_), "av_frame_ref");
            const auto ref_done = std::chrono::steady_clock::now();
            timings.frame_ref_ms += std::chrono::duration<double, std::milli>(ref_done - ref_start).count();
        }

        out.take(owned.release(), pts == AV_NOPTS_VALUE ? 0.0 : pts * av_q2d(stream_->time_base));
        av_frame_unref(frame_);
        return true;
    }

private:
    static bool is_hardware_frame(AVPixelFormat fmt) {
        const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(fmt);
        return desc && (desc->flags & AV_PIX_FMT_FLAG_HWACCEL);
    }

    AVFormatContext* fmt_ = nullptr;
    AVStream* stream_ = nullptr;
    AVCodecContext* ctx_ = nullptr;
    AVFrame* frame_ = nullptr;
    int stream_index_ = -1;
    bool using_nvdec_ = false;
    bool flushed_ = false;
    VideoStreamInfo info_;
};

class OsmoMovie {
public:
    explicit OsmoMovie(const std::string& path) {
        check_av(avformat_open_input(&fmt_, path.c_str(), nullptr, nullptr), "avformat_open_input");
        check_av(avformat_find_stream_info(fmt_, nullptr), "avformat_find_stream_info");

        std::vector<int> video_streams;
        for (unsigned i = 0; i < fmt_->nb_streams; ++i) {
            const AVCodecParameters* params = fmt_->streams[i]->codecpar;
            if (params->codec_type == AVMEDIA_TYPE_VIDEO && params->codec_id == AV_CODEC_ID_HEVC) {
                video_streams.push_back(static_cast<int>(i));
            }
            if (params->codec_type == AVMEDIA_TYPE_AUDIO && audio_stream_ == -1) {
                audio_stream_ = static_cast<int>(i);
            }
        }

        if (video_streams.size() < 2) {
            throw std::runtime_error("Expected at least two HEVC video streams in Osmo dual-fisheye file");
        }

        decoders_[0].open(fmt_, video_streams[0], true);
        decoders_[1].open(fmt_, video_streams[1], true);

        media_info_.file_name = std::filesystem::path(path).filename().string();
        media_info_.duration = fmt_->duration > 0 ? fmt_->duration / static_cast<double>(AV_TIME_BASE) : 0.0;
        media_info_.has_audio = audio_stream_ >= 0;
        media_info_.video = {decoders_[0].info(), decoders_[1].info()};

        std::cerr << "audio stream: " << (audio_stream_ >= 0 ? std::to_string(audio_stream_) : "none") << "\n";
        std::cerr << "duration: " << (fmt_->duration > 0 ? fmt_->duration / static_cast<double>(AV_TIME_BASE) : 0.0) << "s\n";
    }

    OsmoMovie(const OsmoMovie&) = delete;
    OsmoMovie& operator=(const OsmoMovie&) = delete;

    ~OsmoMovie() {
        if (packet_) {
            av_packet_free(&packet_);
        }
        if (fmt_) {
            avformat_close_input(&fmt_);
        }
    }

    bool next_pair(FrameImage& lens0, FrameImage& lens1, DecodeTimings& timings) {
        bool have0 = false;
        bool have1 = false;

        while (!have0 || !have1) {
            FrameImage frame;
            int lens = -1;
            if (!read_decoded_frame(frame, lens, timings)) {
                return have0 && have1;
            }
            if (lens == 0) {
                lens0 = std::move(frame);
                have0 = true;
            } else if (lens == 1) {
                lens1 = std::move(frame);
                have1 = true;
            }
        }
        return true;
    }

    const MediaInfo& media_info() const {
        return media_info_;
    }

    bool read_packet(PacketItem& out, int& lens) {
        if (!packet_) {
            packet_ = av_packet_alloc();
            if (!packet_) {
                throw std::runtime_error("Could not allocate AVPacket");
            }
        }

        for (;;) {
            DecodeTimings timings;
            const auto demux_start = std::chrono::steady_clock::now();
            const int err = av_read_frame(fmt_, packet_);
            const auto demux_done = std::chrono::steady_clock::now();
            timings.demux_ms += std::chrono::duration<double, std::milli>(demux_done - demux_start).count();
            if (err == AVERROR_EOF) {
                return false;
            }
            check_av(err, "av_read_frame");

            lens = packet_lens(packet_->stream_index);
            if (lens < 0) {
                av_packet_unref(packet_);
                continue;
            }

            PacketItem item;
            item.packet = av_packet_alloc();
            if (!item.packet) {
                av_packet_unref(packet_);
                throw std::runtime_error("Could not allocate queued packet");
            }
            check_av(av_packet_ref(item.packet, packet_), "av_packet_ref");
            item.timings = timings;
            av_packet_unref(packet_);
            out = std::move(item);
            return true;
        }
    }

    void send_packet(int lens, const AVPacket* packet, DecodeTimings& timings) {
        decoders_[static_cast<std::size_t>(lens)].send_packet(packet, timings);
    }

    bool receive_frame(int lens, FrameImage& out, DecodeTimings& timings) {
        return decoders_[static_cast<std::size_t>(lens)].receive(out, timings);
    }

    void flush_decoder(int lens) {
        decoders_[static_cast<std::size_t>(lens)].flush();
    }

private:
    int packet_lens(int stream_index) const {
        for (int i = 0; i < 2; ++i) {
            if (stream_index == decoders_[static_cast<std::size_t>(i)].stream_index()) {
                return i;
            }
        }
        return -1;
    }

    bool read_decoded_frame(FrameImage& out, int& lens, DecodeTimings& timings) {
        for (;;) {
            for (int i = 0; i < 2; ++i) {
                if (decoders_[i].receive(out, timings)) {
                    lens = i;
                    return true;
                }
            }

            if (eof_) {
                return false;
            }

            if (!packet_) {
                packet_ = av_packet_alloc();
                if (!packet_) {
                    throw std::runtime_error("Could not allocate AVPacket");
                }
            }

            const auto demux_start = std::chrono::steady_clock::now();
            int err = av_read_frame(fmt_, packet_);
            const auto demux_done = std::chrono::steady_clock::now();
            timings.demux_ms += std::chrono::duration<double, std::milli>(demux_done - demux_start).count();
            if (err == AVERROR_EOF) {
                eof_ = true;
                decoders_[0].flush();
                decoders_[1].flush();
                continue;
            }
            check_av(err, "av_read_frame");

            for (int i = 0; i < 2; ++i) {
                if (packet_->stream_index == decoders_[i].stream_index()) {
                    decoders_[i].send_packet(packet_, timings);
                    break;
                }
            }
            av_packet_unref(packet_);
        }
    }

    AVFormatContext* fmt_ = nullptr;
    AVPacket* packet_ = nullptr;
    std::array<StreamDecoder, 2> decoders_;
    int audio_stream_ = -1;
    bool eof_ = false;
    MediaInfo media_info_;
};

class AsyncFrameDecoder {
public:
    explicit AsyncFrameDecoder(OsmoMovie& movie, std::size_t max_pairs = 4, DecodeMode mode = DecodeMode::Sequential)
        : movie_(movie),
          max_pairs_(std::max<std::size_t>(max_pairs, 1)),
          mode_(mode),
          packet_queue0_(32),
          packet_queue1_(32),
          frame_queue0_(8),
          frame_queue1_(8) {
        if (mode_ == DecodeMode::Parallel) {
            demux_thread_ = std::thread([this] { demux_loop(); });
            decoder0_thread_ = std::thread([this] { decoder_loop(0); });
            decoder1_thread_ = std::thread([this] { decoder_loop(1); });
            pairer_thread_ = std::thread([this] { pairer_loop(); });
        } else {
            sequential_thread_ = std::thread([this] { sequential_loop(); });
        }
    }

    AsyncFrameDecoder(const AsyncFrameDecoder&) = delete;
    AsyncFrameDecoder& operator=(const AsyncFrameDecoder&) = delete;

    ~AsyncFrameDecoder() {
        stop_all();
        if (demux_thread_.joinable()) {
            demux_thread_.join();
        }
        if (decoder0_thread_.joinable()) {
            decoder0_thread_.join();
        }
        if (decoder1_thread_.joinable()) {
            decoder1_thread_.join();
        }
        if (pairer_thread_.joinable()) {
            pairer_thread_.join();
        }
        if (sequential_thread_.joinable()) {
            sequential_thread_.join();
        }
    }

    bool try_pop(FramePair& out) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (queue_.empty()) {
            rethrow_if_failed();
            return false;
        }
        out = std::move(queue_.front());
        queue_.pop_front();
        ++consumed_;
        space_ready_.notify_one();
        return true;
    }

    bool wait_pop(FramePair& out) {
        std::unique_lock<std::mutex> lock(mutex_);
        data_ready_.wait(lock, [&] {
            return stopping_.load() || finished_ || failure_ || !queue_.empty();
        });
        if (!queue_.empty()) {
            out = std::move(queue_.front());
            queue_.pop_front();
            ++consumed_;
            space_ready_.notify_one();
            return true;
        }
        rethrow_if_failed();
        return false;
    }

    bool drained() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return finished_ && queue_.empty();
    }

    DecoderQueueStats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return {
            static_cast<int>(queue_.size()),
            static_cast<int>(max_pairs_),
            produced_,
            consumed_
        };
    }

private:
    void sequential_loop() {
        try {
            for (;;) {
                if (stopping_.load()) {
                    return;
                }

                FramePair pair;
                const auto start = std::chrono::steady_clock::now();
                if (!movie_.next_pair(pair.lens0, pair.lens1, pair.decode_timings)) {
                    mark_finished();
                    return;
                }
                const auto done = std::chrono::steady_clock::now();
                pair.decode_ms = std::chrono::duration<double, std::milli>(done - start).count();
                if (!push_pair(std::move(pair))) {
                    return;
                }
            }
        } catch (...) {
            set_failure(std::current_exception());
        }
    }

    BoundedQueue<PacketItem>& packet_queue(int lens) {
        return lens == 0 ? packet_queue0_ : packet_queue1_;
    }

    BoundedQueue<DecodedFrameItem>& frame_queue(int lens) {
        return lens == 0 ? frame_queue0_ : frame_queue1_;
    }

    void demux_loop() {
        try {
            for (;;) {
                if (stopping_.load()) {
                    break;
                }

                PacketItem packet;
                int lens = -1;
                if (!movie_.read_packet(packet, lens)) {
                    break;
                }
                if (lens >= 0 && !packet_queue(lens).push(std::move(packet))) {
                    break;
                }
            }
            packet_queue0_.close();
            packet_queue1_.close();
        } catch (...) {
            set_failure(std::current_exception());
        }
    }

    void decoder_loop(int lens) {
        try {
            DecodeTimings pending;
            bool pending_started = false;
            auto pending_start = std::chrono::steady_clock::now();
            PacketItem packet;
            while (packet_queue(lens).pop(packet)) {
                if (!pending_started) {
                    pending_start = std::chrono::steady_clock::now();
                    pending_started = true;
                }
                add_decode_timings(pending, packet.timings);
                movie_.send_packet(lens, packet.packet, pending);
                packet.reset();
                if (!drain_available_frames(lens, pending, pending_started, pending_start)) {
                    frame_queue(lens).close();
                    return;
                }
            }

            if (!pending_started) {
                pending_start = std::chrono::steady_clock::now();
                pending_started = true;
            }
            movie_.flush_decoder(lens);
            drain_available_frames(lens, pending, pending_started, pending_start);
            frame_queue(lens).close();
        } catch (...) {
            set_failure(std::current_exception());
            frame_queue(lens).close();
        }
    }

    bool drain_available_frames(
        int lens,
        DecodeTimings& pending,
        bool& pending_started,
        std::chrono::steady_clock::time_point& pending_start) {
        for (;;) {
            if (!pending_started) {
                pending_start = std::chrono::steady_clock::now();
                pending_started = true;
            }

            FrameImage frame;
            if (!movie_.receive_frame(lens, frame, pending)) {
                return true;
            }

            DecodedFrameItem item;
            item.frame = std::move(frame);
            item.timings = pending;
            item.decode_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - pending_start).count();
            pending = {};
            pending_started = false;
            if (!frame_queue(lens).push(std::move(item))) {
                return false;
            }
        }
    }

    void pairer_loop() {
        try {
            for (;;) {
                DecodedFrameItem lens0;
                DecodedFrameItem lens1;
                if (!frame_queue0_.pop(lens0) || !frame_queue1_.pop(lens1)) {
                    break;
                }

                FramePair pair;
                pair.lens0 = std::move(lens0.frame);
                pair.lens1 = std::move(lens1.frame);
                pair.decode_timings = lens0.timings;
                add_decode_timings(pair.decode_timings, lens1.timings);
                pair.decode_ms = std::max(lens0.decode_ms, lens1.decode_ms);
                if (!push_pair(std::move(pair))) {
                    break;
                }
            }
            mark_finished();
        } catch (...) {
            set_failure(std::current_exception());
        }
    }

    bool push_pair(FramePair pair) {
        std::unique_lock<std::mutex> lock(mutex_);
        space_ready_.wait(lock, [&] {
            return stopping_.load() || failure_ || queue_.size() < max_pairs_;
        });
        if (stopping_.load() || failure_) {
            return false;
        }
        queue_.push_back(std::move(pair));
        ++produced_;
        data_ready_.notify_one();
        return true;
    }

    void mark_finished() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            finished_ = true;
        }
        data_ready_.notify_all();
        space_ready_.notify_all();
    }

    void set_failure(std::exception_ptr failure) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!failure_) {
                failure_ = failure;
            }
            finished_ = true;
        }
        packet_queue0_.close();
        packet_queue1_.close();
        frame_queue0_.close();
        frame_queue1_.close();
        data_ready_.notify_all();
        space_ready_.notify_all();
    }

    void stop_all() {
        stopping_.store(true);
        packet_queue0_.close();
        packet_queue1_.close();
        frame_queue0_.close();
        frame_queue1_.close();
        data_ready_.notify_all();
        space_ready_.notify_all();
    }

    void rethrow_if_failed() const {
        if (failure_) {
            std::rethrow_exception(failure_);
        }
    }

    OsmoMovie& movie_;
    std::size_t max_pairs_ = 4;
    DecodeMode mode_ = DecodeMode::Sequential;
    mutable std::mutex mutex_;
    std::condition_variable data_ready_;
    std::condition_variable space_ready_;
    std::deque<FramePair> queue_;
    BoundedQueue<PacketItem> packet_queue0_;
    BoundedQueue<PacketItem> packet_queue1_;
    BoundedQueue<DecodedFrameItem> frame_queue0_;
    BoundedQueue<DecodedFrameItem> frame_queue1_;
    std::thread demux_thread_;
    std::thread decoder0_thread_;
    std::thread decoder1_thread_;
    std::thread pairer_thread_;
    std::thread sequential_thread_;
    uint64_t produced_ = 0;
    uint64_t consumed_ = 0;
    std::atomic<bool> stopping_{false};
    bool finished_ = false;
    std::exception_ptr failure_;
};

GLuint compile_shader(GLenum type, const char* source) {
    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint length = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
        std::string log(static_cast<std::size_t>(length), '\0');
        glGetShaderInfoLog(shader, length, nullptr, log.data());
        throw std::runtime_error("Shader compile failed: " + log);
    }
    return shader;
}

GLuint link_program(const char* vertex_source, const char* fragment_source) {
    const GLuint vertex = compile_shader(GL_VERTEX_SHADER, vertex_source);
    const GLuint fragment = compile_shader(GL_FRAGMENT_SHADER, fragment_source);
    const GLuint program = glCreateProgram();
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glLinkProgram(program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);

    GLint ok = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint length = 0;
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
        std::string log(static_cast<std::size_t>(length), '\0');
        glGetProgramInfoLog(program, length, nullptr, log.data());
        throw std::runtime_error("Program link failed: " + log);
    }
    return program;
}

GLuint make_texture() {
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return tex;
}

struct PlaneTexture {
    GLuint id = 0;
    std::array<GLuint, 2> pbos{};
    std::size_t next_pbo = 0;
    int width = 0;
    int height = 0;
    GLenum internal_format = 0;
    GLenum pixel_format = 0;
    GLenum pixel_type = 0;
};

struct GpuFrameTextures {
    std::array<PlaneTexture, 3> planes;
};

struct FramePlaneInfo {
    int width = 0;
    int height = 0;
    int channels = 1;
    int bytes_per_sample = 1;
    const void* data = nullptr;
    int linesize = 0;
    GLenum internal_format = GL_R8;
    GLenum pixel_format = GL_RED;
    GLenum pixel_type = GL_UNSIGNED_BYTE;
};

FramePlaneInfo frame_plane_info(const FrameImage& frame, int plane) {
    if (!frame.frame || plane < 0 || plane >= frame_plane_count(frame.format)) {
        throw std::runtime_error("invalid video plane");
    }

    const bool high_bit_depth = frame_bit_depth(frame.format) > 8;
    FramePlaneInfo info;
    info.bytes_per_sample = high_bit_depth ? 2 : 1;
    info.pixel_type = high_bit_depth ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE;

    if (frame.format == FrameFormat::P010 || frame.format == FrameFormat::Nv12) {
        info.width = plane == 0 ? frame.width : (frame.width + 1) / 2;
        info.height = plane == 0 ? frame.height : (frame.height + 1) / 2;
        info.channels = plane == 0 ? 1 : 2;
    } else {
        info.width = plane == 0 ? frame.width : (frame.width + 1) / 2;
        info.height = plane == 0 ? frame.height : (frame.height + 1) / 2;
        info.channels = 1;
    }

    info.internal_format = info.channels == 2
        ? (high_bit_depth ? GL_RG16 : GL_RG8)
        : (high_bit_depth ? GL_R16 : GL_R8);
    info.pixel_format = info.channels == 2 ? GL_RG : GL_RED;
    info.data = frame.frame->data[plane];
    info.linesize = frame.frame->linesize[plane];
    if (!info.data || info.linesize <= 0) {
        throw std::runtime_error("unsupported negative or empty video plane linesize");
    }
    return info;
}

void init_video_textures(GpuFrameTextures& textures) {
    for (auto& plane : textures.planes) {
        plane.id = make_texture();
    }
}

void destroy_video_textures(GpuFrameTextures& textures) {
    for (auto& plane : textures.planes) {
        if (plane.id) {
            glDeleteTextures(1, &plane.id);
            plane.id = 0;
        }
        for (GLuint& pbo : plane.pbos) {
            if (pbo) {
                glDeleteBuffers(1, &pbo);
                pbo = 0;
            }
        }
        plane.next_pbo = 0;
    }
}

void upload_video_frame_direct(GpuFrameTextures& textures, const FrameImage& frame) {
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    for (int i = 0; i < frame_plane_count(frame.format); ++i) {
        const FramePlaneInfo info = frame_plane_info(frame, i);
        PlaneTexture& plane = textures.planes[static_cast<std::size_t>(i)];
        if (!plane.id) {
            plane.id = make_texture();
        }

        glBindTexture(GL_TEXTURE_2D, plane.id);
        if (plane.width != info.width ||
            plane.height != info.height ||
            plane.internal_format != info.internal_format ||
            plane.pixel_format != info.pixel_format ||
            plane.pixel_type != info.pixel_type) {
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                static_cast<GLint>(info.internal_format),
                info.width,
                info.height,
                0,
                info.pixel_format,
                info.pixel_type,
                nullptr);
            plane.width = info.width;
            plane.height = info.height;
            plane.internal_format = info.internal_format;
            plane.pixel_format = info.pixel_format;
            plane.pixel_type = info.pixel_type;
        }

        const int row_unit_bytes = info.channels * info.bytes_per_sample;
        if (info.linesize % row_unit_bytes != 0) {
            throw std::runtime_error("video plane linesize is not aligned to the pixel format");
        }
        const int row_length = info.linesize / row_unit_bytes;
        if (row_length < info.width) {
            throw std::runtime_error("video plane linesize is smaller than visible width");
        }
        glPixelStorei(GL_UNPACK_ROW_LENGTH, row_length);
        glTexSubImage2D(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            info.width,
            info.height,
            info.pixel_format,
            info.pixel_type,
            info.data);
    }
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
}

void upload_video_frame_pbo(GpuFrameTextures& textures, const FrameImage& frame) {
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    for (int i = 0; i < frame_plane_count(frame.format); ++i) {
        const FramePlaneInfo info = frame_plane_info(frame, i);
        PlaneTexture& plane = textures.planes[static_cast<std::size_t>(i)];
        if (!plane.id) {
            plane.id = make_texture();
        }

        glBindTexture(GL_TEXTURE_2D, plane.id);
        if (plane.width != info.width ||
            plane.height != info.height ||
            plane.internal_format != info.internal_format ||
            plane.pixel_format != info.pixel_format ||
            plane.pixel_type != info.pixel_type) {
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                static_cast<GLint>(info.internal_format),
                info.width,
                info.height,
                0,
                info.pixel_format,
                info.pixel_type,
                nullptr);
            plane.width = info.width;
            plane.height = info.height;
            plane.internal_format = info.internal_format;
            plane.pixel_format = info.pixel_format;
            plane.pixel_type = info.pixel_type;
        }

        const int row_unit_bytes = info.channels * info.bytes_per_sample;
        if (info.linesize % row_unit_bytes != 0) {
            throw std::runtime_error("video plane linesize is not aligned to the pixel format");
        }
        const int row_length = info.linesize / row_unit_bytes;
        if (row_length < info.width) {
            throw std::runtime_error("video plane linesize is smaller than visible width");
        }
        const std::size_t packed_row_bytes = static_cast<std::size_t>(info.width) * static_cast<std::size_t>(row_unit_bytes);
        const std::size_t packed_size = packed_row_bytes * static_cast<std::size_t>(info.height);
        if (packed_size == 0) {
            throw std::runtime_error("video plane has empty upload size");
        }

        const std::size_t pbo_slot = plane.next_pbo;
        plane.next_pbo = (plane.next_pbo + 1) % plane.pbos.size();
        GLuint& pbo = plane.pbos[pbo_slot];
        if (!pbo) {
            glGenBuffers(1, &pbo);
        }

        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
        glBufferData(GL_PIXEL_UNPACK_BUFFER, static_cast<GLsizeiptr>(packed_size), nullptr, GL_STREAM_DRAW);

        void* mapped = glMapBufferRange(
            GL_PIXEL_UNPACK_BUFFER,
            0,
            static_cast<GLsizeiptr>(packed_size),
            GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT);
        if (!mapped) {
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
            throw std::runtime_error("failed to map video upload PBO");
        }

        const auto* src = static_cast<const uint8_t*>(info.data);
        auto* dst = static_cast<uint8_t*>(mapped);
        for (int row = 0; row < info.height; ++row) {
            std::memcpy(
                dst + static_cast<std::size_t>(row) * packed_row_bytes,
                src + static_cast<std::size_t>(row) * static_cast<std::size_t>(info.linesize),
                packed_row_bytes);
        }
        if (glUnmapBuffer(GL_PIXEL_UNPACK_BUFFER) != GL_TRUE) {
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
            throw std::runtime_error("failed to unmap video upload PBO");
        }

        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glTexSubImage2D(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            info.width,
            info.height,
            info.pixel_format,
            info.pixel_type,
            nullptr);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    }
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
}

void upload_video_frame(GpuFrameTextures& textures, const FrameImage& frame, UploadMode mode) {
    if (mode == UploadMode::Pbo) {
        upload_video_frame_pbo(textures, frame);
    } else {
        upload_video_frame_direct(textures, frame);
    }
}

void bind_video_textures(const GpuFrameTextures& textures, int first_unit) {
    for (std::size_t i = 0; i < textures.planes.size(); ++i) {
        glActiveTexture(static_cast<GLenum>(GL_TEXTURE0 + first_unit + static_cast<int>(i)));
        glBindTexture(GL_TEXTURE_2D, textures.planes[i].id);
    }
}

void check_gl(const char* where) {
    const GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        throw std::runtime_error(std::string("OpenGL error at ") + where + ": 0x" + std::to_string(err));
    }
}

std::string find_monospace_font() {
    if (!FcInit()) {
        throw std::runtime_error("fontconfig initialization failed");
    }

    FcPattern* pattern = FcPatternCreate();
    FcPatternAddString(pattern, FC_FAMILY, reinterpret_cast<const FcChar8*>("monospace"));
    FcConfigSubstitute(nullptr, pattern, FcMatchPattern);
    FcDefaultSubstitute(pattern);

    FcResult result = FcResultNoMatch;
    FcPattern* match = FcFontMatch(nullptr, pattern, &result);
    FcPatternDestroy(pattern);
    if (!match) {
        throw std::runtime_error("could not find a monospace font");
    }

    FcChar8* file = nullptr;
    if (FcPatternGetString(match, FC_FILE, 0, &file) != FcResultMatch || !file) {
        FcPatternDestroy(match);
        throw std::runtime_error("fontconfig returned no font file");
    }

    std::string path(reinterpret_cast<const char*>(file));
    FcPatternDestroy(match);
    return path;
}

const char* overlay_vertex_shader = R"GLSL(
#version 330 core
layout (location = 0) in vec2 position;
uniform vec2 screen_size;
void main() {
    vec2 ndc = position / screen_size * 2.0 - 1.0;
    gl_Position = vec4(ndc.x, -ndc.y, 0.0, 1.0);
}
)GLSL";

const char* overlay_fragment_shader = R"GLSL(
#version 330 core
out vec4 color;
uniform vec4 draw_color;
void main() {
    color = draw_color;
}
)GLSL";

const char* text_vertex_shader = R"GLSL(
#version 330 core
layout (location = 0) in vec4 vertex;
out vec2 tex_coord;
uniform vec2 screen_size;
void main() {
    vec2 ndc = vertex.xy / screen_size * 2.0 - 1.0;
    gl_Position = vec4(ndc.x, -ndc.y, 0.0, 1.0);
    tex_coord = vertex.zw;
}
)GLSL";

const char* text_fragment_shader = R"GLSL(
#version 330 core
in vec2 tex_coord;
out vec4 color;
uniform sampler2D glyph_texture;
uniform vec4 text_color;
void main() {
    float alpha = texture(glyph_texture, tex_coord).r;
    color = vec4(text_color.rgb, text_color.a * alpha);
}
)GLSL";

class OverlayRenderer {
public:
    OverlayRenderer() {
        program_ = link_program(overlay_vertex_shader, overlay_fragment_shader);
        glGenVertexArrays(1, &vao_);
        glGenBuffers(1, &vbo_);
    }

    void destroy() {
        if (vbo_) {
            glDeleteBuffers(1, &vbo_);
            vbo_ = 0;
        }
        if (vao_) {
            glDeleteVertexArrays(1, &vao_);
            vao_ = 0;
        }
        if (program_) {
            glDeleteProgram(program_);
            program_ = 0;
        }
    }

    void rect(float x, float y, float w, float h, const std::array<float, 4>& color, int screen_w, int screen_h) {
        const std::array<float, 12> vertices{
            x, y, x + w, y, x + w, y + h,
            x, y, x + w, y + h, x, y + h
        };
        draw(GL_TRIANGLES, vertices.data(), static_cast<GLsizei>(vertices.size() / 2), color, screen_w, screen_h);
    }

    void line_strip(const std::vector<float>& vertices, const std::array<float, 4>& color, int screen_w, int screen_h, float width = 2.0f) {
        if (vertices.empty()) {
            return;
        }
        const GLfloat old_width = [] {
            GLfloat value = 1.0f;
            glGetFloatv(GL_LINE_WIDTH, &value);
            return value;
        }();
        glLineWidth(width);
        draw(GL_LINE_STRIP, vertices.data(), static_cast<GLsizei>(vertices.size() / 2), color, screen_w, screen_h);
        glLineWidth(old_width);
    }

    void lines(const std::vector<float>& vertices, const std::array<float, 4>& color, int screen_w, int screen_h, float width = 2.0f) {
        if (vertices.empty()) {
            return;
        }
        const GLfloat old_width = [] {
            GLfloat value = 1.0f;
            glGetFloatv(GL_LINE_WIDTH, &value);
            return value;
        }();
        glLineWidth(width);
        draw(GL_LINES, vertices.data(), static_cast<GLsizei>(vertices.size() / 2), color, screen_w, screen_h);
        glLineWidth(old_width);
    }

private:
    void draw(GLenum mode, const float* vertices, GLsizei vertex_count, const std::array<float, 4>& color, int screen_w, int screen_h) {
        glUseProgram(program_);
        glUniform2f(glGetUniformLocation(program_, "screen_size"), static_cast<float>(screen_w), static_cast<float>(screen_h));
        glUniform4f(glGetUniformLocation(program_, "draw_color"), color[0], color[1], color[2], color[3]);
        glBindVertexArray(vao_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertex_count * 2 * sizeof(float)), vertices, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), nullptr);
        glDrawArrays(mode, 0, vertex_count);
    }

    GLuint program_ = 0;
    GLuint vao_ = 0;
    GLuint vbo_ = 0;
};

class TextRenderer {
public:
    struct Glyph {
        GLuint texture = 0;
        int width = 0;
        int height = 0;
        int bearing_x = 0;
        int bearing_y = 0;
        unsigned advance = 0;
    };

    explicit TextRenderer(unsigned pixel_size = 16) : pixel_size_(pixel_size) {
        program_ = link_program(text_vertex_shader, text_fragment_shader);
        glGenVertexArrays(1, &vao_);
        glGenBuffers(1, &vbo_);

        FT_Library ft = nullptr;
        if (FT_Init_FreeType(&ft) != 0) {
            throw std::runtime_error("could not initialize FreeType");
        }

        const std::string font_path = find_monospace_font();
        FT_Face face = nullptr;
        if (FT_New_Face(ft, font_path.c_str(), 0, &face) != 0) {
            FT_Done_FreeType(ft);
            throw std::runtime_error("could not load font: " + font_path);
        }
        FT_Set_Pixel_Sizes(face, 0, pixel_size_);

        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        for (unsigned char c = 32; c < 127; ++c) {
            if (FT_Load_Char(face, c, FT_LOAD_RENDER) != 0) {
                continue;
            }
            GLuint texture = 0;
            glGenTextures(1, &texture);
            glBindTexture(GL_TEXTURE_2D, texture);
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_R8,
                static_cast<GLsizei>(face->glyph->bitmap.width),
                static_cast<GLsizei>(face->glyph->bitmap.rows),
                0,
                GL_RED,
                GL_UNSIGNED_BYTE,
                face->glyph->bitmap.buffer);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

            glyphs_.emplace(static_cast<char>(c), Glyph{
                texture,
                static_cast<int>(face->glyph->bitmap.width),
                static_cast<int>(face->glyph->bitmap.rows),
                face->glyph->bitmap_left,
                face->glyph->bitmap_top,
                static_cast<unsigned>(face->glyph->advance.x)
            });
        }

        FT_Done_Face(face);
        FT_Done_FreeType(ft);
    }

    void destroy() {
        for (auto& [_, glyph] : glyphs_) {
            if (glyph.texture) {
                glDeleteTextures(1, &glyph.texture);
                glyph.texture = 0;
            }
        }
        if (vbo_) {
            glDeleteBuffers(1, &vbo_);
            vbo_ = 0;
        }
        if (vao_) {
            glDeleteVertexArrays(1, &vao_);
            vao_ = 0;
        }
        if (program_) {
            glDeleteProgram(program_);
            program_ = 0;
        }
    }

    float line_height(float scale = 1.0f) const {
        return static_cast<float>(pixel_size_) * 1.45f * scale;
    }

    float width(const std::string& text, float scale = 1.0f) const {
        float total = 0.0f;
        for (char c : text) {
            const auto it = glyphs_.find(c);
            if (it != glyphs_.end()) {
                total += static_cast<float>(it->second.advance >> 6) * scale;
            }
        }
        return total;
    }

    void draw_line(
        const std::string& text,
        float x,
        float baseline_y,
        float scale,
        const std::array<float, 4>& color,
        int screen_w,
        int screen_h) {
        glUseProgram(program_);
        glUniform2f(glGetUniformLocation(program_, "screen_size"), static_cast<float>(screen_w), static_cast<float>(screen_h));
        glUniform4f(glGetUniformLocation(program_, "text_color"), color[0], color[1], color[2], color[3]);
        glUniform1i(glGetUniformLocation(program_, "glyph_texture"), 0);
        glActiveTexture(GL_TEXTURE0);
        glBindVertexArray(vao_);

        for (char c : text) {
            const auto it = glyphs_.find(c);
            if (it == glyphs_.end()) {
                continue;
            }
            const Glyph& ch = it->second;
            const float xpos = x + static_cast<float>(ch.bearing_x) * scale;
            const float ypos = baseline_y - static_cast<float>(ch.bearing_y) * scale;
            const float w = static_cast<float>(ch.width) * scale;
            const float h = static_cast<float>(ch.height) * scale;

            const std::array<float, 24> vertices{
                xpos,     ypos + h, 0.0f, 1.0f,
                xpos,     ypos,     0.0f, 0.0f,
                xpos + w, ypos,     1.0f, 0.0f,
                xpos,     ypos + h, 0.0f, 1.0f,
                xpos + w, ypos,     1.0f, 0.0f,
                xpos + w, ypos + h, 1.0f, 1.0f
            };

            glBindTexture(GL_TEXTURE_2D, ch.texture);
            glBindBuffer(GL_ARRAY_BUFFER, vbo_);
            glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices.size() * sizeof(float)), vertices.data(), GL_DYNAMIC_DRAW);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), nullptr);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            x += static_cast<float>(ch.advance >> 6) * scale;
        }
    }

private:
    unsigned pixel_size_ = 16;
    GLuint program_ = 0;
    GLuint vao_ = 0;
    GLuint vbo_ = 0;
    std::map<char, Glyph> glyphs_;
};

float text_block_width(const TextRenderer& text, const std::vector<std::string>& lines, float scale) {
    float w = 0.0f;
    for (const auto& line : lines) {
        w = std::max(w, text.width(line, scale));
    }
    return w;
}

void draw_text_block(
    TextRenderer& text,
    OverlayRenderer& overlay,
    const std::vector<std::string>& lines,
    float x,
    float y,
    float scale,
    int screen_w,
    int screen_h) {
    if (lines.empty()) {
        return;
    }
    const float pad = 8.0f;
    const float line_h = text.line_height(scale);
    const float block_w = text_block_width(text, lines, scale) + pad * 2.0f;
    const float block_h = line_h * static_cast<float>(lines.size()) + pad * 1.6f;
    overlay.rect(x, y, block_w, block_h, {0.02f, 0.025f, 0.03f, 0.68f}, screen_w, screen_h);
    overlay.rect(x, y, 3.0f, block_h, {0.2f, 0.75f, 1.0f, 0.85f}, screen_w, screen_h);

    float baseline = y + pad + line_h * 0.82f;
    for (const auto& line : lines) {
        text.draw_line(line, x + pad + 5.0f, baseline, scale, {0.86f, 0.92f, 0.96f, 0.95f}, screen_w, screen_h);
        baseline += line_h;
    }
}

void draw_text_block_corner(
    TextRenderer& text,
    OverlayRenderer& overlay,
    const std::vector<std::string>& lines,
    int corner,
    int screen_w,
    int screen_h) {
    const float scale = 0.82f;
    const float margin = 12.0f;
    const float pad = 8.0f;
    const float block_w = text_block_width(text, lines, scale) + pad * 2.0f + 5.0f;
    const float block_h = text.line_height(scale) * static_cast<float>(lines.size()) + pad * 1.6f;
    const bool right = corner == 1 || corner == 3;
    const bool bottom = corner >= 2;
    const float x = right ? static_cast<float>(screen_w) - block_w - margin : margin;
    const float y = bottom ? static_cast<float>(screen_h) - block_h - margin : margin;
    draw_text_block(text, overlay, lines, x, y, scale, screen_w, screen_h);
}

std::string shell_output(const char* command) {
    std::array<char, 512> buffer{};
    std::string result;
    FILE* pipe = popen(command, "r");
    if (!pipe) {
        return {};
    }
    while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe)) {
        result += buffer.data();
    }
    pclose(pipe);
    return result;
}

GpuStats poll_gpu_stats() {
    constexpr const char* command =
        "nvidia-smi --query-gpu=utilization.gpu,utilization.decoder,utilization.memory,"
        "temperature.gpu,power.draw,memory.used,memory.total,clocks.gr,clocks.video "
        "--format=csv,noheader,nounits 2>/dev/null";
    const std::string output = trim(shell_output(command));
    GpuStats stats;
    if (output.empty()) {
        stats.error = "nvidia-smi unavailable";
        return stats;
    }
    const auto values = split_csv_line(output);
    if (values.size() < 9) {
        stats.error = "nvidia-smi parse failed";
        return stats;
    }
    stats.available = true;
    stats.gpu_util = parse_double_or_zero(values[0]);
    stats.decoder_util = parse_double_or_zero(values[1]);
    stats.memory_util = parse_double_or_zero(values[2]);
    stats.temperature = parse_double_or_zero(values[3]);
    stats.power_draw = parse_double_or_zero(values[4]);
    stats.memory_used = parse_double_or_zero(values[5]);
    stats.memory_total = parse_double_or_zero(values[6]);
    stats.graphics_clock = parse_double_or_zero(values[7]);
    stats.video_clock = parse_double_or_zero(values[8]);
    return stats;
}

std::string one_decimal(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << value;
    return out.str();
}

std::string two_decimal(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << value;
    return out.str();
}

std::string signed_two_decimal(double value) {
    std::ostringstream out;
    out << std::showpos << std::fixed << std::setprecision(2) << value;
    return out.str();
}

std::string signed_one_decimal(double value) {
    std::ostringstream out;
    out << std::showpos << std::fixed << std::setprecision(1) << value;
    return out.str();
}

double radians_to_degrees(double radians) {
    return radians * 180.0 / 3.14159265358979323846;
}

std::vector<std::string> render_stats_lines(const FrameTimings& timings, const GpuStats& gpu, bool averaged) {
    std::vector<std::string> lines{
        averaged ? "render / hardware 4 hz avg" : "render / hardware raw",
        "render " + one_decimal(timings.fps) + " fps  video " + one_decimal(timings.video_fps) + " fps",
        "frame " + format_ms(timings.frame_ms),
        "path " + timings.video_path,
        "q " + one_decimal(timings.queue_depth) + "/" + std::to_string(timings.queue_capacity) + "  starve " + std::to_string(timings.starve_count),
        "decode " + format_ms(timings.decode_ms) + "  upload " + format_ms(timings.upload_ms),
        "demux " + format_ms(timings.demux_ms) + "  send " + format_ms(timings.send_ms),
        "recv " + format_ms(timings.receive_ms) + "  xfer " + format_ms(timings.transfer_ms),
        "ref " + format_ms(timings.frame_ref_ms),
        "draw " + format_ms(timings.draw_ms) + "  swap " + format_ms(timings.swap_ms),
    };
    if (gpu.available) {
        lines.push_back("gpu " + one_decimal(gpu.gpu_util) + "%  dec " + one_decimal(gpu.decoder_util) + "%  mem " + one_decimal(gpu.memory_util) + "%");
        lines.push_back("vram " + one_decimal(gpu.memory_used) + "/" + one_decimal(gpu.memory_total) + " MiB");
        lines.push_back("temp " + one_decimal(gpu.temperature) + " C  power " + one_decimal(gpu.power_draw) + " W");
        lines.push_back("clocks gr " + one_decimal(gpu.graphics_clock) + "  vid " + one_decimal(gpu.video_clock) + " MHz");
    } else {
        lines.push_back("gpu stats unavailable");
        if (!gpu.error.empty()) {
            lines.push_back(gpu.error);
        }
    }
    return lines;
}

void print_benchmark_summary(const BenchmarkStats& stats, const MediaInfo& media, const std::string& path_label) {
    const double avg_frame = stats.average(stats.wall_ms);
    const double fps = avg_frame > 0.0 ? 1000.0 / avg_frame : 0.0;
    std::cout << "benchmark frames " << stats.frames << "\n";
    std::cout << "path " << path_label << "\n";
    std::cout << "fps " << two_decimal(fps) << "  frame " << format_ms(avg_frame) << "\n";
    std::cout << "decode " << format_ms(stats.average(stats.decode_ms))
              << "  upload " << format_ms(stats.average(stats.upload_ms))
              << "  draw " << format_ms(stats.average(stats.draw_ms))
              << "  swap " << format_ms(stats.average(stats.swap_ms)) << "\n";
    std::cout << "demux " << format_ms(stats.average(stats.demux_ms))
              << "  send " << format_ms(stats.average(stats.send_ms))
              << "  recv " << format_ms(stats.average(stats.receive_ms))
              << "  xfer " << format_ms(stats.average(stats.transfer_ms))
              << "  ref " << format_ms(stats.average(stats.frame_ref_ms)) << "\n";
    std::cout << "source " << media.file_name
              << "  2x " << media.video[0].codec << " " << media.video[0].pixel_format
              << "  " << media.video[0].width << "x" << media.video[0].height
              << "  " << two_decimal(media.video[0].fps) << " fps"
              << "  " << format_mbps(media.video[0].bit_rate) << " per lens\n";
}

std::vector<std::string> playback_lines(double current_time, double duration, bool paused, bool eof, double source_fps) {
    const double pct = duration > 0.0 ? current_time / duration * 100.0 : 0.0;
    return {
        "playback",
        format_time(current_time) + " / " + format_time(duration) + "  " + one_decimal(pct) + "%",
        std::string("state ") + (eof ? "eof" : (paused ? "paused" : "playing")),
        "source fps " + two_decimal(source_fps)
    };
}

std::vector<std::string> video_stats_lines(const MediaInfo& media) {
    const auto& a = media.video[0];
    const auto& b = media.video[1];
    return {
        "video source",
        media.file_name,
        "type Osmo dual fisheye OSV",
        "streams 2x " + a.codec + " " + a.pixel_format,
        "lens0 " + std::to_string(a.width) + "x" + std::to_string(a.height) + " " + format_mbps(a.bit_rate),
        "lens1 " + std::to_string(b.width) + "x" + std::to_string(b.height) + " " + format_mbps(b.bit_rate),
        "fps " + two_decimal(a.fps) + "  duration " + format_time(media.duration),
        "decoder " + a.decoder + "/" + b.decoder + (a.nvdec && b.nvdec ? " NVDEC" : " software"),
        std::string("audio ") + (media.has_audio ? "AAC present" : "none")
    };
}

Vec3 view_direction(double yaw, double pitch) {
    const float cy = static_cast<float>(std::cos(yaw));
    const float sy = static_cast<float>(std::sin(yaw));
    const float cp = static_cast<float>(std::cos(pitch));
    const float sp = static_cast<float>(std::sin(pitch));
    return {sy * cp, -sp, cy * cp};
}

std::vector<std::string> orientation_lines(double yaw, double pitch, double roll, double fov_y) {
    const Vec3 dir = view_direction(yaw, pitch);
    return {
        "orientation",
        "x/y/z " + signed_two_decimal(dir.x) + " " + signed_two_decimal(dir.y) + " " + signed_two_decimal(dir.z),
        "yaw  " + signed_one_decimal(radians_to_degrees(yaw)) + " deg",
        "tilt " + signed_one_decimal(radians_to_degrees(pitch)) + " deg",
        "roll " + signed_one_decimal(radians_to_degrees(roll)) + " deg",
        "fov  " + one_decimal(fov_y) + " deg"
    };
}

const char* orientation_vertex_shader = R"GLSL(
#version 330 core
layout (location = 0) in vec3 position;
layout (location = 1) in vec4 vertex_color;
uniform mat4 mvp;
out vec4 color_in;
void main() {
    color_in = vertex_color;
    gl_Position = mvp * vec4(position, 1.0);
}
)GLSL";

const char* orientation_fragment_shader = R"GLSL(
#version 330 core
in vec4 color_in;
out vec4 color;
void main() {
    color = color_in;
}
)GLSL";

class OrientationRenderer {
public:
    struct Vertex {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float r = 1.0f;
        float g = 1.0f;
        float b = 1.0f;
        float a = 1.0f;
    };

    OrientationRenderer() {
        program_ = link_program(orientation_vertex_shader, orientation_fragment_shader);
        glGenVertexArrays(1, &vao_);
        glGenBuffers(1, &vbo_);
    }

    void destroy() {
        if (vbo_) {
            glDeleteBuffers(1, &vbo_);
            vbo_ = 0;
        }
        if (vao_) {
            glDeleteVertexArrays(1, &vao_);
            vao_ = 0;
        }
        if (program_) {
            glDeleteProgram(program_);
            program_ = 0;
        }
    }

    void draw(OverlayRenderer& overlay, TextRenderer& text, int screen_w, int screen_h, double yaw, double pitch, double roll, double fov_y) {
        const auto lines = orientation_lines(yaw, pitch, roll, fov_y);
        const float scale = 0.82f;
        const float text_w = text_block_width(text, lines, scale);
        const float line_h = text.line_height(scale);
        const int text_h = static_cast<int>(std::ceil(line_h * static_cast<float>(lines.size())));
        const int accent_w = 3;
        const int pad_x = 10;
        const int pad_y = 10;
        const int gap = 10;
        const int margin = 12;
        const int max_panel_w = std::max(screen_w - margin * 2, 180);
        const int max_panel_h = std::max(screen_h - margin * 2, 120);
        const int text_side_w = static_cast<int>(std::ceil(text_w));
        const int min_sphere_size = 82;
        const int content_max_w = std::max(max_panel_w - accent_w - pad_x * 2, 1);
        const int content_max_h = std::max(max_panel_h - pad_y * 2, 1);
        const bool horizontal = content_max_w >= text_side_w + gap + min_sphere_size;

        int sphere_size = 0;
        int content_w = 0;
        int content_h = 0;
        int sphere_rel_x = 0;
        int sphere_rel_y = 0;
        int text_rel_y = 0;
        bool draw_sphere = true;
        if (horizontal) {
            const int available_sphere_w = content_max_w - text_side_w - gap;
            sphere_size = std::clamp(std::min({132, available_sphere_w, content_max_h}), min_sphere_size, 132);
            content_w = text_side_w + gap + sphere_size;
            content_h = std::max(text_h, sphere_size);
            sphere_rel_x = accent_w + pad_x + text_side_w + gap;
            sphere_rel_y = pad_y + (content_h - sphere_size) / 2;
            text_rel_y = pad_y + (content_h - text_h) / 2;
        } else {
            const int stacked_gap = 8;
            const int available_sphere = std::min({112, content_max_w, content_max_h - text_h - stacked_gap});
            sphere_size = std::max(0, available_sphere);
            draw_sphere = sphere_size >= 36;
            content_w = std::max(text_side_w, draw_sphere ? sphere_size : 0);
            content_h = text_h + (draw_sphere ? stacked_gap + sphere_size : 0);
            sphere_rel_x = accent_w + pad_x + (content_w - sphere_size) / 2;
            sphere_rel_y = pad_y + text_h + stacked_gap;
            text_rel_y = pad_y;
        }

        const int panel_w = std::min(max_panel_w, accent_w + pad_x * 2 + content_w);
        const int panel_h = std::min(max_panel_h, pad_y * 2 + content_h);
        const int x = std::max(screen_w - panel_w - margin, margin);
        const int top_y = margin;
        const int text_x = x + accent_w + pad_x;
        const int viewport_x = x + sphere_rel_x;
        const int viewport_top_y = top_y + sphere_rel_y;
        const int viewport_y = std::max(screen_h - viewport_top_y - sphere_size, margin);

        overlay.rect(
            static_cast<float>(x),
            static_cast<float>(top_y),
            static_cast<float>(panel_w),
            static_cast<float>(panel_h),
            {0.02f, 0.025f, 0.03f, 0.62f},
            screen_w,
            screen_h);
        overlay.rect(
            static_cast<float>(x),
            static_cast<float>(top_y),
            3.0f,
            static_cast<float>(panel_h),
            {1.0f, 0.92f, 0.25f, 0.85f},
            screen_w,
            screen_h);

        if (draw_sphere) {
            GLint previous_viewport[4]{};
            glGetIntegerv(GL_VIEWPORT, previous_viewport);
            const GLboolean depth_was_enabled = glIsEnabled(GL_DEPTH_TEST);

            glViewport(viewport_x, viewport_y, sphere_size, sphere_size);
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LEQUAL);
            glClear(GL_DEPTH_BUFFER_BIT);

            const Mat4 proj = perspective(45.0f * 3.14159265358979323846f / 180.0f, 1.0f, 0.1f, 10.0f);
            const Mat4 view = look_at({2.2f, 1.5f, 2.6f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
            const Mat4 mvp = multiply(proj, view);

            draw_geometry(sphere_cage(), mvp, GL_LINES, 1.25f);
            draw_geometry(axis_rings(), mvp, GL_LINES, 2.5f);
            draw_geometry(axis_rods(), mvp, GL_LINES, 2.0f);
            draw_geometry(view_arrow(view_direction(yaw, pitch)), mvp, GL_LINES, 4.0f);

            if (!depth_was_enabled) {
                glDisable(GL_DEPTH_TEST);
            }
            glViewport(previous_viewport[0], previous_viewport[1], previous_viewport[2], previous_viewport[3]);
        }

        float baseline = static_cast<float>(top_y + text_rel_y) + line_h * 0.82f;
        for (const auto& line : lines) {
            text.draw_line(
                line,
                static_cast<float>(text_x),
                baseline,
                scale,
                {0.92f, 0.96f, 0.98f, 0.96f},
                screen_w,
                screen_h);
            baseline += text.line_height(scale);
        }
    }

private:
    static void push_line(std::vector<Vertex>& out, Vec3 a, Vec3 b, std::array<float, 4> color) {
        out.push_back({a.x, a.y, a.z, color[0], color[1], color[2], color[3]});
        out.push_back({b.x, b.y, b.z, color[0], color[1], color[2], color[3]});
    }

    static void push_polyline(std::vector<Vertex>& out, const std::vector<Vec3>& points, std::array<float, 4> color) {
        for (std::size_t i = 1; i < points.size(); ++i) {
            push_line(out, points[i - 1], points[i], color);
        }
    }

    static std::vector<Vec3> circle_points(int plane, float radius = 1.0f, float offset = 0.0f) {
        std::vector<Vec3> points;
        points.reserve(97);
        for (int i = 0; i <= 96; ++i) {
            const float t = static_cast<float>(i) / 96.0f * 2.0f * 3.14159265358979323846f;
            const float c = std::cos(t) * radius;
            const float s = std::sin(t) * radius;
            if (plane == 0) {
                points.push_back({offset, c, s});
            } else if (plane == 1) {
                points.push_back({c, offset, s});
            } else {
                points.push_back({c, s, offset});
            }
        }
        return points;
    }

    static std::vector<Vertex> sphere_cage() {
        std::vector<Vertex> out;
        const std::array<float, 4> color{0.72f, 0.82f, 0.92f, 0.28f};
        push_polyline(out, circle_points(0), color);
        push_polyline(out, circle_points(1), color);
        push_polyline(out, circle_points(2), color);
        for (float offset : {-0.55f, 0.55f}) {
            const float radius = std::sqrt(1.0f - offset * offset);
            push_polyline(out, circle_points(0, radius, offset), color);
            push_polyline(out, circle_points(1, radius, offset), color);
            push_polyline(out, circle_points(2, radius, offset), color);
        }
        return out;
    }

    static std::vector<Vertex> axis_rings() {
        std::vector<Vertex> out;
        push_polyline(out, circle_points(0, 1.03f), {1.0f, 0.16f, 0.16f, 0.95f});
        push_polyline(out, circle_points(1, 1.03f), {0.16f, 1.0f, 0.30f, 0.95f});
        push_polyline(out, circle_points(2, 1.03f), {0.18f, 0.46f, 1.0f, 0.95f});
        return out;
    }

    static std::vector<Vertex> axis_rods() {
        std::vector<Vertex> out;
        push_line(out, {-1.12f, 0.0f, 0.0f}, {1.12f, 0.0f, 0.0f}, {1.0f, 0.16f, 0.16f, 0.75f});
        push_line(out, {0.0f, -1.12f, 0.0f}, {0.0f, 1.12f, 0.0f}, {0.16f, 1.0f, 0.30f, 0.75f});
        push_line(out, {0.0f, 0.0f, -1.12f}, {0.0f, 0.0f, 1.12f}, {0.18f, 0.46f, 1.0f, 0.75f});
        return out;
    }

    static std::vector<Vertex> view_arrow(Vec3 dir) {
        std::vector<Vertex> out;
        dir = normalize(dir);
        Vec3 side = normalize(cross(dir, {0.0f, 1.0f, 0.0f}));
        if (std::abs(dot(side, side)) < 0.01f) {
            side = {1.0f, 0.0f, 0.0f};
        }
        Vec3 up = normalize(cross(side, dir));
        const Vec3 tip = dir * 1.18f;
        const Vec3 base = dir * 0.82f;
        const Vec3 wing_a = base + side * 0.14f + up * 0.08f;
        const Vec3 wing_b = base - side * 0.14f + up * 0.08f;
        const Vec3 wing_c = base + side * 0.14f - up * 0.08f;
        const Vec3 wing_d = base - side * 0.14f - up * 0.08f;
        const std::array<float, 4> shaft{1.0f, 0.94f, 0.18f, 1.0f};
        const std::array<float, 4> head{1.0f, 1.0f, 0.86f, 1.0f};
        push_line(out, {0.0f, 0.0f, 0.0f}, tip, shaft);
        push_line(out, tip, wing_a, head);
        push_line(out, tip, wing_b, head);
        push_line(out, tip, wing_c, head);
        push_line(out, tip, wing_d, head);
        return out;
    }

    void draw_geometry(const std::vector<Vertex>& vertices, const Mat4& mvp, GLenum mode, float line_width) {
        if (vertices.empty()) {
            return;
        }

        GLfloat previous_line_width = 1.0f;
        glGetFloatv(GL_LINE_WIDTH, &previous_line_width);
        glLineWidth(line_width);

        glUseProgram(program_);
        glUniformMatrix4fv(glGetUniformLocation(program_, "mvp"), 1, GL_FALSE, mvp.m.data());
        glBindVertexArray(vao_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices.size() * sizeof(Vertex)), vertices.data(), GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), nullptr);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex), reinterpret_cast<void*>(3 * sizeof(float)));
        glDrawArrays(mode, 0, static_cast<GLsizei>(vertices.size()));

        glLineWidth(previous_line_width);
    }

    GLuint program_ = 0;
    GLuint vao_ = 0;
    GLuint vbo_ = 0;
};

const char* vertex_shader = R"GLSL(
#version 330 core
const vec2 positions[3] = vec2[3](
    vec2(-1.0, -1.0),
    vec2( 3.0, -1.0),
    vec2(-1.0,  3.0)
);
out vec2 screen_uv;
void main() {
    vec2 p = positions[gl_VertexID];
    screen_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
)GLSL";

const char* fragment_shader = R"GLSL(
#version 330 core
in vec2 screen_uv;
out vec4 color;

uniform sampler2D lens0_y;
uniform sampler2D lens0_uv;
uniform sampler2D lens0_u;
uniform sampler2D lens0_v;
uniform sampler2D lens1_y;
uniform sampler2D lens1_uv;
uniform sampler2D lens1_u;
uniform sampler2D lens1_v;
uniform int lens0_layout;
uniform int lens1_layout;
uniform float lens0_value_scale;
uniform float lens1_value_scale;
uniform float roll_cos;
uniform float roll_sin;
uniform vec3 view_forward;
uniform vec3 view_right;
uniform vec3 view_up;

vec2 rotate_plane(vec2 p, float c, float s) {
    return vec2(c * p.x - s * p.y, s * p.x + c * p.y);
}

vec2 fisheye_uv(vec3 dir, int lens) {
    vec3 forward = lens == 0 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 0.0, -1.0);
    vec3 up = vec3(0.0, 1.0, 0.0);
    vec3 right = normalize(cross(forward, up));
    up = normalize(cross(right, forward));

    float cos_theta = clamp(dot(dir, forward), -1.0, 1.0);
    float theta = acos(cos_theta);
    float sin_theta = max(sin(theta), 0.00001);
    vec2 plane = vec2(dot(dir, right), dot(dir, up)) / sin_theta;

    plane = rotate_plane(plane, roll_cos, lens == 0 ? roll_sin : -roll_sin);

    float radius = theta / (0.5 * 3.141592653589793);
    vec2 uv = vec2(0.5) + plane * radius * 0.49;

    // FFmpeg frames upload top row first; invert V for OpenGL sampling.
    uv.y = 1.0 - uv.y;
    return uv;
}

vec3 bt709_limited_to_rgb(float y_code, float cb_code, float cr_code) {
    float y = max((y_code - 0.0625) * 1.16438356, 0.0);
    float cb = cb_code - 0.5;
    float cr = cr_code - 0.5;
    vec3 rgb;
    rgb.r = y + 1.79274107 * cr;
    rgb.g = y - 0.21324861 * cb - 0.53290933 * cr;
    rgb.b = y + 2.11240179 * cb;
    return clamp(rgb, 0.0, 1.0);
}

vec4 sample_lens0(vec2 uv) {
    float y = clamp(texture(lens0_y, uv).r * lens0_value_scale, 0.0, 1.0);
    float cb = 0.5;
    float cr = 0.5;
    if (lens0_layout == 1) {
        vec2 chroma = clamp(texture(lens0_uv, uv).rg * lens0_value_scale, 0.0, 1.0);
        cb = chroma.r;
        cr = chroma.g;
    } else {
        cb = clamp(texture(lens0_u, uv).r * lens0_value_scale, 0.0, 1.0);
        cr = clamp(texture(lens0_v, uv).r * lens0_value_scale, 0.0, 1.0);
    }
    return vec4(bt709_limited_to_rgb(y, cb, cr), 1.0);
}

vec4 sample_lens1(vec2 uv) {
    float y = clamp(texture(lens1_y, uv).r * lens1_value_scale, 0.0, 1.0);
    float cb = 0.5;
    float cr = 0.5;
    if (lens1_layout == 1) {
        vec2 chroma = clamp(texture(lens1_uv, uv).rg * lens1_value_scale, 0.0, 1.0);
        cb = chroma.r;
        cr = chroma.g;
    } else {
        cb = clamp(texture(lens1_u, uv).r * lens1_value_scale, 0.0, 1.0);
        cr = clamp(texture(lens1_v, uv).r * lens1_value_scale, 0.0, 1.0);
    }
    return vec4(bt709_limited_to_rgb(y, cb, cr), 1.0);
}

void main() {
    vec2 ndc = screen_uv * 2.0 - 1.0;
    vec3 dir = normalize(view_forward + ndc.x * view_right + ndc.y * view_up);

    float front_weight = dot(dir, vec3(0.0, 0.0, 1.0));
    if (front_weight >= 0.0) {
        vec2 uv = fisheye_uv(dir, 0);
        color = sample_lens0(uv);
    } else {
        vec2 uv = fisheye_uv(dir, 1);
        color = sample_lens1(uv);
    }
}
)GLSL";

class GlfwSession {
public:
    GlfwSession() {
        if (std::getenv("WAYLAND_DISPLAY")) {
            glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_WAYLAND);
        }
        if (!glfwInit()) {
            const char* description = nullptr;
            glfwGetError(&description);
            glfwInitHint(GLFW_PLATFORM, GLFW_ANY_PLATFORM);
            if (!glfwInit()) {
                throw std::runtime_error(std::string("Could not initialize GLFW: ") + (description ? description : "unknown error"));
            }
        }
    }

    GlfwSession(const GlfwSession&) = delete;
    GlfwSession& operator=(const GlfwSession&) = delete;

    ~GlfwSession() {
        glfwTerminate();
    }
};

int display_refresh_hz(GLFWwindow* window) {
    GLFWmonitor* monitor = glfwGetWindowMonitor(window);
    if (!monitor) {
        monitor = glfwGetPrimaryMonitor();
    }
    const GLFWvidmode* mode = monitor ? glfwGetVideoMode(monitor) : nullptr;
    if (mode && mode->refreshRate > 0) {
        return std::clamp(mode->refreshRate, 30, 240);
    }
    return 120;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const AppOptions options = parse_args(argc, argv);
        const std::string path = options.path;
        if (!std::filesystem::is_regular_file(path)) {
            std::cerr << "not a regular file: " << path << "\n";
            return 2;
        }

        OsmoMovie movie(path);
        AsyncFrameDecoder decoder(movie, options.benchmark ? 6 : 4, options.decode_mode);
        FramePair initial_pair;
        if (!decoder.wait_pop(initial_pair)) {
            throw std::runtime_error("Could not decode initial lens frames");
        }
        FrameImage lens0 = std::move(initial_pair.lens0);
        FrameImage lens1 = std::move(initial_pair.lens1);

        GlfwSession glfw;
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_CONTEXT_CREATION_API, GLFW_EGL_CONTEXT_API);
        glfwWindowHint(GLFW_DEPTH_BITS, 24);
        if (options.benchmark) {
            glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        }
        GLFWwindow* window = glfwCreateWindow(1280, 720, "osmo360-player", nullptr, nullptr);
        if (!window) {
            throw std::runtime_error("Could not create GLFW window");
        }
        glfwMakeContextCurrent(window);
        glfwSwapInterval(options.benchmark ? 0 : 1);
        const int render_cap_hz = options.benchmark ? 0 : display_refresh_hz(window);
        const auto render_cap_interval = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(render_cap_hz > 0 ? 1.0 / static_cast<double>(render_cap_hz) : 0.0));

        const GLuint program = link_program(vertex_shader, fragment_shader);
        GLuint vao = 0;
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        check_gl("initial VAO setup");

        GpuFrameTextures tex0;
        GpuFrameTextures tex1;
        init_video_textures(tex0);
        init_video_textures(tex1);
        upload_video_frame(tex0, lens0, options.upload_mode);
        upload_video_frame(tex1, lens1, options.upload_mode);
        check_gl("initial texture upload");
        OverlayRenderer overlay;
        OrientationRenderer orientation;
        TextRenderer text(16);

        glUseProgram(program);
        glUniform1i(glGetUniformLocation(program, "lens0_y"), 0);
        glUniform1i(glGetUniformLocation(program, "lens0_uv"), 1);
        glUniform1i(glGetUniformLocation(program, "lens0_u"), 1);
        glUniform1i(glGetUniformLocation(program, "lens0_v"), 2);
        glUniform1i(glGetUniformLocation(program, "lens1_y"), 3);
        glUniform1i(glGetUniformLocation(program, "lens1_uv"), 4);
        glUniform1i(glGetUniformLocation(program, "lens1_u"), 4);
        glUniform1i(glGetUniformLocation(program, "lens1_v"), 5);

        double yaw = 0.0;
        double pitch = 0.0;
        double roll = kDefaultRoll;
        double fov_y = 90.0;
        bool paused = false;
        bool eof = false;
        bool show_all_overlays = !options.benchmark;
        bool show_render_stats = true;
        bool show_orientation = true;
        bool show_playback = true;
        bool show_video_stats = true;
        bool average_render_stats = true;
        bool space_was_down = false;
        bool r_was_down = false;
        bool f1_was_down = false;
        bool f2_was_down = false;
        bool f3_was_down = false;
        bool f4_was_down = false;
        bool f5_was_down = false;
        bool f6_was_down = false;
        GpuStats gpu_stats;
        FrameTimings timings;
        FrameTimings overlay_timings;
        FrameTimings raw_overlay_timings;
        BenchmarkStats benchmark;
        auto last = std::chrono::steady_clock::now();
        auto last_gpu_poll = last - std::chrono::seconds(2);
        auto next_render_time = last;
        LiveStatsWindow live_stats(last);
        const MediaInfo& media = movie.media_info();

        if (options.benchmark) {
            std::cerr << "benchmark: " << options.benchmark_frames << " frames, overlays off, vsync off\n";
        } else {
            std::cerr << "controls: arrows pan/tilt, A/D roll, Q/E fov, Space pause, R reset, F1-F5 overlays, F6 stats mode, Esc quit\n";
            std::cerr << "interactive render cap: " << render_cap_hz << " Hz\n";
        }

        while (!glfwWindowShouldClose(window)) {
            const auto now = std::chrono::steady_clock::now();
            const double input_dt = std::chrono::duration<double>(now - last).count();
            last = now;
            timings = FrameTimings{};
            timings.video_path = std::string("cpu-yuv-shader/") + upload_mode_name(options.upload_mode)
                + "/" + decode_mode_name(options.decode_mode) + " "
                + frame_format_name(lens0.format) + "/" + frame_format_name(lens1.format);

            glfwPollEvents();
            if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
                glfwSetWindowShouldClose(window, GLFW_TRUE);
            }

            const bool space_down = glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS;
            if (space_down && !space_was_down) {
                paused = !paused;
                std::cerr << (paused ? "paused\n" : "playing\n");
            }
            space_was_down = space_down;

            const bool r_down = glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS;
            if (r_down && !r_was_down) {
                yaw = 0.0;
                pitch = 0.0;
                roll = kDefaultRoll;
                fov_y = 90.0;
            }
            r_was_down = r_down;

            auto toggle_key = [&](int key, bool& was_down, bool& value) {
                const bool down = glfwGetKey(window, key) == GLFW_PRESS;
                if (down && !was_down) {
                    value = !value;
                }
                was_down = down;
            };
            toggle_key(GLFW_KEY_F1, f1_was_down, show_all_overlays);
            toggle_key(GLFW_KEY_F2, f2_was_down, show_render_stats);
            toggle_key(GLFW_KEY_F3, f3_was_down, show_orientation);
            toggle_key(GLFW_KEY_F4, f4_was_down, show_playback);
            toggle_key(GLFW_KEY_F5, f5_was_down, show_video_stats);
            toggle_key(GLFW_KEY_F6, f6_was_down, average_render_stats);

            const double pan_speed = 1.25;
            if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) {
                yaw -= pan_speed * input_dt;
            }
            if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) {
                yaw += pan_speed * input_dt;
            }
            if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) {
                pitch += pan_speed * input_dt;
            }
            if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) {
                pitch -= pan_speed * input_dt;
            }
            if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) {
                roll -= pan_speed * input_dt;
            }
            if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) {
                roll += pan_speed * input_dt;
            }
            if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) {
                fov_y = std::clamp(fov_y - 50.0 * input_dt, 35.0, 130.0);
            }
            if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) {
                fov_y = std::clamp(fov_y + 50.0 * input_dt, 35.0, 130.0);
            }
            pitch = std::clamp(pitch, -1.55, 1.55);

            bool presented_new_frame = false;
            bool decode_starved = false;
            if (!paused) {
                FramePair pair;
                const bool have_pair = options.benchmark ? decoder.wait_pop(pair) : decoder.try_pop(pair);
                if (have_pair) {
                    lens0 = std::move(pair.lens0);
                    lens1 = std::move(pair.lens1);
                    const auto upload_start = std::chrono::steady_clock::now();
                    upload_video_frame(tex0, lens0, options.upload_mode);
                    upload_video_frame(tex1, lens1, options.upload_mode);
                    const auto upload_done = std::chrono::steady_clock::now();
                    timings.decode_ms = pair.decode_ms;
                    timings.demux_ms = pair.decode_timings.demux_ms;
                    timings.send_ms = pair.decode_timings.send_ms;
                    timings.receive_ms = pair.decode_timings.receive_ms;
                    timings.transfer_ms = pair.decode_timings.transfer_ms;
                    timings.frame_ref_ms = pair.decode_timings.frame_ref_ms;
                    timings.upload_ms = std::chrono::duration<double, std::milli>(upload_done - upload_start).count();
                    presented_new_frame = true;
                } else if (decoder.drained()) {
                    eof = true;
                    paused = true;
                    std::cerr << "end of video\n";
                } else {
                    decode_starved = true;
                }
            }
            const DecoderQueueStats queue_stats = decoder.stats();
            timings.queue_depth = static_cast<double>(queue_stats.depth);
            timings.queue_capacity = queue_stats.capacity;
            timings.starve_count = decode_starved ? 1 : 0;

            if (std::chrono::duration<double>(now - last_gpu_poll).count() >= 1.0) {
                gpu_stats = poll_gpu_stats();
                last_gpu_poll = now;
            }

            int width = 0;
            int height = 0;
            glfwGetFramebufferSize(window, &width, &height);
            const auto draw_start = std::chrono::steady_clock::now();
            glViewport(0, 0, width, height);
            glClearColor(0.02f, 0.02f, 0.025f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);

            glUseProgram(program);
            bind_video_textures(tex0, 0);
            bind_video_textures(tex1, 3);
            glUniform1i(glGetUniformLocation(program, "lens0_layout"), is_interleaved_chroma(lens0.format) ? 1 : 2);
            glUniform1i(glGetUniformLocation(program, "lens1_layout"), is_interleaved_chroma(lens1.format) ? 1 : 2);
            glUniform1f(glGetUniformLocation(program, "lens0_value_scale"), frame_sample_scale(lens0.format));
            glUniform1f(glGetUniformLocation(program, "lens1_value_scale"), frame_sample_scale(lens1.format));
            const double aspect = height > 0 ? static_cast<double>(width) / height : 1.0;
            const ViewBasis basis = make_view_basis(yaw, pitch, fov_y, aspect);
            glUniform3f(glGetUniformLocation(program, "view_forward"), basis.forward.x, basis.forward.y, basis.forward.z);
            glUniform3f(glGetUniformLocation(program, "view_right"), basis.right.x, basis.right.y, basis.right.z);
            glUniform3f(glGetUniformLocation(program, "view_up"), basis.up.x, basis.up.y, basis.up.z);
            glUniform1f(glGetUniformLocation(program, "roll_cos"), static_cast<float>(std::cos(roll)));
            glUniform1f(glGetUniformLocation(program, "roll_sin"), static_cast<float>(std::sin(roll)));
            glBindVertexArray(vao);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            check_gl("draw");

            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            if (show_all_overlays) {
                if (show_render_stats) {
                    const FrameTimings& stats_timings = average_render_stats ? overlay_timings : raw_overlay_timings;
                    draw_text_block_corner(text, overlay, render_stats_lines(stats_timings, gpu_stats, average_render_stats), 0, width, height);
                }
                if (show_orientation) {
                    orientation.draw(overlay, text, width, height, yaw, pitch, roll, fov_y);
                }
                if (show_playback) {
                    const double current_time = std::max(lens0.pts_seconds, lens1.pts_seconds);
                    draw_text_block_corner(text, overlay, playback_lines(current_time, media.duration, paused, eof, media.video[0].fps), 2, width, height);
                }
                if (show_video_stats) {
                    draw_text_block_corner(text, overlay, video_stats_lines(media), 3, width, height);
                }
            }
            glDisable(GL_BLEND);
            check_gl("overlay draw");

            const auto swap_start = std::chrono::steady_clock::now();
            timings.draw_ms = std::chrono::duration<double, std::milli>(swap_start - draw_start).count();
            glfwSwapBuffers(window);
            const auto swap_done = std::chrono::steady_clock::now();
            timings.swap_ms = std::chrono::duration<double, std::milli>(swap_done - swap_start).count();
            timings.frame_ms = std::chrono::duration<double, std::milli>(swap_done - now).count();
            timings.fps = timings.frame_ms > 0.0 ? 1000.0 / timings.frame_ms : 0.0;
            timings.video_fps = presented_new_frame && timings.frame_ms > 0.0 ? timings.fps : 0.0;
            raw_overlay_timings = timings;
            if (!options.benchmark) {
                live_stats.add(timings, presented_new_frame, decode_starved);
                if (live_stats.ready(swap_done)) {
                    overlay_timings = live_stats.publish(swap_done, timings.video_path);
                }
            }

            if (options.benchmark && presented_new_frame) {
                benchmark.add(timings);
                if (benchmark.frames >= options.benchmark_frames) {
                    glfwSetWindowShouldClose(window, GLFW_TRUE);
                }
            } else if (options.benchmark && eof) {
                glfwSetWindowShouldClose(window, GLFW_TRUE);
            }

            if (!options.benchmark && !glfwWindowShouldClose(window)) {
                next_render_time += render_cap_interval;
                const auto after_stats = std::chrono::steady_clock::now();
                if (after_stats < next_render_time) {
                    std::this_thread::sleep_until(next_render_time);
                } else {
                    next_render_time = after_stats;
                }
            }
        }

        if (options.benchmark) {
            print_benchmark_summary(benchmark, media, timings.video_path);
        }

        text.destroy();
        orientation.destroy();
        overlay.destroy();
        glDeleteVertexArrays(1, &vao);
        destroy_video_textures(tex0);
        destroy_video_textures(tex1);
        glDeleteProgram(program);
        glfwDestroyWindow(window);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
