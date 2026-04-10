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
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kDefaultRoll = 3.14159265358979323846;

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct FrameImage {
    int width = 0;
    int height = 0;
    double pts_seconds = 0.0;
    std::vector<std::uint8_t> rgba;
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
    double upload_ms = 0.0;
    double draw_ms = 0.0;
    double swap_ms = 0.0;
    double fps = 0.0;
};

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

class StreamDecoder {
public:
    StreamDecoder() = default;
    StreamDecoder(const StreamDecoder&) = delete;
    StreamDecoder& operator=(const StreamDecoder&) = delete;

    ~StreamDecoder() {
        if (sws_) {
            sws_freeContext(sws_);
        }
        if (ctx_) {
            avcodec_free_context(&ctx_);
        }
        if (frame_) {
            av_frame_free(&frame_);
        }
        if (software_frame_) {
            av_frame_free(&software_frame_);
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
        software_frame_ = av_frame_alloc();
        if (!frame_ || !software_frame_) {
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

    void send_packet(const AVPacket* packet) {
        int err = avcodec_send_packet(ctx_, packet);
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

    bool receive(FrameImage& out) {
        int err = avcodec_receive_frame(ctx_, frame_);
        if (err == AVERROR(EAGAIN) || err == AVERROR_EOF) {
            return false;
        }
        check_av(err, "avcodec_receive_frame");

        AVFrame* src = frame_;
        if (is_hardware_frame(static_cast<AVPixelFormat>(frame_->format))) {
            av_frame_unref(software_frame_);
            check_av(av_hwframe_transfer_data(software_frame_, frame_, 0), "av_hwframe_transfer_data");
            src = software_frame_;
        }

        convert_to_rgba(src, out);
        const int64_t pts = src->best_effort_timestamp;
        out.pts_seconds = pts == AV_NOPTS_VALUE ? 0.0 : pts * av_q2d(stream_->time_base);
        av_frame_unref(frame_);
        return true;
    }

private:
    static bool is_hardware_frame(AVPixelFormat fmt) {
        const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(fmt);
        return desc && (desc->flags & AV_PIX_FMT_FLAG_HWACCEL);
    }

    void convert_to_rgba(AVFrame* src, FrameImage& out) {
        const auto src_fmt = static_cast<AVPixelFormat>(src->format);
        const int width = src->width;
        const int height = src->height;

        sws_ = sws_getCachedContext(
            sws_,
            width,
            height,
            src_fmt,
            width,
            height,
            AV_PIX_FMT_RGBA,
            SWS_BILINEAR,
            nullptr,
            nullptr,
            nullptr);
        if (!sws_) {
            throw std::runtime_error("Could not create swscale context");
        }

        out.width = width;
        out.height = height;
        out.rgba.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4);
        std::array<std::uint8_t*, 4> dst{out.rgba.data(), nullptr, nullptr, nullptr};
        std::array<int, 4> dst_linesize{width * 4, 0, 0, 0};
        const int scaled = sws_scale(sws_, src->data, src->linesize, 0, height, dst.data(), dst_linesize.data());
        if (scaled != height) {
            throw std::runtime_error("swscale did not convert a complete frame");
        }
    }

    AVFormatContext* fmt_ = nullptr;
    AVStream* stream_ = nullptr;
    AVCodecContext* ctx_ = nullptr;
    AVFrame* frame_ = nullptr;
    AVFrame* software_frame_ = nullptr;
    SwsContext* sws_ = nullptr;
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

    bool next_pair(FrameImage& lens0, FrameImage& lens1) {
        bool have0 = false;
        bool have1 = false;

        while (!have0 || !have1) {
            FrameImage frame;
            int lens = -1;
            if (!read_decoded_frame(frame, lens)) {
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

private:
    bool read_decoded_frame(FrameImage& out, int& lens) {
        for (;;) {
            for (int i = 0; i < 2; ++i) {
                if (decoders_[i].receive(out)) {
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

            int err = av_read_frame(fmt_, packet_);
            if (err == AVERROR_EOF) {
                eof_ = true;
                decoders_[0].flush();
                decoders_[1].flush();
                continue;
            }
            check_av(err, "av_read_frame");

            for (int i = 0; i < 2; ++i) {
                if (packet_->stream_index == decoders_[i].stream_index()) {
                    decoders_[i].send_packet(packet_);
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

void upload_texture(GLuint tex, const FrameImage& frame) {
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA8,
        frame.width,
        frame.height,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        frame.rgba.data());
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

std::vector<std::string> render_stats_lines(const FrameTimings& timings, const GpuStats& gpu) {
    std::vector<std::string> lines{
        "render / hardware",
        "fps " + one_decimal(timings.fps) + "  frame " + format_ms(timings.frame_ms),
        "decode " + format_ms(timings.decode_ms) + "  upload " + format_ms(timings.upload_ms),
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

void draw_orientation_widget(
    OverlayRenderer& overlay,
    int screen_w,
    int screen_h,
    double yaw,
    double pitch) {
    const float size = 150.0f;
    const float margin = 12.0f;
    const float x = static_cast<float>(screen_w) - size - margin;
    const float y = margin;
    const float cx = x + size * 0.5f;
    const float cy = y + size * 0.5f;
    const float r = size * 0.38f;

    overlay.rect(x, y, size, size, {0.02f, 0.025f, 0.03f, 0.60f}, screen_w, screen_h);

    auto project = [&](Vec3 p) -> std::pair<float, float> {
        // Mild pseudo-3D projection keeps all rings visible without needing a depth buffer.
        const float scale = 1.0f / (1.35f - p.z * 0.25f);
        return {cx + p.x * r * scale, cy - p.y * r * scale};
    };

    auto circle = [&](int plane) {
        std::vector<float> pts;
        for (int i = 0; i <= 96; ++i) {
            const float t = static_cast<float>(i) / 96.0f * 2.0f * 3.14159265358979323846f;
            Vec3 p;
            if (plane == 0) {
                p = {0.0f, static_cast<float>(std::cos(t)), static_cast<float>(std::sin(t))};
            } else if (plane == 1) {
                p = {static_cast<float>(std::cos(t)), 0.0f, static_cast<float>(std::sin(t))};
            } else {
                p = {static_cast<float>(std::cos(t)), static_cast<float>(std::sin(t)), 0.0f};
            }
            const auto [px, py] = project(p);
            pts.push_back(px);
            pts.push_back(py);
        }
        return pts;
    };

    overlay.line_strip(circle(0), {1.0f, 0.18f, 0.18f, 0.9f}, screen_w, screen_h, 2.0f);
    overlay.line_strip(circle(1), {0.20f, 0.95f, 0.30f, 0.9f}, screen_w, screen_h, 2.0f);
    overlay.line_strip(circle(2), {0.20f, 0.45f, 1.0f, 0.9f}, screen_w, screen_h, 2.0f);

    const Vec3 dir = view_direction(yaw, pitch);
    const auto [tx, ty] = project(dir);
    overlay.lines({cx, cy, tx, ty}, {1.0f, 0.92f, 0.25f, 1.0f}, screen_w, screen_h, 4.0f);

    const float dx = tx - cx;
    const float dy = ty - cy;
    const float len = std::max(std::sqrt(dx * dx + dy * dy), 0.001f);
    const float nx = -dy / len;
    const float ny = dx / len;
    const float hx = dx / len;
    const float hy = dy / len;
    const float head = 12.0f;
    overlay.lines({
        tx, ty, tx - hx * head + nx * head * 0.45f, ty - hy * head + ny * head * 0.45f,
        tx, ty, tx - hx * head - nx * head * 0.45f, ty - hy * head - ny * head * 0.45f
    }, {1.0f, 0.92f, 0.25f, 1.0f}, screen_w, screen_h, 3.0f);
}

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

uniform sampler2D lens0;
uniform sampler2D lens1;
uniform float yaw;
uniform float pitch;
uniform float roll;
uniform float fov_y;
uniform float aspect;

mat3 rotX(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat3(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c);
}

mat3 rotY(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat3(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c);
}

mat3 rotZ(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat3(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0);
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

    plane = (rotZ(lens == 0 ? roll : -roll) * vec3(plane, 0.0)).xy;

    float radius = theta / (0.5 * 3.141592653589793);
    vec2 uv = vec2(0.5) + plane * radius * 0.49;

    // FFmpeg frames upload top row first; invert V for OpenGL sampling.
    uv.y = 1.0 - uv.y;
    return uv;
}

void main() {
    vec2 ndc = screen_uv * 2.0 - 1.0;
    float t = tan(radians(fov_y) * 0.5);
    vec3 dir = normalize(vec3(ndc.x * aspect * t, -ndc.y * t, 1.0));
    dir = rotY(yaw) * rotX(pitch) * dir;

    float front_weight = dot(dir, vec3(0.0, 0.0, 1.0));
    if (front_weight >= 0.0) {
        vec2 uv = fisheye_uv(dir, 0);
        color = texture(lens0, uv);
    } else {
        vec2 uv = fisheye_uv(dir, 1);
        color = texture(lens1, uv);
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

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            std::cerr << "usage: osmo360-player /path/to/video.OSV\n";
            return 2;
        }

        const std::string path = argv[1];
        if (!std::filesystem::is_regular_file(path)) {
            std::cerr << "not a regular file: " << path << "\n";
            return 2;
        }

        OsmoMovie movie(path);
        FrameImage lens0;
        FrameImage lens1;
        if (!movie.next_pair(lens0, lens1)) {
            throw std::runtime_error("Could not decode initial lens frames");
        }

        GlfwSession glfw;
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_CONTEXT_CREATION_API, GLFW_EGL_CONTEXT_API);
        GLFWwindow* window = glfwCreateWindow(1280, 720, "osmo360-player", nullptr, nullptr);
        if (!window) {
            throw std::runtime_error("Could not create GLFW window");
        }
        glfwMakeContextCurrent(window);
        glfwSwapInterval(1);

        const GLuint program = link_program(vertex_shader, fragment_shader);
        GLuint vao = 0;
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        check_gl("initial VAO setup");

        const GLuint tex0 = make_texture();
        const GLuint tex1 = make_texture();
        upload_texture(tex0, lens0);
        upload_texture(tex1, lens1);
        check_gl("initial texture upload");
        OverlayRenderer overlay;
        TextRenderer text(16);

        glUseProgram(program);
        glUniform1i(glGetUniformLocation(program, "lens0"), 0);
        glUniform1i(glGetUniformLocation(program, "lens1"), 1);

        double yaw = 0.0;
        double pitch = 0.0;
        double roll = kDefaultRoll;
        double fov_y = 90.0;
        bool paused = false;
        bool eof = false;
        bool show_all_overlays = true;
        bool show_render_stats = true;
        bool show_orientation = true;
        bool show_playback = true;
        bool show_video_stats = true;
        bool space_was_down = false;
        bool r_was_down = false;
        bool f1_was_down = false;
        bool f2_was_down = false;
        bool f3_was_down = false;
        bool f4_was_down = false;
        bool f5_was_down = false;
        GpuStats gpu_stats;
        FrameTimings timings;
        auto last = std::chrono::steady_clock::now();
        auto last_gpu_poll = last - std::chrono::seconds(2);
        const MediaInfo& media = movie.media_info();

        std::cerr << "controls: arrows pan/tilt, A/D roll, Q/E fov, Space pause, R reset, F1-F5 overlays, Esc quit\n";

        while (!glfwWindowShouldClose(window)) {
            const auto now = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double>(now - last).count();
            last = now;
            timings.frame_ms = dt * 1000.0;
            timings.fps = dt > 0.0 ? 1.0 / dt : 0.0;
            timings.decode_ms = 0.0;
            timings.upload_ms = 0.0;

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

            const double pan_speed = 1.25;
            if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) {
                yaw -= pan_speed * dt;
            }
            if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) {
                yaw += pan_speed * dt;
            }
            if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) {
                pitch += pan_speed * dt;
            }
            if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) {
                pitch -= pan_speed * dt;
            }
            if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) {
                roll -= pan_speed * dt;
            }
            if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) {
                roll += pan_speed * dt;
            }
            if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) {
                fov_y = std::clamp(fov_y - 50.0 * dt, 35.0, 130.0);
            }
            if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) {
                fov_y = std::clamp(fov_y + 50.0 * dt, 35.0, 130.0);
            }
            pitch = std::clamp(pitch, -1.55, 1.55);

            if (!paused) {
                FrameImage next0;
                FrameImage next1;
                const auto decode_start = std::chrono::steady_clock::now();
                if (movie.next_pair(next0, next1)) {
                    const auto decode_done = std::chrono::steady_clock::now();
                    lens0 = std::move(next0);
                    lens1 = std::move(next1);
                    const auto upload_start = std::chrono::steady_clock::now();
                    upload_texture(tex0, lens0);
                    upload_texture(tex1, lens1);
                    const auto upload_done = std::chrono::steady_clock::now();
                    timings.decode_ms = std::chrono::duration<double, std::milli>(decode_done - decode_start).count();
                    timings.upload_ms = std::chrono::duration<double, std::milli>(upload_done - upload_start).count();
                } else {
                    eof = true;
                    paused = true;
                    std::cerr << "end of video\n";
                }
            }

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
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, tex0);
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, tex1);
            glUniform1f(glGetUniformLocation(program, "yaw"), static_cast<float>(yaw));
            glUniform1f(glGetUniformLocation(program, "pitch"), static_cast<float>(pitch));
            glUniform1f(glGetUniformLocation(program, "roll"), static_cast<float>(roll));
            glUniform1f(glGetUniformLocation(program, "fov_y"), static_cast<float>(fov_y));
            glUniform1f(glGetUniformLocation(program, "aspect"), height > 0 ? static_cast<float>(width) / height : 1.0f);
            glBindVertexArray(vao);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            check_gl("draw");

            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            if (show_all_overlays) {
                if (show_render_stats) {
                    draw_text_block_corner(text, overlay, render_stats_lines(timings, gpu_stats), 0, width, height);
                }
                if (show_orientation) {
                    draw_orientation_widget(overlay, width, height, yaw, pitch);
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
        }

        text.destroy();
        overlay.destroy();
        glDeleteVertexArrays(1, &vao);
        glDeleteTextures(1, &tex0);
        glDeleteTextures(1, &tex1);
        glDeleteProgram(program);
        glfwDestroyWindow(window);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
