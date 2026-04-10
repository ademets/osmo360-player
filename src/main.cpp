#define GLFW_INCLUDE_NONE
#include <epoxy/gl.h>
#include <GLFW/glfw3.h>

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
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kDefaultRoll = 3.14159265358979323846;

struct FrameImage {
    int width = 0;
    int height = 0;
    double pts_seconds = 0.0;
    std::vector<std::uint8_t> rgba;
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

        glUseProgram(program);
        glUniform1i(glGetUniformLocation(program, "lens0"), 0);
        glUniform1i(glGetUniformLocation(program, "lens1"), 1);

        double yaw = 0.0;
        double pitch = 0.0;
        double roll = kDefaultRoll;
        double fov_y = 90.0;
        bool paused = false;
        bool space_was_down = false;
        bool r_was_down = false;
        auto last = std::chrono::steady_clock::now();

        std::cerr << "controls: arrows pan/tilt, A/D roll, Q/E fov, Space pause, R reset, Esc quit\n";

        while (!glfwWindowShouldClose(window)) {
            const auto now = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double>(now - last).count();
            last = now;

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
                if (movie.next_pair(next0, next1)) {
                    lens0 = std::move(next0);
                    lens1 = std::move(next1);
                    upload_texture(tex0, lens0);
                    upload_texture(tex1, lens1);
                } else {
                    paused = true;
                    std::cerr << "end of video\n";
                }
            }

            int width = 0;
            int height = 0;
            glfwGetFramebufferSize(window, &width, &height);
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

            glfwSwapBuffers(window);
        }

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
