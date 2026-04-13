# osmo360-player

Minimal native Osmo 360 dual-fisheye video viewer.

```bash
cmake -S . -B build -G Ninja
cmake --build build
./build/osmo360-player /home/brane/Work/projects/360/vienna_041026/videos/CAM_20260410181645_0011_D.OSV
./build/osmo360-player --benchmark=300 /path/to/video.OSV
./build/osmo360-player --upload=pbo --benchmark=300 /path/to/video.OSV
./build/osmo360-player --decode=parallel --benchmark=300 /path/to/video.OSV
```

Controls:

- Left/Right: pan yaw
- Up/Down: pan pitch
- `A`/`D`: roll lens mapping
- `Q`/`E`: adjust field of view
- `R`: reset view
- `Space`: pause/resume
- `F1`: toggle all overlays
- `F2`: toggle render/hardware stats
- `F3`: toggle orientation widget
- `F4`: toggle playback progress
- `F5`: toggle video source stats
- `F6`: toggle averaged/raw render stats
- `Esc`: quit

The player decodes the two high-resolution HEVC streams from `.OSV` files and renders a direct dual-fisheye projection. It prefers NVIDIA's `hevc_cuvid` decoder when available and falls back to FFmpeg's normal HEVC decoder.

Upload mode defaults to `--upload=direct`. `--upload=pbo` is available as an experimental path for comparing pixel-buffer-object texture uploads on different drivers.

Decode mode defaults to `--decode=sequential`, which uses one async decode worker. `--decode=parallel` is available as an experimental mode that demuxes packets and decodes the two lens streams on separate workers.

Overlay corners:

- Top-left: frame timing, decode/upload/draw/swap time, FPS, decoder queue depth/starvation, and NVIDIA GPU stats from `nvidia-smi`.
- Top-right: orientation sphere with colored XYZ rings and a viewpoint arrow.
- Bottom-left: current playback time, total duration, state, and source FPS.
- Bottom-right: source filename, codec, pixel format, resolution, bitrate, duration, decoder, and audio presence.

## Local benchmark

On a Ryzen 9 5900HS laptop with GeForce RTX 3060 Mobile / Max-Q 6GB, `--benchmark=30` reports about 55 FPS using `hevc_cuvid` and the `cpu-yuv-shader/direct/sequential p010/p010` path. Snapshot: 18.3 ms/frame, 24.9 ms async decode, 14.0 ms upload. Experimental `--decode=parallel` reports about 50 FPS on the same clip.

Source video: Osmo 360 dual-fisheye `.OSV`, 2x HEVC Main 10 streams at 3840x3840, 29.97 FPS, about 84.7 Mbps per stream, P010/yuv420p10-derived playback path, 13:10 duration.
