# osmo360-player

Minimal native Osmo 360 dual-fisheye video viewer.

```bash
cmake -S . -B build -G Ninja
cmake --build build
./build/osmo360-player /home/brane/Work/projects/360/vienna_041026/videos/CAM_20260410181645_0011_D.OSV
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
- `Esc`: quit

The player decodes the two high-resolution HEVC streams from `.OSV` files and renders a direct dual-fisheye projection. It prefers NVIDIA's `hevc_cuvid` decoder when available and falls back to FFmpeg's normal HEVC decoder.

Overlay corners:

- Top-left: frame timing, decode/upload/draw/swap time, FPS, and NVIDIA GPU stats from `nvidia-smi`.
- Top-right: orientation sphere with colored XYZ rings and a viewpoint arrow.
- Bottom-left: current playback time, total duration, state, and source FPS.
- Bottom-right: source filename, codec, pixel format, resolution, bitrate, duration, decoder, and audio presence.
