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
- `Esc`: quit

The player decodes the two high-resolution HEVC streams from `.OSV` files and renders a direct dual-fisheye projection. It prefers NVIDIA's `hevc_cuvid` decoder when available and falls back to FFmpeg's normal HEVC decoder.
