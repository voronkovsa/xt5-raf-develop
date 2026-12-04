# xt5-raf-develop

Develops a Fujifilm X-T5 RAF file into one of the camera's 20 film looks and saves it as a JPEG or PNG.
Runs on the GPU: CoreML on macOS, DirectML on Windows.

Films: `acros acros-g acros-r acros-ye astia classic-chrome classic-neg eterna eterna-bleach-bypass mono mono-g
mono-r mono-ye nostalgic-neg pro-neg-hi pro-neg-std provia reala-ace sepia velvia`.

## How to use it

### The window

```
ui/mac/build.sh        # macOS: builds ui/mac/XT5 Develop.app
ui\win\build.ps1       # Windows: builds the folder ui\win\XT5 Develop with XT5Develop.exe
```

- Open a RAF or drop it on the window.
- Pick a film from the thumbnails on the right.
- Set exposure, temperature and tint. A new file starts at the camera's white balance; "As shot" returns to it,
  a double click resets a slider.
- Switch the picture between Fit, 1:1, 2:1, 4:1 and 8:1. When zoomed, drag or scroll to move, pinch to zoom, or
  click the navigator in the middle column. With a mouse on Windows, Shift + wheel moves sideways and Ctrl + wheel
  zooms.
- The middle column also shows the red, green and blue histogram and what the camera recorded about the shot.
- Export as JPEG or PNG.

The macOS window is SwiftUI, the Windows one is WPF; both are a thin layer over the same core. Building on Windows
needs Rust with the C++ build tools of Visual Studio 2022 17.14 or newer (the ONNX Runtime that is linked in was
built with them) and the .NET 10 SDK; running needs the .NET 10 Desktop Runtime. `XT5Develop.exe` also opens a file
given as its argument.

### The command line

```
cargo build --release
xt5-raf-develop <in.RAF> <film> <out.jpg|out.png> [--device auto|gpu|npu|cpu] [--ev STOPS] [--temp -1..1] [--tint -1..1]
```

`--temp` and `--tint` move the camera's white balance: up to half a stop of red against blue, and up to a quarter
stop of red and blue against green. `--ev` is exposure correction in stops.

On Windows ship `DirectML.dll` from `target\release` next to the `.exe`.

### The output

8-bit sRGB with an embedded sRGB profile, turned upright, no EXIF. JPEG is quality 95 without chroma subsampling.

## How it works

1. The RAF is decoded into the raw sensor mosaic.
2. The mosaic is normalised and white-balanced.
3. A small neural network, one per film, turns the mosaic into the finished picture: it rebuilds full colour from
   the sensor pattern and applies the film look. It runs on 792 × 792 tiles through ONNX Runtime. A whole
   40-megapixel frame takes about 4 s on an M3 Max and about 6 s on a laptop RTX 4060.

The window stays responsive by showing a fast preview while you move the sliders: the frame reduced 6 times and put
through the film network on the CPU in about 10 ms. The zoomed view and the export run the full pipeline, so what
you see at 1:1 is exactly what is saved.

Everything is in one Rust library ([src/lib.rs](src/lib.rs)); the command line and the window are thin layers over it.

## Limits

- Only X-T5 files. The looks were fitted to shots taken at DR200.
- Exposure correction does not recover clipped highlights.
- No Kelvin scale for white balance, no batch mode, no zoom between Fit and 1:1.

## License

[MIT](LICENSE). The copied RAF decoder in `vendor/lightcraft` keeps its own licenses (MIT OR Apache-2.0).
