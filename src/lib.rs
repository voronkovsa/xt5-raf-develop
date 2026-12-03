//! Core of xt5-raf-develop: RAF -> film look. Used by the command line (main.rs) and, through the C interface at
//! the end of this file, by the windows in ui/.
//!
//! Full size: white-balanced mosaic -> one ONNX graph per film (demosaic + film look, see tools/export_onnx.py),
//! tile by tile on the system's accelerator. Preview: 6 x 6 sensor blocks averaged per channel -> the film network
//! alone on the CPU; no demosaic, fast enough to follow a slider.
use std::{error::Error, fs, io::BufWriter, sync::{Mutex, OnceLock}, time::Instant};

use image::{ImageEncoder, RgbImage, RgbaImage, codecs::jpeg::JpegEncoder, codecs::png::PngEncoder, imageops};
use lightcraft_raw::{Orientation, RawData, RawImage};
use ort::{session::Session, value::Tensor};
use rayon::prelude::*;

/// A tile is CORE pixels of output plus MARGIN of context on every side that is not a frame edge.
/// The size is fixed in the ONNX files (accelerators want fixed shapes); change it there and here together.
const CORE: usize = 768;
const MARGIN: usize = 12;
const TILE: usize = CORE + 2 * MARGIN;
/// The data clips here in every file, whatever white level the file reports (16320 or 16383).
const WHITE: f32 = 16383.0;
/// X-Trans layout of the X-T5 anchored at sensor pixel (0, 0): 0 = red, 1 = green, 2 = blue.
const CFA: [[u8; 6]; 6] =
    [[1, 1, 0, 1, 1, 2], [1, 1, 2, 1, 1, 0], [2, 0, 1, 0, 2, 1], [1, 1, 2, 1, 1, 0], [1, 1, 0, 1, 1, 2], [0, 2, 1, 2, 0, 1]];
/// Side of a preview block: one period of the CFA (8 red, 20 green, 8 blue samples).
const BIN: usize = 6;

macro_rules! films {
    ($($name:literal),*) => { &[$((concat!($name, "\0"), include_bytes!(concat!("../models/", $name, ".onnx")))),*] };
}
/// Name (NUL-terminated for the C interface) and full-size graph of every film, in sorted order.
static FILMS: &[(&str, &[u8])] = films![
    "acros", "acros-g", "acros-r", "acros-ye", "astia", "classic-chrome", "classic-neg", "eterna", "eterna-bleach-bypass",
    "mono", "mono-g", "mono-r", "mono-ye", "nostalgic-neg", "pro-neg-hi", "pro-neg-std", "provia", "reala-ace", "sepia",
    "velvia"
];
/// The film networks alone, 1292 float32 per film in the order of FILMS (tools/export_onnx.py).
static FILM_WEIGHTS: &[u8] = include_bytes!("../models/films.f32");
const FILM_FLOATS: usize = 9 + 32 * 3 + 32 + 32 * 32 + 32 + 3 * 32 + 3;

pub type Res<T> = Result<T, Box<dyn Error>>;

pub fn films() -> impl Iterator<Item = &'static str> {
    FILMS.iter().map(|f| f.0.trim_end_matches('\0'))
}

/// What the user chooses. `temp` and `tint` are -1..1 around the as-shot white balance, `ev` is in stops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub film: usize,
    pub temp: f32,
    pub tint: f32,
    pub ev: f32,
}

/// A decoded RAF.
pub struct Frame {
    raw: RawImage,
    as_shot: [f32; 3],
    /// Mean of each channel's samples over every BIN x BIN block of the active area: 0 = black, 1 = clipping, no white balance.
    bins: Vec<[f32; 3]>,
    bins_w: usize,
    /// The last graph used, with its film and device: creating one takes a few tenths of a second.
    session: Mutex<Option<(usize, String, Session)>>,
}

/// Where the window of the tile whose core starts at `core` starts, on an axis `len` long: MARGIN before the core,
/// but never outside the frame, so every window is full size and frame edges are padded by the graph itself.
fn window(core: usize, len: usize) -> usize {
    core.saturating_sub(MARGIN).min(len - TILE)
}

fn session(model: &[u8], device: &str) -> Res<Session> {
    // ONNX Runtime allows one environment per process, and a live session keeps its own alive: a second
    // `init().build()` fails while any session exists (the 1:1 area died on the first change of film).
    static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    let env = ENV.get_or_init(|| ort::init().build().map_err(|e| e.to_string())).as_ref().map_err(|e| e.clone())?;
    let mut b = Session::builder(env)?;
    #[cfg(target_os = "macos")]
    if device != "cpu" {
        use ort::ep::coreml::{ComputeUnits, CoreML, ModelFormat};
        // Measured on an M3 Max: the GPU does a frame in 3 s; with CPUAndNeuralEngine CoreML keeps the graph on the CPU (15 s).
        let units = if device == "npu" { ComputeUnits::CPUAndNeuralEngine } else { ComputeUnits::CPUAndGPU };
        let ep = CoreML::default().with_model_format(ModelFormat::MLProgram).with_compute_units(units);
        b = b.with_execution_providers([if device == "auto" { ep.build() } else { ep.build().error_on_failure() }])?;
    }
    #[cfg(windows)]
    if device != "cpu" {
        use ort::ep::directml::{DeviceFilter, DirectML, PerformancePreference};
        let ep = DirectML::default().with_performance_preference(PerformancePreference::HighPerformance);
        let ep = match device {
            "npu" => ep.with_device_filter(DeviceFilter::Npu),
            "gpu" => ep.with_device_filter(DeviceFilter::Gpu),
            _ => ep,
        };
        // DirectML requires both of these
        b = b.with_memory_pattern(false)?.with_parallel_execution(false)?;
        b = b.with_execution_providers([if device == "auto" { ep.build() } else { ep.build().error_on_failure() }])?;
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    if device != "cpu" && device != "auto" {
        return Err("only --device cpu on this system".into());
    }
    Ok(b.commit_from_memory(model)?)
}

/// One film network with the hidden layers stored input-first, so that the inner loops are element-wise and vectorise.
struct Film {
    matrix: [[f32; 3]; 3],
    w0: [[f32; 32]; 3],
    b0: [f32; 32],
    w1: [[f32; 32]; 32],
    b1: [f32; 32],
    w2: [[f32; 32]; 3],
    b2: [f32; 3],
}

impl Film {
    fn load(film: usize) -> Film {
        let f: Vec<f32> = FILM_WEIGHTS[film * FILM_FLOATS * 4..(film + 1) * FILM_FLOATS * 4]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let (m, w0, b0, w1, b1, w2, b2) = (&f[..9], &f[9..105], &f[105..137], &f[137..1161], &f[1161..1193], &f[1193..1289], &f[1289..]);
        Film {
            matrix: std::array::from_fn(|i| std::array::from_fn(|j| m[i * 3 + j])),
            w0: std::array::from_fn(|j| std::array::from_fn(|k| w0[k * 3 + j])),
            b0: b0.try_into().unwrap(),
            w1: std::array::from_fn(|j| std::array::from_fn(|k| w1[k * 32 + j])),
            b1: b1.try_into().unwrap(),
            w2: std::array::from_fn(|i| std::array::from_fn(|j| w2[i * 32 + j])),
            b2: b2.try_into().unwrap(),
        }
    }

    /// Linear white-balanced colour limited to 0..1 -> sRGB-encoded 0..1: `Film.forward` of ../xtrans-dmz/train/film.py.
    fn apply(&self, x: [f32; 3]) -> [f32; 3] {
        let e: [f32; 3] = std::array::from_fn(|i| (0..3).map(|j| self.matrix[i][j] * x[j]).sum::<f32>().max(1e-5).powf(1.0 / 2.2));
        let mut h0 = self.b0;
        for j in 0..3 {
            for k in 0..32 {
                h0[k] += e[j] * self.w0[j][k];
            }
        }
        let mut h1 = self.b1;
        for j in 0..32 {
            let a = h0[j].max(0.0);
            for k in 0..32 {
                h1[k] += a * self.w1[j][k];
            }
        }
        std::array::from_fn(|i| (e[i] + self.b2[i] + (0..32).map(|j| h1[j].max(0.0) * self.w2[i][j]).sum::<f32>()).clamp(0.0, 1.0))
    }
}

impl Frame {
    pub fn open(raf: &[u8]) -> Res<Frame> {
        let raw = lightcraft_raw::decode(raf)?;
        let RawData::U16(data) = &raw.data else { return Err("expected integer sensor data".into()) };
        let cfa = raw.cfa.as_ref().ok_or("not a mosaic")?;
        if raw.cpp != 1 || (0..36).any(|i| cfa.color_at(i % 6, i / 6) != CFA[i / 6][i % 6]) {
            return Err("the sensor layout is not the X-T5's: the networks cannot develop this file".into());
        }
        let model = raw.metadata.model.as_deref().unwrap_or("unknown");
        if model != "X-T5" {
            eprintln!("warning: camera {model}, the networks were fitted to the X-T5 only");
        }
        let as_shot = raw.wb_multipliers.ok_or("no as-shot white balance in the file")?;
        let (a, black) = (raw.active_area, raw.black.mean());
        if a.width < TILE || a.height < TILE {
            return Err("frame smaller than one tile".into());
        }
        let (bins_w, bins_h) = (a.width / BIN, a.height / BIN);
        let bins = (0..bins_w * bins_h)
            .into_par_iter()
            .map(|i| {
                let (mut sum, mut n) = ([0f32; 3], [0f32; 3]);
                for y in a.y + i / bins_w * BIN..a.y + i / bins_w * BIN + BIN {
                    for x in a.x + i % bins_w * BIN..a.x + i % bins_w * BIN + BIN {
                        let c = CFA[y % 6][x % 6] as usize;
                        sum[c] += ((data[y * raw.width + x] as f32 - black) / (WHITE - black)).max(0.0);
                        n[c] += 1.0;
                    }
                }
                [sum[0] / n[0], sum[1] / n[1], sum[2] / n[2]]
            })
            .collect();
        Ok(Frame { raw, as_shot, bins, bins_w, session: Mutex::new(None) })
    }

    /// What the camera recorded about the shot, as label and value, for display. Fields the file lacks are left out.
    pub fn info(&self) -> Vec<(&'static str, String)> {
        let m = &self.raw.metadata;
        let join = |a: &Option<String>, b: &Option<String>| [a.as_deref(), b.as_deref()].into_iter().flatten().collect::<Vec<_>>().join(" ");
        let mut out = vec![("Camera", join(&m.make, &m.model)), ("Lens", m.lens_model.clone().unwrap_or_default())];
        if let Some(t) = m.capture_time {
            out.push(("Taken", format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", t.year, t.month, t.day, t.hour, t.minute, t.second)));
        }
        if let Some(t) = m.exposure_time.filter(|t| *t > 0.0) {
            out.push(("Shutter", if t < 0.4 { format!("1/{:.0} s", 1.0 / t) } else { format!("{t:.1} s") }));
        }
        out.extend(m.f_number.map(|f| ("Aperture", format!("f/{f:.1}"))));
        out.extend(m.iso.map(|i| ("ISO", i.to_string())));
        if let Some(f) = m.focal_length {
            out.push(("Focal length", format!("{f:.0} mm{}", m.focal_length_35mm.map_or(String::new(), |e| format!(" ({e:.0} mm equiv.)")))));
        }
        out.extend(m.exposure_bias.map(|b| ("Exposure comp.", format!("{b:+.2} EV"))));
        out.push(("Size", format!("{} x {}", self.raw.active_area.width, self.raw.active_area.height)));
        out.retain(|(_, v)| !v.is_empty());
        out
    }

    /// White-balance multipliers of a look: the as-shot ones moved by up to half a stop in red against blue (temp)
    /// and a quarter stop in red and blue against green (tint). No multiplier is below 1, so that a clipped area,
    /// which reads 1 in every channel, stays neutral once every channel is limited at 1.
    fn wb(&self, look: Look) -> [f32; 3] {
        let (t, m) = (look.temp.clamp(-1.0, 1.0) * 0.5, look.tint.clamp(-1.0, 1.0) * 0.25);
        let wb = [self.as_shot[0] * (t + m).exp2(), self.as_shot[1], self.as_shot[2] * (m - t).exp2()];
        let low = wb[0].min(wb[1]).min(wb[2]).min(1.0);
        wb.map(|v| v / low)
    }

    fn upright<P: image::Pixel<Subpixel = u8> + 'static>(&self, img: image::ImageBuffer<P, Vec<u8>>) -> image::ImageBuffer<P, Vec<u8>> {
        match self.raw.orientation {
            Orientation::Rotate90 => imageops::rotate90(&img),
            Orientation::Rotate180 => imageops::rotate180(&img),
            Orientation::Rotate270 => imageops::rotate270(&img),
            _ => img, // the camera does not write mirrored orientations
        }
    }

    /// The look on the block means, `step` x `step` of them averaged per pixel: upright RGBA.
    /// shortcut: samples are limited at 1 after averaging, not each before it as at full size, so the edge of a
    /// clipped area differs from the full-size picture; revisit if the preview misleads about highlights
    pub fn preview(&self, look: Look, step: usize) -> RgbaImage {
        let (film, wb, gain) = (Film::load(look.film), self.wb(look), look.ev.exp2());
        let (w, h) = (self.bins_w / step, self.bins.len() / self.bins_w / step);
        let mut out = vec![255u8; w * h * 4];
        out.par_chunks_exact_mut(w * 4).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let mut s = [0f32; 3];
                for by in y * step..(y + 1) * step {
                    for b in &self.bins[by * self.bins_w + x * step..by * self.bins_w + (x + 1) * step] {
                        s = [s[0] + b[0], s[1] + b[1], s[2] + b[2]];
                    }
                }
                let k = 1.0 / (step * step) as f32;
                let rgb = film.apply(std::array::from_fn(|c| ((s[c] * k * wb[c]).min(1.0) * gain).clamp(0.0, 1.0)));
                for c in 0..3 {
                    row[x * 4 + c] = (rgb[c] * 255.0).round() as u8;
                }
            }
        });
        self.upright(RgbaImage::from_raw(w as u32, h as u32, out).unwrap())
    }

    fn with_session<T>(&self, film: usize, device: &str, f: impl FnOnce(&mut Session) -> Res<T>) -> Res<T> {
        let mut slot = self.session.lock().unwrap_or_else(|e| e.into_inner());
        if !matches!(&*slot, Some((fi, d, _)) if *fi == film && d == device) {
            *slot = Some((film, device.to_string(), session(FILMS[film].1, device)?));
        }
        f(&mut slot.as_mut().unwrap().2)
    }

    /// One tile through the graph: the window around the CORE x CORE core at (cy, cx) of the active area.
    /// Returns where the window starts and its three planes.
    fn tile(&self, s: &mut Session, look: Look, cy: usize, cx: usize) -> Res<(usize, usize, Vec<f32>)> {
        let RawData::U16(data) = &self.raw.data else { unreachable!() };
        let (a, black, wb, n) = (self.raw.active_area, self.raw.black.mean(), self.wb(look), TILE * TILE);
        let (y0, x0) = (window(cy, a.height), window(cx, a.width));
        let (mut mos, mut mask) = (vec![0f32; n], vec![0f32; 3 * n]);
        for y in 0..TILE {
            for x in 0..TILE {
                let (sy, sx) = (a.y + y0 + y, a.x + x0 + x);
                let c = CFA[sy % 6][sx % 6] as usize;
                // shortcut: noise below black is clipped to 0 and white-balanced samples above 1 are cut, as in the reference
                mos[y * TILE + x] = (((data[sy * self.raw.width + sx] as f32 - black) / (WHITE - black)).max(0.0) * wb[c]).min(1.0);
                mask[c * n + y * TILE + x] = 1.0;
            }
        }
        let out = s.run(ort::inputs![
            "mos" => Tensor::from_array(([1, 1, TILE, TILE], mos))?,
            "mask" => Tensor::from_array(([1, 3, TILE, TILE], mask))?,
            "gain" => Tensor::from_array(([1, 1, 1, 1], vec![look.ev.exp2()]))?
        ])?;
        Ok((y0, x0, out["rgb"].try_extract_tensor::<f32>()?.1.to_vec()))
    }

    /// The look at full size: upright 8-bit sRGB.
    pub fn develop(&self, look: Look, device: &str) -> Res<RgbImage> {
        let t = Instant::now();
        let (w, h, n) = (self.raw.active_area.width, self.raw.active_area.height, TILE * TILE);
        let mut rgb = vec![0u8; w * h * 3];
        self.with_session(look.film, device, |s| {
            for cy in (0..h).step_by(CORE) {
                for cx in (0..w).step_by(CORE) {
                    let (y0, x0, o) = self.tile(s, look, cy, cx)?;
                    for y in cy..(cy + CORE).min(h) {
                        for x in cx..(cx + CORE).min(w) {
                            for c in 0..3 {
                                rgb[(y * w + x) * 3 + c] = (o[c * n + (y - y0) * TILE + (x - x0)] * 255.0).round() as u8;
                            }
                        }
                    }
                }
            }
            Ok(())
        })?;
        eprintln!("developed {w}x{h} in {:.1} s on {device}", t.elapsed().as_secs_f32());
        Ok(self.upright(RgbImage::from_raw(w as u32, h as u32, rgb).unwrap()))
    }

    /// Size of the upright full-size picture.
    pub fn size(&self) -> (usize, usize) {
        let a = self.raw.active_area;
        if matches!(self.raw.orientation, Orientation::Rotate90 | Orientation::Rotate270) { (a.height, a.width) } else { (a.width, a.height) }
    }

    /// CORE x CORE pixels of the full-size picture whose top-left corner is the pixel (x, y) of the upright
    /// picture, moved inside the frame if it reaches over an edge: upright RGBA. One tile on the default accelerator.
    pub fn crop(&self, look: Look, x: usize, y: usize) -> Res<RgbaImage> {
        let (a, n, (w, h)) = (self.raw.active_area, TILE * TILE, self.size());
        let (x, y) = (x.min(w - CORE), y.min(h - CORE));
        // the same square in sensor coordinates
        let (cx, cy) = match self.raw.orientation {
            Orientation::Rotate90 => (y, a.height - CORE - x),
            Orientation::Rotate180 => (a.width - CORE - x, a.height - CORE - y),
            Orientation::Rotate270 => (a.width - CORE - y, x),
            _ => (x, y),
        };
        let (y0, x0, o) = self.with_session(look.film, "auto", |s| self.tile(s, look, cy, cx))?;
        let mut out = vec![255u8; CORE * CORE * 4];
        for y in 0..CORE {
            for x in 0..CORE {
                for c in 0..3 {
                    out[(y * CORE + x) * 4 + c] = (o[c * n + (cy - y0 + y) * TILE + (cx - x0 + x)] * 255.0).round() as u8;
                }
            }
        }
        Ok(self.upright(RgbaImage::from_raw(CORE as u32, CORE as u32, out).unwrap()))
    }
}

/// Writes a PNG or a JPEG, by the extension of `path`, with an sRGB profile.
pub fn save(img: &RgbImage, path: &str) -> Res<()> {
    let ext = path.rsplit('.').next().unwrap_or("").to_lowercase();
    if !["png", "jpg", "jpeg"].contains(&ext.as_str()) {
        return Err("the output name must end in .png, .jpg or .jpeg".into());
    }
    // The picture is sRGB-encoded; say so in the file, or colour-managed viewers have to guess.
    // srgb.icc is LittleCMS's built-in sRGB: PIL.ImageCms.createProfile("sRGB")
    let (out, icc) = (BufWriter::new(fs::File::create(path)?), include_bytes!("srgb.icc").to_vec());
    if ext == "png" {
        let mut e = PngEncoder::new(out);
        e.set_icc_profile(icc)?;
        img.write_with_encoder(e)?;
    } else {
        // 95 and no chroma subsampling, as the reference renders
        let mut e = JpegEncoder::new_with_quality(out, 95);
        e.set_icc_profile(icc)?;
        img.write_with_encoder(e)?;
    }
    Ok(())
}

/// C interface for the windows (ui/mac/Sources/CXt5/include/xt5.h). Strings are UTF-8; a failed call writes its
/// reason into `err`. A `Frame` is not changed after `xt5_open`, so one may be used from several threads.
pub mod ffi {
    use super::*;
    use std::{
        ffi::{CStr, c_char},
        panic::{AssertUnwindSafe, catch_unwind},
    };

    /// Runs `f`, turning an error or a panic into `None` and a message in `err`.
    unsafe fn guard<T>(err: *mut c_char, err_len: usize, f: impl FnOnce() -> Res<T>) -> Option<T> {
        let msg = match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(v)) => return Some(v),
            Ok(Err(e)) => e.to_string(),
            Err(_) => "internal error".to_string(),
        };
        if !err.is_null() && err_len > 0 {
            let n = msg.len().min(err_len - 1);
            unsafe {
                std::ptr::copy_nonoverlapping(msg.as_ptr(), err as *mut u8, n);
                *err.add(n) = 0;
            }
        }
        None
    }

    fn look(film: u32, temp: f32, tint: f32, ev: f32) -> Look {
        Look { film: (film as usize).min(FILMS.len() - 1), temp, tint, ev }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn xt5_film_count() -> u32 {
        FILMS.len() as u32
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn xt5_film_name(film: u32) -> *const c_char {
        FILMS[(film as usize).min(FILMS.len() - 1)].0.as_ptr() as *const c_char
    }

    /// Null on failure. Free with `xt5_close`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn xt5_open(path: *const c_char, err: *mut c_char, err_len: usize) -> *mut Frame {
        let r = unsafe { guard(err, err_len, || Frame::open(&fs::read(CStr::from_ptr(path).to_str()?)?)) };
        r.map_or(std::ptr::null_mut(), |f| Box::into_raw(Box::new(f)))
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn xt5_close(frame: *mut Frame) {
        if !frame.is_null() {
            drop(unsafe { Box::from_raw(frame) });
        }
    }

    /// What the camera recorded about the shot: lines of "label<TAB>value<LF>" written into `text` (NUL-terminated,
    /// cut at `len`). See `Frame::info`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn xt5_info(frame: *const Frame, text: *mut c_char, len: usize) {
        let s: String = unsafe { &*frame }.info().iter().map(|(k, v)| format!("{k}\t{}\n", v.replace(['\t', '\n'], " "))).collect();
        if len > 0 {
            let n = (0..=s.len().min(len - 1)).rev().find(|i| s.is_char_boundary(*i)).unwrap_or(0);
            unsafe {
                std::ptr::copy_nonoverlapping(s.as_ptr(), text as *mut u8, n);
                *text.add(n) = 0;
            }
        }
    }

    /// Size of the upright preview whose pixel is `step` x `step` blocks of 6 x 6 sensor pixels.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn xt5_preview_size(frame: *const Frame, step: u32, width: *mut u32, height: *mut u32) {
        let f = unsafe { &*frame };
        let (w, h) = (f.bins_w as u32 / step.max(1), (f.bins.len() / f.bins_w) as u32 / step.max(1));
        let turned = matches!(f.raw.orientation, Orientation::Rotate90 | Orientation::Rotate270);
        unsafe { (*width, *height) = if turned { (h, w) } else { (w, h) } };
    }

    /// Fills `rgba` (width x height x 4 bytes of `xt5_preview_size` for the same `step`).
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn xt5_preview(frame: *const Frame, film: u32, temp: f32, tint: f32, ev: f32, step: u32, rgba: *mut u8) {
        let img = unsafe { &*frame }.preview(look(film, temp, tint, ev), step.max(1) as usize);
        unsafe { std::ptr::copy_nonoverlapping(img.as_ptr(), rgba, img.len()) };
    }

    /// Counts the values of `pixels` RGBA pixels into `bins`: 256 counts for red, then green, then blue.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn xt5_histogram(rgba: *const u8, pixels: usize, bins: *mut u32) {
        let (px, bins) = unsafe { (std::slice::from_raw_parts(rgba, pixels * 4), std::slice::from_raw_parts_mut(bins, 768)) };
        bins.fill(0);
        for p in px.chunks_exact(4) {
            for c in 0..3 {
                bins[c * 256 + p[c] as usize] += 1;
            }
        }
    }

    /// Side of the square `xt5_crop` returns, in pixels.
    #[unsafe(no_mangle)]
    pub extern "C" fn xt5_crop_size() -> u32 {
        CORE as u32
    }

    /// Size of the upright full-size picture, in pixels.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn xt5_size(frame: *const Frame, width: *mut u32, height: *mut u32) {
        let (w, h) = unsafe { &*frame }.size();
        unsafe { (*width, *height) = (w as u32, h as u32) };
    }

    /// The square of the full-size picture whose top-left corner is the pixel (x, y) of the upright picture,
    /// moved inside the frame if it reaches over an edge: fills `rgba` (xt5_crop_size squared x 4 bytes).
    /// 0 on success.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn xt5_crop(frame: *const Frame, film: u32, temp: f32, tint: f32, ev: f32, x: u32, y: u32, rgba: *mut u8, err: *mut c_char, err_len: usize) -> i32 {
        let r = unsafe { guard(err, err_len, || (*frame).crop(look(film, temp, tint, ev), x as usize, y as usize)) };
        r.map_or(1, |img| {
            unsafe { std::ptr::copy_nonoverlapping(img.as_ptr(), rgba, img.len()) };
            0
        })
    }

    /// Develops at full size on the default accelerator and writes `path` (.png, .jpg). 0 on success.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn xt5_export(frame: *const Frame, film: u32, temp: f32, tint: f32, ev: f32, path: *const c_char, err: *mut c_char, err_len: usize) -> i32 {
        let r = unsafe { guard(err, err_len, || save(&(*frame).develop(look(film, temp, tint, ev), "auto")?, CStr::from_ptr(path).to_str()?)) };
        if r.is_some() { 0 } else { 1 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_the_frame_with_margins() {
        for len in [5152, 7728, TILE, TILE + 1, 2 * CORE] {
            for core in (0..len).step_by(CORE) {
                let (w, end) = (window(core, len), (core + CORE).min(len));
                assert!(w + TILE <= len && w <= core && end <= w + TILE);
                assert!(w == 0 || core - w >= MARGIN, "context before the core");
                assert!(w + TILE == len || w + TILE - end >= MARGIN, "context after the core");
            }
        }
    }

    #[test]
    fn film_weights_match_the_film_list() {
        assert_eq!(FILM_WEIGHTS.len(), FILMS.len() * FILM_FLOATS * 4);
        assert!(films().is_sorted(), "films.f32 is written in sorted order");
        // a blown-out pixel stays neutral in a colour film
        let white = Film::load(films().position(|f| f == "provia").unwrap()).apply([1.0; 3]);
        assert!(white.iter().all(|v| (v - white[0]).abs() < 0.02 && *v > 0.9), "{white:?}");
    }
}
