# Handoff: an app that develops X-T5 RAF files into a film look

**Update 2026-12-03:** the app exists now — see [README.md](README.md) for what was built, measured and left out.
The RAF decoder is now a copy in `vendor/lightcraft`, not `~/projects/lightcraft-src`.
The rest of this file is the brief it was built from; "Open decisions" below are answered in the README.

**Goal** (the owner's words, 2026-12-03): an application that develops a Fujifilm X-T5 RAF into
the chosen film profile and saves it as PNG or JPEG.

Everything the app needs already exists in the research repository next door,
`../xtrans-dmz` (commit `0301d68` on `main`, no remote). This file says what to take and from
where. Nothing has been built or decided here beyond the goal — see "Open decisions".

Read first: [../xtrans-dmz/HANDOFF.md](../xtrans-dmz/HANDOFF.md). It describes the pipeline step
by step with formulas, the data formats, the expected quality and the known limits. This file does
not repeat it.

## Where to take what

All paths are relative to `../xtrans-dmz`.

| Need | Take it from | Notes |
|---|---|---|
| The pipeline, exactly | `HANDOFF.md`, "The pipeline, exactly (for a port)" | five steps; 4 and 5 can be merged |
| RAF decoding | `tools/rafdump/src/main.rs` (37 lines) — a use of the crate `lightcraft-raw` from `~/projects/lightcraft-src/crates/raw`, tag v0.21.1, MIT OR Apache-2.0 | built binary: `tools/rafdump/target/release/rafdump`; build environment: `README.md`, "tools/rafdump" |
| Mosaic → normalised, white-balanced | `train/real.py`: `load_mosaic`, `balanced` | constants `gen.CFA`, `gen.WHITE`, `gen.cfa_index` from `train/gen.py` |
| Demosaic network | `train/net.py`: `Cluster`, `cluster_colour`, `fuse`, `interp`, `cfa_index`, `windows`, `build`, `CFA`, `TENT` | about 100 lines of the 652; the rest is training and other networks |
| Demosaic of a whole frame in tiles | `train/real.py`: `tiled`, `load_model` | 768 px core + 12 px margin |
| Demosaic weights | `models/cluster24d3s.pt` (83 KB) | see "Weight files" |
| Film network | `train/film.py`: `Film` (20 lines), `load`, `render` | per pixel, 3 numbers in, 3 out |
| Film weights | `models/film/<film>.pt`, 20 files, 9 KB each | see "Weight files" |
| Test RAFs | `data/samples/raw/DSCF{1784,1785,1786,1789,1792,1795}.RAF`, 37 MB each | not in git; X-T5, DR200, daylight, ISO 500; `DSCF1792` is a portrait frame (`Rotate270`), the rest `Normal` |
| What the camera made of them | `data/samples/cam/min/<frame>_<film>.jpg`, all 20 films × 6 frames, 7728 × 5152 | not in git; the target the networks were fitted to |
| What our pipeline made of them | `runs/film/<frame>_classic-chrome.jpg`, `<frame>_pro-neg-std.jpg` for all six | not in git; a correct app reproduces these |
| Intermediate results | `data/samples/mosaic/<frame>.u16` + `.json`, `data/generated/demosaic/<frame>.cluster24d3s.npy` | not in git; to check a port step by step |
| Python environment | `.venv` (Python 3.10, torch 2.14.1, numpy 2.2.6, pillow 12.3, scipy 1.15) | inference needs torch, numpy, pillow |

Film names (the `<film>` in file names and the natural values for the app's profile option):
`acros acros-g acros-r acros-ye astia classic-chrome classic-neg eterna eterna-bleach-bypass mono
mono-g mono-r mono-ye nostalgic-neg pro-neg-hi pro-neg-std provia reala-ace sepia velvia`.

More X-T5 RAFs on this machine, outside both repositories: `~/Pictures/xraw-set/` (21 RAF, with
camera JPEGs of all 20 films in `out/`) and `~/Pictures/xraw-set2/` (18 RAF with people, DR100 and
DR200). They were never run through this pipeline. Their camera JPEGs were made with another
settings file (`~/Pictures/xraw-cli/sets.txt`: sharpness 0 instead of −4, another noise-reduction
value, dynamic range forced to 100) than the `sets-min.txt` the networks were fitted to, so the error
figures below do not apply to them.

### Weight files

Both kinds are `torch.save` of a plain dict `{"args": ..., "state": ...}`; `state` is a
`state_dict` of float32 tensors, so it converts to any other format in a few lines.

- `cluster24d3s.pt`: `args` = the training command line (`ch` 24, `k` 7, `deep` 3, `cluster` True, …),
  rebuilt into a module by `net.build(args)`. `state`: `look.weight` (24, 9, 3, 3), `bias` (24, 1, 1),
  `deep.{0,1,2}.weight` (24, 24, 3, 3) + `.bias` (24), `mid.weight` (24, 24, 1, 1) + `.bias`,
  `decide.weight` (49, 24, 1, 1) + `.bias` (49); `box` and `centre` are constants, not weights.
- `film/<film>.pt`: `args` = `{"width": 32, "act": "relu", "rare": 0.5, "demosaic": "cluster24d3s"}`.
  `state`: `matrix` (3, 3), `net.0.weight` (32, 3), `net.2.weight` (32, 32), `net.4.weight` (3, 32)
  and their biases. `film.load` refuses a file fitted on another demosaic.

### What the RAF decoder gives

`lightcraft_raw::decode(&bytes)` returns a `RawImage`; `rafdump` writes its fields to JSON. The app
needs: `data` (u16, whole sensor 7872 × 5196), `active_area` (x 12, y 21, 7728 × 5152), `black`
(mean 1022), `cfa` (pattern anchored at sensor pixel (0, 0)), `wb_multipliers` (as shot, G = 1),
`orientation`, `metadata` (EXIF-like fields: ISO, exposure, capture time, lens, …).

- Use 16383 as the white level, not the `white` field (16320 in three of the six files, 16383 in
  the others): the data clips at 16383 in all of them.
- The dynamic-range setting (DR100/200/400) is **not** among the fields `rafdump` writes. Whether
  the decoder exposes it elsewhere was not looked into.
- Only the six RAFs above were decoded in `xtrans-dmz`.

## What is missing between what exists and the goal

What exists is three separate commands with files on disk in between
(`rafdump` → `real.py` → `film.py --render`), written for research. For the app:

1. **One call, RAF in, picture out.** Today the paths of the intermediate `.npy` and `.json` are
   fixed inside `film.render`, and `film.py --render` fails without a camera JPEG of the frame.
2. **PNG.** Only JPEG is written today (Pillow, `quality=95, subsampling=0`), 8 bit. The film
   network returns floats in 0..1, so a 16-bit PNG is possible, but the networks were fitted to
   8-bit JPEGs and nothing finer was ever looked at.
3. **Orientation.** Ignored today: the picture comes out as the sensor recorded it, 7728 × 5152.
   The camera does the same and marks the turn in EXIF (`DSCF1792`: decoder says `Rotate270`, the
   camera's JPEG is 7728 × 5152 with EXIF orientation 8); our render of it has no such mark and
   opens lying on its side.
4. **Metadata and colour profile.** The output has no EXIF and no ICC profile; it is sRGB-encoded.
   The camera's JPEG has EXIF and also no ICC profile.
5. **Frames the networks were not made for.** Only DR200 was trained and tested; the app cannot
   currently tell which DR a file has (see above). Other cameras fail the CFA check in
   `real.load_mosaic` only if their pattern differs.
6. **White balance** is always the as-shot one from the file.

Merging steps 4 and 5 of the pipeline (feeding the film network the demosaic output directly,
clamped to 0..1, without the 16-bit `.npy` in between) is described in `../xtrans-dmz/HANDOFF.md`
but **was never run**; expect differences of about one 8-bit level from rounding, and measure them.

## Open decisions

The owner has decided only the goal. Not decided:

- **Language and form.** Command line or a window; Python with torch (reuses the reference code
  as is) or a standalone binary (Rust: the decoder is a Rust crate already, but the two networks
  have to be re-implemented and checked against the reference outputs).
- **Self-contained or not.** Copy the weights (0.3 MB) and the inference code here, or read them
  from `../xtrans-dmz` at run time.
- PNG bit depth, JPEG quality, whether to rotate, whether to copy EXIF.
- What to do with a file that is not X-T5 or not DR200: refuse, warn, or render anyway.

Proposed by the agent that wrote this file, **not confirmed by the owner** — the smallest thing
that meets the goal: a Python command `develop <in.RAF> <film> <out.png|out.jpg>` that runs the
existing `rafdump` binary into a temporary directory, then `real.load_mosaic` → `real.balanced` →
`real.tiled` → `Film`, and saves with Pillow by the extension of the output name. Weights and the
~150 lines of inference code copied here, with the source commit noted. Note that
`train/net.py` imports `bench` and `gen` at the top, and those import scipy; the functions listed
in the table need only torch and numpy.

## How to check the app

1. Render `DSCF1784` as `classic-chrome` and compare with
   `../xtrans-dmz/runs/film/DSCF1784_classic-chrome.jpg` (decoded pixels, not file bytes). The
   same steps on the same machine should give the same picture; skipping the `.npy` step should
   move pixels by about one level at most. Neither was measured.
2. Compare with the camera, `../xtrans-dmz/data/samples/cam/min/<frame>_<film>.jpg`: mean absolute
   difference in 8-bit levels, per pixel and per 8 × 8 block mean (the code is at the end of
   `train/film.py`, under `if a.render:`). Measured on 2026-12-03, single runs:

   | per pixel | 1784 | 1785 | 1786 | 1789 | 1792 | 1795 |
   |---|---|---|---|---|---|---|
   | classic-chrome | 2.45 | 2.34 | 2.60 | 2.46 | 2.52 | 2.30 |
   | pro-neg-std | 2.43 | 2.34 | 2.55 | 2.40 | 2.46 | 2.33 |

   Per 8 × 8 block: 0.72 for `DSCF1784` classic-chrome, 0.65–0.77 over the twelve.
3. Speed of the reference on this Mac (M3 Max, MPS), 40 MP: demosaic 3.5 s, film 2 s. `rafdump`
   was not timed.

## Limits inherited from xtrans-dmz

Full list: `../xtrans-dmz/HANDOFF.md`, "Known limits". The ones a user of the app will see:

- No sharpening, no noise reduction, no lens correction. Noise is about 2.2× the camera's JPEG
  (3.3 against 1.6 levels in a flat sky).
- One camera, one lens, one day, daylight, DR200 only.
- Thin dark lines on a bright background get an orange tint; lateral chromatic aberration is not
  corrected.
- Very bright saturated colours are cut where green clips.
- Checked by eye at full size: Provia on two frames only.

## Rules

- Clean-room, as in `xtrans-dmz`: do **not** read GPL raw converters (darktable, RawTherapee,
  LibRaw, rawspeed, dcraw). The RAF decoder is LightCraft's (MIT OR Apache-2.0).
- Never commit RAFs, rendered pictures, `data/` or `.DS_Store`. Commit only when the owner asks.
  Nothing is committed here yet.
- Code comments and documentation in English. A known shortcut is marked in code as
  `shortcut: <the limit>, <when to revisit>`.
- Do not train from here and do not write into `../xtrans-dmz/models/`: training there overwrites
  the weights (see `../xtrans-dmz/TRAINING.md`).
- The owner's knowledge base: `~/Documents/Knowledge/projects/xt5-raf-develop/` (this project) and
  `~/Documents/Knowledge/projects/xtrans-dmz/` (decisions behind the pipeline).
