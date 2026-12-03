//! Develops a Fujifilm X-T5 RAF into a film look.
//!
//!     xt5-raf-develop <in.RAF> <film> <out.png|out.jpg> [--device auto|gpu|npu|cpu] [--ev STOPS] [--temp -1..1] [--tint -1..1]
//!     xt5-raf-develop <in.RAF> <film> <out.png> --preview      # what the windows show: the fast 1/6-size render
//!     xt5-raf-develop <in.RAF> <film> <out.png> --crop X,Y     # and a 768 x 768 square of the full-size picture at that pixel
use std::{env, fs, process::exit, time::Instant};

use xt5::{Frame, Look, Res, films, save};

const USAGE: &str = "usage: xt5-raf-develop <in.RAF> <film> <out.png|out.jpg> [--device auto|gpu|npu|cpu] [--ev STOPS] [--temp -1..1] [--tint -1..1] [--preview] [--crop X,Y]";

/// Removes `--name value` from the arguments and returns the value.
fn option(args: &mut Vec<String>, name: &str) -> Option<String> {
    let i = args.iter().position(|a| a == name)?;
    let v = args.get(i + 1).cloned();
    args.drain(i..(i + 2).min(args.len()));
    v
}

fn run() -> Res<()> {
    let mut args: Vec<String> = env::args().skip(1).collect();
    let device = option(&mut args, "--device").unwrap_or("auto".into());
    let number = |args: &mut Vec<String>, name| option(args, name).map_or(Ok(0.0), |v| v.parse::<f32>());
    let (ev, temp, tint) = (number(&mut args, "--ev")?, number(&mut args, "--temp")?, number(&mut args, "--tint")?);
    let crop = option(&mut args, "--crop");
    let preview = args.iter().position(|a| a == "--preview").map(|i| args.remove(i)).is_some();
    let names = films().collect::<Vec<_>>().join(" ");
    let [input, film, output] = args.as_slice() else { return Err(format!("{USAGE}\nfilms: {names}").into()) };
    if !["auto", "gpu", "npu", "cpu"].contains(&device.as_str()) {
        return Err("--device is one of auto, gpu, npu, cpu".into());
    }
    let film = films().position(|f| f == film).ok_or(format!("unknown film {film}; films: {names}"))?;
    let look = Look { film, temp, tint, ev };
    let t = Instant::now();
    let frame = Frame::open(&fs::read(input)?)?;
    eprintln!("decoded in {:.1} s", t.elapsed().as_secs_f32());
    if preview {
        let t = Instant::now();
        let img = frame.preview(look, 1);
        eprintln!("preview {}x{} in {:.0} ms", img.width(), img.height(), t.elapsed().as_secs_f32() * 1000.0);
        return Ok(img.save(output)?);
    }
    if let Some(at) = crop {
        let (x, y) = at.split_once(',').ok_or("--crop takes X,Y")?;
        // twice per film, on this film and on the next one: the window's sequence when the film is changed
        for film in [look.film, (look.film + 1) % films().count(), look.film] {
            for _ in 0..2 {
                let t = Instant::now();
                frame.crop(Look { film, ..look }, x.parse()?, y.parse()?)?.save(output)?;
                eprintln!("crop, film {film}, in {:.0} ms", t.elapsed().as_secs_f32() * 1000.0);
            }
        }
        return Ok(());
    }
    save(&frame.develop(look, &device)?, output)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        exit(1);
    }
}
