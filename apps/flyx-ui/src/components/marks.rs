// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Marks CPUI has no icon for: the coding agents', Hugging Face's and flyx's own lockup, as filled
//! paths rasterized at the display's pixels. Where the third-party ones are from: `docs/prior-art.md`.

use crate::theme::FlyxPalette;
use cpui::{Bitmap, Color, Ui};
use std::cell::RefCell;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mark {
    Claude,
    Codex,
    DeepSeek,
    OpenCode,
    Pi,
    HuggingFace,
    Lockup,
}

impl Mark {
    /// The mark's own colour, for the ones that have one.
    pub fn color(self, text: Color) -> Color {
        match self {
            Mark::Claude => Color::hex(0xd97757),
            Mark::DeepSeek => Color::hex(0x4d6bfe),
            _ => text,
        }
    }

    fn art(self) -> &'static Art {
        match self {
            Mark::Claude => &CLAUDE,
            Mark::Codex => &CODEX,
            Mark::DeepSeek => &DEEPSEEK,
            Mark::OpenCode => &OPENCODE,
            Mark::Pi => &PI,
            Mark::HuggingFace => &HUGGING_FACE,
            Mark::Lockup => &LOCKUP,
        }
    }
}

#[derive(Clone, Copy)]
enum Ink {
    /// The colour asked for.
    Text,
    Faded,
    /// Clears what is under it.
    Erase,
    /// The lockup's own colours.
    Pill(usize),
    Fly,
    X,
}

/// Paths of absolute `M`, `L`, `C` and `Z` commands on a `w` x `h` canvas, filled even-odd in order.
struct Art {
    w: f32,
    h: f32,
    layers: &'static [(&'static str, Ink)],
}

/// Draws `mark`, `height` logical pixels high.
pub fn render_mark(ui: &mut Ui<'_>, mark: Mark, height: f32, color: Color) {
    let bitmap = mark_bitmap(ui, mark, height, color);
    let (w, h) = bitmap.size();
    let scale = ui.scale_factor();
    ui.image(&bitmap).size(w as f32 / scale, h as f32 / scale);
}

/// `mark` as the icon of a button, tab or menu item, for the 16 px those draw.
pub fn mark_icon(ui: &Ui<'_>, mark: Mark, color: Color) -> Bitmap {
    mark_bitmap(ui, mark, 16.0, color)
}

fn mark_bitmap(ui: &Ui<'_>, mark: Mark, height: f32, color: Color) -> Bitmap {
    type Key = (Mark, u32, [u8; 4], bool);
    thread_local! {
        static CACHE: RefCell<HashMap<Key, Bitmap>> = RefCell::new(HashMap::new());
    }
    let palette = FlyxPalette::from_ui(ui);
    let px = (height * ui.scale_factor()).round().max(1.0) as u32;
    let key = (mark, px, rgba(color), palette.is_dark);
    CACHE.with_borrow_mut(|cache| {
        cache
            .entry(key)
            .or_insert_with(|| rasterize(mark.art(), px, color, &palette))
            .clone()
    })
}

fn rgba(color: Color) -> [u8; 4] {
    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    [byte(color.r), byte(color.g), byte(color.b), byte(color.a)]
}

fn rasterize(art: &Art, height: u32, text: Color, palette: &FlyxPalette) -> Bitmap {
    let scale = height as f32 / art.h;
    let width = (art.w * scale).ceil() as u32;
    let mut out = vec![0u8; (width * height * 4) as usize];
    for &(path, ink) in art.layers {
        let color = match ink {
            Ink::Text => Some(text),
            Ink::Faded => Some(text.alpha(text.a * 0.4)),
            Ink::Erase => None,
            Ink::Pill(i) => Some(palette.brand_pills[i]),
            Ink::Fly => Some(palette.brand_fly),
            Ink::X => Some(palette.brand_x),
        };
        let coverage = fill(&edges(path, scale), width as usize, height as usize);
        for (px, &cover) in out.as_chunks_mut::<4>().0.iter_mut().zip(&coverage) {
            let under = f32::from(px[3]) / 255.0;
            let Some(color) = color else {
                px[3] = (under * (1.0 - cover) * 255.0).round() as u8;
                continue;
            };
            let over = cover * color.a;
            let alpha = over + under * (1.0 - over);
            if alpha <= 0.0 {
                continue;
            }
            let ink = rgba(color);
            for (dst, &src) in px[..3].iter_mut().zip(&ink) {
                let mixed = f32::from(src) * over + f32::from(*dst) * under * (1.0 - over);
                *dst = (mixed / alpha).round() as u8;
            }
            px[3] = (alpha * 255.0).round() as u8;
        }
    }
    Bitmap::from_rgba(width, height, out).expect("the buffer is width x height x 4")
}

type Point = (f32, f32);

/// The path's outline as straight edges, in pixels.
fn edges(path: &str, scale: f32) -> Vec<(Point, Point)> {
    const CURVE_STEPS: u32 = 12;
    let mut edges = Vec::new();
    let (mut start, mut at) = ((0.0, 0.0), (0.0, 0.0));
    for (i, _) in path.match_indices(|c: char| c.is_ascii_alphabetic()) {
        let args = &path[i + 1..];
        let end = args.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(args.len());
        let mut n = args[..end].split_ascii_whitespace().map(|v| {
            v.parse::<f32>().expect("mark paths hold numbers") * scale
        });
        let mut point = || (n.next().unwrap_or(0.0), n.next().unwrap_or(0.0));
        match path.as_bytes()[i] {
            b'M' => {
                start = point();
                at = start;
            }
            b'L' => {
                let to = point();
                edges.push((at, to));
                at = to;
            }
            b'C' => {
                let (p0, p1, p2, p3) = (at, point(), point(), point());
                for step in 1..=CURVE_STEPS {
                    let t = step as f32 / CURVE_STEPS as f32;
                    let u = 1.0 - t;
                    let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
                    let to = (
                        a * p0.0 + b * p1.0 + c * p2.0 + d * p3.0,
                        a * p0.1 + b * p1.1 + c * p2.1 + d * p3.1,
                    );
                    edges.push((at, to));
                    at = to;
                }
            }
            _ => {
                edges.push((at, start));
                at = start;
            }
        }
    }
    edges
}

/// How much of each pixel the edges enclose (even-odd): exact across, sampled down.
fn fill(edges: &[(Point, Point)], width: usize, height: usize) -> Vec<f32> {
    const ROWS: usize = 8;
    let mut coverage = vec![0.0f32; width * height];
    let mut crossings = Vec::new();
    for row in 0..height * ROWS {
        let y = (row as f32 + 0.5) / ROWS as f32;
        crossings.clear();
        crossings.extend(edges.iter().filter(|(a, b)| (a.1 <= y) != (b.1 <= y)).map(|(a, b)| {
            (a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0)).clamp(0.0, width as f32)
        }));
        crossings.sort_by(f32::total_cmp);
        let line = &mut coverage[row / ROWS * width..][..width];
        for span in crossings.as_chunks::<2>().0 {
            for (x, cover) in line.iter_mut().enumerate().skip(span[0] as usize) {
                let part = span[1].min(x as f32 + 1.0) - span[0].max(x as f32);
                if part <= 0.0 {
                    break;
                }
                *cover += part / ROWS as f32;
            }
        }
    }
    coverage
}
const CLAUDE: Art = Art {
    w: 24.0,
    h: 24.0,
    layers: &[
        (
            "M21 10.5L24 10.5L24 13.5L21 13.5L21 16.5L19.5 16.5L19.5 19.5L18 19.5L18 16.5L16.5 \
             16.5L16.5 19.5L15 19.5L15 16.5L9 16.5L9 19.5L7.5 19.5L7.5 16.5L6 16.5L6 19.5L4.5 19.5\
             L4.5 16.5L3 16.5L3 13.5L0 13.5L0 10.5L3 10.5L3 4.5L21 4.5ZM6 10.5L7.5 10.5L7.5 7.5L6 \
             7.5ZM16.5 10.5L18 10.5L18 7.5L16.5 7.5Z",
            Ink::Text,
        ),
    ],
};

const CODEX: Art = Art {
    w: 24.0,
    h: 24.0,
    layers: &[
        (
            "M8.09 0.46C9.05 0.06 10.1 -0.08 11.13 0.04C12.46 0.2 13.65 0.76 14.7 1.74C14.72 1.77 \
             14.76 1.78 14.8 1.77C16.21 1.42 17.56 1.55 18.86 2.14L18.93 2.17L19.08 2.24C20.44 \
             2.95 21.41 4.01 22 5.44C22.28 6.12 22.42 6.83 22.42 7.57C22.44 8.12 22.38 8.67 22.24 \
             9.2C22.23 9.25 22.24 9.31 22.28 9.35C23.07 10.15 23.61 11.15 23.86 12.24C24.24 14.14 \
             23.85 15.86 22.67 17.38L22.49 17.6C21.72 18.49 20.7 19.14 19.56 19.45C19.51 19.47 \
             19.47 19.51 19.45 19.56C19.2 20.29 18.94 20.92 18.46 21.55C17.26 23.13 15.5 24.01 \
             13.52 24C11.93 23.99 10.53 23.41 9.31 22.26C9.27 22.23 9.22 22.22 9.17 22.23C8.65 \
             22.4 8.13 22.42 7.56 22.42C6.66 22.41 5.77 22.2 4.97 21.79C4.12 21.38 3.39 20.77 2.82 \
             20.01C2.62 19.75 2.42 19.49 2.27 19.19C2.07 18.78 1.9 18.35 1.77 17.91C1.51 16.91 1.5 \
             15.85 1.76 14.85C1.77 14.82 1.77 14.8 1.77 14.77C1.76 14.75 1.75 14.72 1.73 14.71\
             C1.11 14.08 0.64 13.33 0.35 12.51C0.16 12 0.04 11.46 0.02 10.92C-0.03 10.2 0.03 9.48 \
             0.2 8.79C0.65 7.3 1.51 6.14 2.78 5.29C3.06 5.1 3.33 4.96 3.58 4.85C3.87 4.73 4.16 \
             4.63 4.44 4.55C4.49 4.54 4.52 4.5 4.53 4.46C4.75 3.68 5.12 2.95 5.64 2.31C6.32 1.46 \
             7.13 0.85 8.09 0.46ZM7.28 8.31C7.05 7.9 6.53 7.76 6.12 7.99C5.72 8.22 5.58 8.74 5.81 \
             9.15L7.5 12.11L5.82 14.96C5.6 15.36 5.74 15.86 6.13 16.09C6.52 16.33 7.03 16.21 7.27 \
             15.83L9.21 12.55C9.37 12.29 9.37 11.97 9.22 11.7L7.28 8.31ZM12.73 14.55C12.28 14.57 \
             11.93 14.95 11.93 15.39C11.93 15.84 12.28 16.22 12.73 16.24L17.58 16.24C18.03 16.22 \
             18.38 15.85 18.38 15.39C18.38 14.94 18.03 14.57 17.58 14.55L12.73 14.55Z",
            Ink::Text,
        ),
    ],
};

const DEEPSEEK: Art = Art {
    w: 24.0,
    h: 24.0,
    layers: &[
        (
            "M23.75 4.65C23.49 4.53 23.38 4.76 23.24 4.88C23.19 4.92 23.14 4.97 23.1 5.02C22.73 \
             5.42 22.29 5.68 21.73 5.65C20.9 5.6 20.19 5.86 19.56 6.49C19.43 5.71 18.99 5.25 18.32 \
             4.95C17.96 4.79 17.61 4.64 17.36 4.3C17.19 4.06 17.14 3.79 17.06 3.52C17 3.36 16.95 \
             3.2 16.76 3.17C16.56 3.14 16.49 3.31 16.41 3.45C16.09 4.02 15.97 4.65 15.98 5.29\
             C16.01 6.72 16.62 7.87 17.82 8.68C17.96 8.78 18 8.87 17.95 9C17.87 9.28 17.77 9.56 \
             17.69 9.84C17.63 10.02 17.55 10.06 17.36 9.98C16.71 9.7 16.12 9.3 15.62 8.8C14.76 \
             7.97 13.99 7.06 13.02 6.34C12.8 6.17 12.57 6.02 12.34 5.87C11.35 4.91 12.47 4.13 \
             12.72 4.03C12.99 3.93 12.82 3.6 11.94 3.6C11.07 3.61 10.27 3.9 9.26 4.29C9.11 4.35 \
             8.95 4.39 8.79 4.43C7.84 4.25 6.87 4.21 5.91 4.32C4.02 4.53 2.52 5.42 1.41 6.95C0.08 \
             8.78 -0.23 10.85 0.15 13.02C0.56 15.3 1.72 17.2 3.51 18.67C5.37 20.21 7.51 20.96 9.95 \
             20.81C11.43 20.73 13.08 20.53 14.94 18.95C15.41 19.19 15.91 19.28 16.72 19.35C17.35 \
             19.41 17.96 19.32 18.43 19.22C19.16 19.07 19.11 18.39 18.85 18.26C16.69 17.26 17.17 \
             17.67 16.73 17.34C17.83 16.04 19.5 13.74 20.02 10.6C20.07 10.26 20.13 9.77 20.13 9.49\
             C20.12 9.32 20.16 9.25 20.36 9.23C20.9 9.17 21.42 9.01 21.9 8.76C23.3 7.99 23.86 6.74 \
             24 5.24C24.02 5.01 23.99 4.77 23.75 4.65M11.58 18.17C9.49 16.53 8.48 15.98 8.06 16.01\
             C7.67 16.03 7.74 16.48 7.83 16.77C7.92 17.06 8.03 17.26 8.2 17.51C8.31 17.68 8.39 \
             17.93 8.08 18.11C7.41 18.53 6.24 17.97 6.19 17.95C4.83 17.15 3.69 16.09 2.89 14.64\
             C2.11 13.25 1.66 11.75 1.59 10.16C1.57 9.77 1.68 9.64 2.06 9.57C2.57 9.47 3.09 9.46 \
             3.59 9.53C5.73 9.84 7.54 10.79 9.06 12.3C9.93 13.16 10.59 14.19 11.26 15.19C11.98 \
             16.26 12.76 17.27 13.74 18.11C14.09 18.4 14.37 18.62 14.63 18.78C13.83 18.87 12.49 \
             18.89 11.58 18.17ZM12.58 11.73C12.58 11.63 12.63 11.53 12.71 11.48C12.8 11.42 12.9 \
             11.41 13 11.44C13.04 11.46 13.08 11.48 13.11 11.51C13.17 11.57 13.2 11.65 13.19 11.73\
             C13.19 11.9 13.06 12.04 12.89 12.04C12.81 12.04 12.73 12 12.67 11.95C12.61 11.89 \
             12.58 11.81 12.58 11.73M15.69 13.32C15.49 13.41 15.29 13.48 15.1 13.48C14.81 13.49 \
             14.53 13.4 14.3 13.23C14.03 13 13.83 12.87 13.75 12.47C13.72 12.28 13.73 12.08 13.77 \
             11.89C13.84 11.56 13.76 11.35 13.53 11.16C13.34 11 13.1 10.96 12.84 10.96C12.75 10.95 \
             12.66 10.93 12.58 10.88C12.52 10.85 12.47 10.8 12.45 10.73C12.43 10.66 12.43 10.58 \
             12.47 10.52C12.52 10.44 12.59 10.37 12.66 10.31C13.02 10.11 13.43 10.18 13.81 10.33\
             C14.16 10.47 14.43 10.74 14.81 11.11C15.2 11.56 15.27 11.69 15.5 12.03C15.67 12.29 \
             15.83 12.56 15.94 12.87C16.01 13.07 15.92 13.23 15.69 13.32",
            Ink::Text,
        ),
    ],
};

const OPENCODE: Art = Art {
    w: 24.0,
    h: 24.0,
    layers: &[
        (
            "M21.6 24L2.4 24L2.4 0L21.6 0ZM16.8 4.8L7.2 4.8L7.2 19.2L16.8 19.2Z",
            Ink::Text,
        ),
        (
            "M16.8 9.6L16.8 19.2L7.2 19.2L7.2 9.6Z",
            Ink::Faded,
        ),
    ],
};

const PI: Art = Art {
    w: 24.0,
    h: 24.0,
    layers: &[
        (
            "M0 0L0 24L6 24L6 18L12 18L12 12L6 12L6 6L12 6L12 12L18 12L18 0ZM18 12L18 24L24 24L24 \
             12Z",
            Ink::Text,
        ),
    ],
};

const HUGGING_FACE: Art = Art {
    w: 500.0,
    h: 463.0,
    layers: &[
        (
            "M434 222C434 121 352 39 250 39C148 39 66 121 66 222C66 323 148 404 250 404C352 404 \
             434 323 434 222Z\
             M45 222C45 109 137 18 250 18C363 18 455 109 455 222C455 334 363 426 250 426C137 426 45 334 45 222Z",
            Ink::Text,
        ),
        (
            "M202 404C217 383 216 367 196 348C176 328 164 299 164 299C164 299 160 282 150 284C140 \
             286 133 310 153 326C174 341 149 352 141 337C133 323 111 286 100 279C89 272 81 276 84 \
             290C86 305 134 340 129 348C124 355 108 339 108 339C108 339 57 293 46 305C35 317 55 \
             327 82 343C110 360 112 364 108 370C104 377 43 326 37 348C32 369 100 375 96 390C91 405 \
             48 362 39 379C30 395 100 415 101 415C124 421 182 433 202 404ZM297 404C282 383 283 367 \
             303 348C323 328 335 299 335 299C335 299 339 282 349 284C359 286 366 310 346 326C325 \
             341 350 352 358 337C366 323 388 286 399 279C410 272 418 276 416 290C413 305 366 340 \
             370 348C375 355 391 339 391 339C391 339 442 293 453 305C464 317 444 327 417 343C389 \
             360 387 364 391 370C395 377 456 326 462 348C467 369 399 375 404 390C408 405 452 362 \
             460 379C469 395 399 415 398 415C375 421 317 433 297 404Z",
            Ink::Erase,
        ),
        (
            "M91 255C82 255 75 258 70 265C66 269 63 275 63 284C59 283 56 283 52 283C44 283 37 286 \
             32 292C25 299 22 308 23 317C24 321 25 325 27 328C23 332 20 337 18 343C17 348 16 358 \
             22 368C22 368 21 369 21 370C17 377 17 386 20 394C26 406 39 416 65 426C81 432 96 436 \
             96 436C118 442 137 445 154 445C184 445 207 435 219 417C240 387 237 360 210 334C196 \
             319 186 298 184 293C180 279 169 264 151 264L151 264C150 264 148 264 147 264C139 265 \
             132 270 127 276C122 270 116 265 112 262C105 257 98 255 91 255ZM91 276C94 276 97 277 \
             101 279C112 286 134 323 141 338C144 343 149 345 153 345C161 345 167 337 153 326C133 \
             311 140 286 150 284C150 284 151 284 151 284C160 284 164 300 164 300C164 300 176 329 \
             196 348C215 368 216 384 202 405C192 419 173 421 154 421C134 421 113 418 101 415C101 \
             415 31 396 40 380C41 377 44 376 47 376C59 376 82 394 92 394C94 394 96 392 96 390C101 \
             374 33 370 38 348C39 344 42 343 46 343C62 343 100 372 107 372C108 372 108 372 109 371\
             C112 365 111 360 83 343C56 327 36 318 47 306C48 304 50 304 52 304C69 304 108 339 108 \
             339C108 339 119 350 126 350C127 350 128 350 129 348C134 341 87 305 84 291C82 281 85 \
             276 91 276Z",
            Ink::Text,
        ),
        (
            "M408 255C417 255 424 258 430 265C433 269 436 275 436 284C440 283 444 283 447 283C455 \
             283 462 286 468 292C474 299 477 308 476 317C475 321 474 325 472 328C476 332 480 337 \
             481 343C482 348 484 358 477 368C477 368 478 369 478 370C482 377 482 386 479 394C474 \
             406 460 416 434 426C418 432 403 436 403 436C382 442 362 445 345 445C315 445 292 435 \
             280 417C259 387 262 360 289 334C303 319 313 298 315 293C319 279 330 264 348 264L348 \
             264C350 264 351 264 352 264C360 265 367 270 372 276C377 270 383 265 387 262C394 257 \
             401 255 408 255ZM408 276C405 276 402 277 398 279C387 286 366 323 358 338C355 343 350 \
             345 346 345C338 345 332 337 346 326C366 311 359 286 349 284C349 284 348 284 348 284\
             C339 284 335 300 335 300C335 300 324 329 304 348C284 368 283 384 297 405C307 419 326 \
             421 345 421C366 421 386 418 398 415C398 415 468 396 460 380C458 377 456 376 452 376\
             C440 376 417 394 407 394C405 394 404 392 403 390C398 374 466 370 461 348C460 344 457 \
             343 453 343C437 343 400 372 392 372C391 372 391 372 390 371C387 365 388 360 416 343\
             C443 327 463 318 452 306C451 304 449 304 447 304C430 304 391 339 391 339C391 339 380 \
             350 374 350C372 350 371 350 370 348C365 341 412 305 415 291C417 281 414 276 408 276Z",
            Ink::Text,
        ),
        (
            "M319 229C319 205 289 241 251 242C213 241 182 205 182 229C182 245 190 270 210 286C214 \
             272 236 261 239 262C243 265 243 271 251 276C258 271 258 265 262 262C266 261 288 272 \
             292 286C312 270 319 245 319 229L319 229ZM262 262C258 265 258 271 251 276C243 271 243 \
             265 239 262C236 261 214 272 210 286C220 293 233 299 251 299C251 299 251 299 251 299\
             C251 299 251 299 251 299C268 299 281 293 292 286C288 272 266 261 262 262L262 262Z",
            Ink::Text,
        ),
        (
            "M313 172C320 174 322 188 329 184C342 177 347 161 340 148C333 136 317 131 304 138C292 \
             144 287 160 294 173C297 179 307 170 313 172ZM189 172C182 174 179 188 172 184C159 177 \
             155 161 161 148C168 136 184 131 197 138C210 144 215 160 208 173C205 179 195 170 189 \
             172Z",
            Ink::Text,
        ),
    ],
};

const LOCKUP: Art = Art {
    w: 444.786,
    h: 104.88,
    layers: &[
        (
            "M0 6.6C0 3.8 2.3 1.5 5.1 1.5C7.9 1.5 10.2 3.8 10.2 6.6L10.2 98.2\
             C10.2 101 7.9 103.3 5.1 103.3C2.3 103.3 0 101 0 98.2Z",
            Ink::Pill(0),
        ),
        (
            "M24.6 8.5C24.6 4.5 27.8 1.3 31.8 1.3C35.8 1.3 39 4.5 39 8.5L39 96.3\
             C39 100.3 35.8 103.5 31.8 103.5C27.8 103.5 24.6 100.3 24.6 96.3Z",
            Ink::Pill(1),
        ),
        (
            "M53.4 11.3C53.4 5.7 58 1.1 63.6 1.1C69.2 1.1 73.8 5.7 73.8 11.3L73.8 93.7\
             C73.8 99.3 69.2 103.9 63.6 103.9C58 103.9 53.4 99.3 53.4 93.7Z",
            Ink::Pill(2),
        ),
        (
            "M88.2 15C88.2 7 94.6 0.6 102.6 0.6C110.6 0.6 117 7 117 15L117 89.9\
             C117 97.9 110.6 104.3 102.6 104.3C94.6 104.3 88.2 97.9 88.2 89.9Z",
            Ink::Pill(3),
        ),
        (
            "M131.3 20.4C131.3 9.1 140.4 0 151.7 0C163 0 172.1 9.1 172.1 20.4L172.1 84.4\
             C172.1 95.7 163 104.8 151.7 104.8C140.4 104.8 131.3 95.7 131.3 84.4Z",
            Ink::Pill(4),
        ),
        (
            "M201.4 85.2C199.3 85.2 198.3 84.2 198.3 82.1L198.3 22.8C198.3 20.7 199.3 19.7 201.4 \
             19.7L237.7 19.7C238.7 19.7 239.5 19.9 240.1 20.5C240.6 21 240.9 21.8 240.9 22.8C240.9 \
             24.9 239.8 26 237.7 26L204.6 26L204.6 48.9L226.5 48.9C228.6 48.9 229.6 50 229.6 52.1\
             C229.6 54.2 228.6 55.2 226.5 55.2L204.6 55.2L204.6 82.1C204.6 84.2 203.5 85.2 201.4 \
             85.2Z",
            Ink::Fly,
        ),
        (
            "M267.7 85.2C265.6 85.2 264.6 84.2 264.6 82.1L264.6 22.8C264.6 20.7 265.6 19.7 267.7 \
             19.7C269.8 19.7 270.9 20.7 270.9 22.8L270.9 78.9L300.4 78.9C302.5 78.9 303.5 80 303.5 \
             82.1C303.5 84.2 302.5 85.2 300.4 85.2Z",
            Ink::Fly,
        ),
        (
            "M348.2 85.2C346.1 85.2 345 84.2 345 82.1L345 60.4L322.5 24.7C321.4 22.9 321.8 21.4 \
             323.5 20.3C324.4 19.7 325.2 19.5 325.9 19.7C326.7 19.8 327.3 20.4 327.8 21.3L348.2 \
             53.7L369.1 21.2C369.6 20.4 370.3 19.9 371 19.7C371.8 19.5 372.6 19.8 373.4 20.4C374.3 \
             20.9 374.9 21.6 375 22.3C375.2 23 374.9 23.8 374.3 24.7L351.3 60.4L351.3 82.1C351.3 \
             84.2 350.3 85.2 348.2 85.2Z",
            Ink::Fly,
        ),
        (
            "M397.2 84.5C395.5 83.3 395.3 81.9 396.4 80.1L415.9 51.6L396.8 24.8C395.7 23.1 395.9 \
             21.6 397.6 20.4C399.3 19.2 400.8 19.4 402 21.2L420 46.5L438.5 21.1C439.2 20.2 439.9 \
             19.8 440.7 19.7C441.4 19.6 442.1 19.9 442.9 20.5C443.8 21.1 444.3 21.8 444.4 22.5\
             C444.5 23.2 444.2 24 443.6 24.8L423.9 51.9L444 80.1C445.2 81.8 445 83.2 443.2 84.5\
             C441.5 85.7 440.1 85.4 438.9 83.7L419.8 57L401.6 83.7C400.4 85.4 399 85.6 397.2 84.5Z",
            Ink::X,
        ),
    ],
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_mark_draws_ink_inside_its_box() {
        let palette = FlyxPalette::light();
        for mark in [
            Mark::Claude,
            Mark::Codex,
            Mark::DeepSeek,
            Mark::OpenCode,
            Mark::Pi,
            Mark::HuggingFace,
            Mark::Lockup,
        ] {
            let bitmap = rasterize(mark.art(), 32, palette.text, &palette);
            let (w, h) = bitmap.size();
            let inked = bitmap.rgba().as_chunks::<4>().0.iter().filter(|px| px[3] > 127).count();
            let share = inked as f32 / (w * h) as f32;
            assert!((0.15..0.8).contains(&share), "{mark:?} covers {share}");
        }
    }

    #[test]
    fn fill_is_exact_on_a_half_pixel_box_and_leaves_holes() {
        let half = fill(&edges("M0.5 0L2 0L2 1L0.5 1Z", 1.0), 3, 1);
        assert_eq!(half, [0.5, 1.0, 0.0]);
        let ring = fill(&edges("M0 0L3 0L3 3L0 3ZM1 1L2 1L2 2L1 2Z", 1.0), 3, 3);
        assert_eq!(ring[4], 0.0);
        assert_eq!(ring.iter().sum::<f32>(), 8.0);
    }
}
