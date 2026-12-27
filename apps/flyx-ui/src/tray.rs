// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The icon in the system's tray (Windows) or menu bar (macOS) while the console waits in the
//! background. Linux has no tray every desktop shows, so the window is minimized there instead.

/// What the user asked of the icon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayAction {
    Open,
    Quit,
}

/// Whether [`Tray::show`] can work here at all.
pub const HAS_TRAY: bool = cfg!(any(windows, target_os = "macos"));

#[cfg(any(windows, target_os = "macos"))]
mod icon {
    use super::TrayAction;
    use crate::i18n::{Lang, t};
    use cpui::{Bitmap, Waker};
    use std::sync::Arc;
    use std::sync::mpsc::{Receiver, Sender, channel};
    use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
    use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};

    const OPEN: &str = "open";
    const QUIT: &str = "quit";

    /// The icon, gone when dropped. Made and dropped on the thread of the window.
    pub struct Tray {
        _icon: TrayIcon,
    }

    /// The clicks on every [`Tray`] shown: their handlers can be set once in a process.
    pub struct TrayClicks(Receiver<TrayAction>);

    impl TrayClicks {
        pub fn listen(waker: &Waker) -> Self {
            let (tx, rx) = channel();
            let send = |tx: &Sender<TrayAction>, waker: &Waker, action| {
                let _ = tx.send(action);
                waker.wake();
            };
            TrayIconEvent::set_event_handler(Some({
                let (tx, waker) = (tx.clone(), waker.clone());
                move |event| {
                    // On macOS a click opens the menu.
                    if cfg!(windows)
                        && let TrayIconEvent::Click {
                            button: MouseButton::Left,
                            button_state: MouseButtonState::Up,
                            ..
                        } = event
                    {
                        send(&tx, &waker, TrayAction::Open);
                    }
                }
            }));
            let waker = waker.clone();
            let on_menu = move |event: MenuEvent| match event.id.as_ref() {
                OPEN => send(&tx, &waker, TrayAction::Open),
                QUIT => send(&tx, &waker, TrayAction::Quit),
                _ => {}
            };
            MenuEvent::set_event_handler(Some(Arc::new(on_menu)));
            Self(rx)
        }

        pub fn next(&self) -> Option<TrayAction> {
            self.0.try_recv().ok()
        }
    }

    impl Tray {
        pub fn show(lang: Lang, icon: &Bitmap) -> Option<Self> {
            let menu = Menu::new();
            menu.append_items(&[
                &MenuItem::with_id(OPEN, t(lang, "Open FLYX"), true, None),
                &PredefinedMenuItem::separator(),
                &MenuItem::with_id(QUIT, t(lang, "Quit with the server"), true, None),
            ])
            .ok()?;
            let (rgba, side) = shrink(icon.rgba(), icon.size().0 as usize, 5)?;
            TrayIconBuilder::new()
                .with_icon(Icon::from_rgba(rgba, side, side).ok()?)
                .with_tooltip("FLYX")
                .with_menu(Box::new(menu))
                .with_menu_on_left_click(cfg!(target_os = "macos"))
                .build()
                .ok()
                .map(|icon| Self { _icon: icon })
        }
    }

    /// A square picture `by` times smaller, each pixel the mean of those it stands for: the system's
    /// own scaling to a tray's 16 to 32 pixels leaves gaps when it starts from a large one.
    fn shrink(rgba: &[u8], side: usize, by: usize) -> Option<(Vec<u8>, u32)> {
        let small = side / by;
        if small == 0 || rgba.len() != side * side * 4 {
            return None;
        }
        let mut out = Vec::with_capacity(small * small * 4);
        for y in 0..small {
            for x in 0..small {
                for channel in 0..4 {
                    let sum: usize = (0..by * by)
                        .map(|i| ((y * by + i / by) * side + x * by + i % by) * 4 + channel)
                        .map(|at| usize::from(rgba[at]))
                        .sum();
                    out.push((sum / (by * by)) as u8);
                }
            }
        }
        Some((out, small as u32))
    }

    #[cfg(test)]
    mod tests {
        use super::shrink;

        #[test]
        fn shrinks_by_the_mean_of_each_block() {
            // Two by two blocks: the left column's are 0 and 200, the right one's all 40.
            let row = |a: u8, b: u8| [a, a, b, b].map(|v| [v; 4]).concat();
            let picture = [row(0, 40), row(200, 40), row(0, 40), row(200, 40)].concat();
            let (small, side) = shrink(&picture, 4, 2).expect("a square picture");
            assert_eq!(side, 2);
            assert_eq!(small, [[100; 4], [40; 4], [100; 4], [40; 4]].concat());
            assert!(shrink(&picture, 5, 2).is_none(), "a side that is not the picture's");
        }
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
mod icon {
    use super::TrayAction;
    use crate::i18n::Lang;
    use cpui::{Bitmap, Waker};

    pub struct Tray;
    pub struct TrayClicks;

    impl TrayClicks {
        pub fn listen(_waker: &Waker) -> Self {
            Self
        }

        pub fn next(&self) -> Option<TrayAction> {
            None
        }
    }

    impl Tray {
        pub fn show(_lang: Lang, _icon: &Bitmap) -> Option<Self> {
            None
        }
    }
}

pub use icon::{Tray, TrayClicks};
