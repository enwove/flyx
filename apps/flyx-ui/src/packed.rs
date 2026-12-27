// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
//! What the console embeds deflated (build.rs, `pack`): its font and its translations' texts, 1.2 MB of the
//! program that take 0.6. Each is unpacked once, when the console first needs it, and kept.

fn unpack(deflated: &[u8]) -> &'static [u8] {
    let bytes = miniz_oxide::inflate::decompress_to_vec_zlib(deflated).expect("packed by build.rs");
    bytes.leak()
}

/// Inter, as `third_party/inter` has it.
pub fn inter() -> &'static [u8] {
    static INTER: std::sync::LazyLock<&'static [u8]> =
        std::sync::LazyLock::new(|| unpack(include_bytes!(concat!(env!("OUT_DIR"), "/inter.ttf.z"))));
    *INTER
}

/// The texts of every language, which the generated tables' spans point into.
pub(crate) fn i18n_pool() -> &'static str {
    let bytes = unpack(include_bytes!(concat!(env!("OUT_DIR"), "/i18n_pool.txt.z")));
    std::str::from_utf8(bytes).expect("packed by build.rs")
}
