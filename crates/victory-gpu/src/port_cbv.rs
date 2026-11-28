//! Renderer port #5: the title's constant buffers read by the card where the
//! title has them (`VICTORY_PORT_CBV=1`, off by default; read in [`on`]).
//!
//! What the console allows: a constant buffer anywhere on 16 bytes. What
//! D3D12 asks: a constant buffer view on 256. So the layer made every
//! constant buffer a draw's tables name afresh at each submission: a copy of
//! its bytes (out of title memory, on the CPU) into upload memory of its own
//! on 256, and a view of that ([`crate::draw`]'s tables): ~23,000 a frame of
//! the city, ~9 MB, and as many steps of the submitting thread. With renderer
//! port 1 (`VICTORY_PORT_CONSTANTS=1`) the memory they are copied out of is
//! the card's to read in place already.
//!
//! What is done here instead: shaders are translated to read constant buffers
//! as raw bytes (`victory_shader::emit::constants_raw`): a table's through
//! its slot, which the host makes a raw view of the same bytes, a root one as
//! a root SRV. A raw view starts on 16 bytes, a root SRV on 4. So a constant
//! buffer of a table in title memory in place is a raw view of the title's
//! bytes, made at the slot its shader reads, and nothing is copied or done at
//! submission; a root one is bound at its address as root SRVs are. Constant
//! buffers anywhere else are copied as before (their slot's raw view is a
//! view of the copy); a title slot that holds a constant buffer view gets a
//! raw view too (a raw read through a constant buffer view has no end on
//! AMD).
//!
//! What it assumes: what the card reads of a constant buffer at a draw is
//! what the title's CPU wrote before it submitted, as for every other title
//! buffer in place (renderer port 1): before, the copy at submission was
//! taken then whatever the title wrote after. The title writes its constants
//! into a ring it waits on its fences for.
//!
//! Ported from Belobug/VIctory-Belobug-AMD commit 3920dc2 (see the commit
//! message), adapted to this tree's per-draw fresh tables: the raw view goes
//! at the same slot the shader reads, as there is no raw-twin mechanism here.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether renderer port #5 is on: the shaders' side
/// (`victory_shader::emit::constants_raw`) and the host's views follow the
/// same switch.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = victory_shader::emit::constants_raw();
        if on {
            tracing::info!(
                "renderer port 5 (VICTORY_PORT_CBV=1): constant buffers are read as raw bytes; a table's in title memory in place is \
                 given to the card where it is, and a root one is bound as a root SRV"
            );
        }
        on
    })
}

/// Whether a table's constant buffer in title memory in place is given to the
/// card where it is (on with the port; `VICTORY_PORT_CBV_PLACE=0`: copied as
/// before, and read through the raw view all the same). For an A/B of the
/// copies' part once renderer port 1 has the memory in place.
pub(crate) fn place() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PORT_CBV_PLACE").ok().is_none_or(|v| v.trim() != "0"))
}

/// Since the last line: tables' constant buffers given in place, their bytes;
/// copied as before because not in place, because not on 16 bytes; title
/// slots whose constant buffer view is shown as a raw view.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A table's constant buffer of `size` bytes was given in place.
pub(crate) fn in_place(size: u32) {
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(u64::from(size), Relaxed);
}

/// A table's constant buffer was copied as before: it is not in place, or
/// (`unaligned`) it is but not on 16 bytes.
pub(crate) fn copied(unaligned: bool) {
    STATS[if unaligned { 3 } else { 2 }].fetch_add(1, Relaxed);
}

/// A title slot's constant buffer view got a raw view ([`crate::descriptor::host`]'s
/// `make`).
pub(crate) fn raw_slot() {
    STATS[4].fetch_add(1, Relaxed);
}

/// Whether a constant buffer at host offset `offset` of its copy can be a raw
/// view: on 16 bytes.
pub(crate) fn raw_ok(offset: u64) -> bool {
    offset.is_multiple_of(16)
}

/// For the frame-rate line.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames.max(1e-9)).collect();
    tracing::info!(
        "renderer port 5 (VICTORY_PORT_CBV=1) per frame: {:.0} tables' constant buffers read by the card in place ({:.1} KB not \
         copied, no step at submission); copied as before: {:.0} not in place, {:.0} not on 16 bytes; {:.0} title slots' constant \
         buffers with a raw view",
        s[0],
        s[1] / 1024.0,
        s[2],
        s[3],
        s[4],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_views_need_sixteen_bytes() {
        assert!(raw_ok(0x3500_0010));
        assert!(raw_ok(0x3500_0100));
        assert!(!raw_ok(0x3500_0008));
        assert!(!raw_ok(0x3500_0004));
    }
}
