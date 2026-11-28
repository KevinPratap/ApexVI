//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! Writes into physical pages through another view are seen too: the
//! runtime tells us the views of the pages it wrote itself ([`writing`],
//! xmem's `write_physical` and DirectStorage's page destinations), and a
//! write by the title through any view of a guarded page faults like one
//! at the guarded address (the guard makes every view of the page
//! read-only, [`open`] gives them all back; not a page of more than
//! [`MANY_VIEWS`] views). A
//! system call writing into a guarded block fails (none is known to).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

// 4 KiB pieces of a page, one bit each
pub(crate) const PIECE_BYTES: usize = KERNEL_PAGE;
const PIECES: usize = PAGE / KERNEL_PAGE;
const _: () = assert!(PIECES == 16, "a page's pieces are the bits of a u16");

// refreshes copy the written 4 KiB pieces of a page, not the whole 64 KiB (VICTORY_FINE_PAGES=1)
pub(crate) fn fine_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FINE_PAGES").is_some_and(|v| v == "1"))
}

// pieces written at `last`; every other piece last written at or before `older`
#[derive(Clone, Copy)]
pub(crate) struct Pieces {
    pub(crate) last: u64,
    pub(crate) older: u64,
    pub(crate) mask: u16,
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

#[derive(Default)]
struct Journal {
    /// The pages' notes, in parts with locks of their own (renderer port
    /// #7).
    notes: Notes,
    /// Room for the kernel's answer.
    found: Vec<usize>,
    stats: AskStats,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    /// Reservation answers have both starts and ends in increasing order.
    ordered: bool,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
    // with ask_lean: first pages of ranges the kernel turned down lately, and pre-askings since cleared
    refused: BTreeSet<usize>,
    refused_age: u32,
}

/// Renderer port #7 (Belobug/VIctory-Belobug-AMD 673be0e): the journal's
/// notes in parts, each under a lock of its own. A piece is the pages of
/// `1 << SHARD_SHIFT` (64 MiB of 64 KiB pages); every [`SHARDS`]th piece is
/// one part.
const SHARD_SHIFT: u32 = 10;
/// The parts of the notes: a bit each where a set of parts is named.
const SHARDS: usize = 64;

fn shard_of(page: usize) -> usize {
    (page >> SHARD_SHIFT) % SHARDS
}

/// The parts that hold pages `[first, last)`, a bit each.
fn shards_of(first: usize, last: usize) -> u64 {
    if first >= last {
        return 0;
    }
    let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
    if b - a + 1 >= SHARDS {
        return u64::MAX;
    }
    (a..=b).fold(0, |m, piece| m | 1 << (piece % SHARDS))
}

/// The parts that hold `pages`, a bit each.
fn shards_of_pages(pages: impl IntoIterator<Item = usize>) -> u64 {
    pages
        .into_iter()
        .fold(0, |m, page| m | 1 << shard_of(page))
}

/// The pieces of pages `[first, last)` in page order, each in one part;
/// `None` for a range of more pieces than is worth walking (then each part
/// is looked at once).
fn shard_pieces(first: usize, last: usize) -> Option<Vec<(usize, usize)>> {
    if first >= last {
        return Some(Vec::new());
    }
    let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
    if b - a >= 4 * SHARDS {
        return None;
    }
    Some(
        (a..=b)
            .map(|piece| {
                (
                    first.max(piece << SHARD_SHIFT),
                    last.min((piece + 1) << SHARD_SHIFT),
                )
            })
            .collect(),
    )
}

/// A part of the journal's notes ([`Notes`]).
struct Shard {
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// With [`fine_pages`]: the pieces of each page the last asking found
    /// written.
    pieces: BTreeMap<usize, Pieces>,
}

impl Shard {
    const fn new() -> Shard {
        Shard {
            written: BTreeMap::new(),
            pieces: BTreeMap::new(),
        }
    }

    /// Page `page` was found written by asking `now`, in the 4 KiB pieces
    /// of `mask` (`u16::MAX`: the whole page). The asking that had found it
    /// written before (0: none).
    ///
    /// A page's note only goes up: with the journal held alone `now` is the
    /// newest asking there is, as it always was; noted under the journal
    /// shared (renderer port #7) another asking with a higher number may
    /// have noted the page first, and this one's pieces are older than that
    /// note.
    fn note(&mut self, page: usize, now: u64, mask: u16) -> u64 {
        let before = self.written.get(&page).copied().unwrap_or(0);
        self.written.insert(page, before.max(now));
        if !fine_pages() {
            return before;
        }
        let e = self.pieces.entry(page).or_insert(Pieces {
            last: before,
            older: before,
            mask: u16::MAX,
        });
        if e.last == now {
            e.mask |= mask;
        } else if now > e.last {
            // What was written before stays bounded by the old asking.
            e.older = e.last;
            e.last = now;
            e.mask = mask;
        } else {
            // A lower asking noted after a higher one: both masks' pieces
            // were written after the lower number, so a copy stamped at or
            // above the higher note copies their union, and one stamped
            // below copies the whole page (`older` is below it).
            e.mask |= mask;
        }
        before
    }

    /// Page `page` was written by us at asking `now` (no pieces known: the
    /// whole page). The asking that had found it written before (0: none).
    fn set(&mut self, page: usize, now: u64) -> u64 {
        let before = self.written.get(&page).copied().unwrap_or(0);
        self.written.insert(page, before.max(now));
        before
    }
}

/// The pages' notes, in [`SHARDS`] parts, each under a lock of its own
/// (renderer port #7, from Belobug/VIctory-Belobug-AMD 673be0e). Only
/// reached through [`JOURNAL`]: held alone, its holder changes them with no
/// part's lock; held shared, a reader reads a part at a time, and who notes
/// or takes a number that counts holds the parts it touches
/// ([`Notes::hold`]).
struct Notes([RwLock<Shard>; SHARDS]);

impl Notes {
    const fn new() -> Notes {
        Notes([const { RwLock::new(Shard::new()) }; SHARDS])
    }

    /// The part of `page`, with the journal held alone.
    fn shard_mut(&mut self, page: usize) -> &mut Shard {
        self.0[shard_of(page)]
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// A part to read, the journal held shared or alone.
    fn read(&self, shard: usize) -> RwLockReadGuard<'_, Shard> {
        match self.0[shard].try_read() {
            Ok(s) => s,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                self.0[shard].read().unwrap_or_else(|e| e.into_inner())
            }
        }
    }

    /// See [`Shard::note`]; the journal held alone.
    fn note(&mut self, page: usize, now: u64, mask: u16) -> u64 {
        self.shard_mut(page).note(page, now, mask)
    }

    /// See [`Shard::set`]; the journal held alone.
    fn set(&mut self, page: usize, now: u64) -> u64 {
        self.shard_mut(page).set(page, now)
    }

    /// The notes of pages `[first, last)` in page order. A part at a time.
    fn range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        match shard_pieces(first, last) {
            Some(pieces) => {
                for (from, to) in pieces {
                    let s = self.read(shard_of(from));
                    out.extend(s.written.range(from..to).map(|(&p, &w)| (p, w)));
                }
            }
            None => {
                for shard in 0..SHARDS {
                    out.extend(
                        self.read(shard)
                            .written
                            .range(first..last)
                            .map(|(&p, &w)| (p, w)),
                    );
                }
                out.sort_unstable();
            }
        }
        out
    }

    /// The pieces noted for the pages of `[first, last)` in page order. A
    /// part at a time.
    fn pieces(&self, first: usize, last: usize) -> Vec<(usize, Pieces)> {
        let mut out = Vec::new();
        match shard_pieces(first, last) {
            Some(pieces) => {
                for (from, to) in pieces {
                    let s = self.read(shard_of(from));
                    out.extend(s.pieces.range(from..to).map(|(&p, &v)| (p, v)));
                }
            }
            None => {
                for shard in 0..SHARDS {
                    out.extend(
                        self.read(shard)
                            .pieces
                            .range(first..last)
                            .map(|(&p, &v)| (p, v)),
                    );
                }
                out.sort_unstable_by_key(|&(p, _)| p);
            }
        }
        out
    }

    /// The parts `shards` (a bit each), held until dropped: for writing
    /// (`write`) or reading. Taken in order: whoever waits for a part holds
    /// only lower ones, so no two holders wait for each other.
    fn hold(&self, shards: u64, write: bool) -> HeldParts<'_> {
        let mut held = HeldParts {
            shards,
            read: Vec::new(),
            write: Vec::new(),
        };
        let mut m = shards;
        while m != 0 {
            let shard = m.trailing_zeros() as usize;
            m &= m - 1;
            let lock = &self.0[shard];
            if write {
                let guard = match lock.try_write() {
                    Ok(g) => g,
                    Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        let began = std::time::Instant::now();
                        let g = lock.write().unwrap_or_else(|e| e.into_inner());
                        if port_journal() {
                            port7_waited(P7_PART_WAITS, began);
                        }
                        g
                    }
                };
                held.write.push(guard);
            } else {
                held.read.push(self.read(shard));
            }
        }
        held
    }
}

impl Default for Notes {
    fn default() -> Notes {
        Notes::new()
    }
}

/// Parts of [`Notes`] held ([`Notes::hold`]).
struct HeldParts<'a> {
    shards: u64,
    read: Vec<RwLockReadGuard<'a, Shard>>,
    write: Vec<RwLockWriteGuard<'a, Shard>>,
}

impl HeldParts<'_> {
    /// The place among those held of the part of `page`.
    fn place(&self, page: usize) -> usize {
        let shard = shard_of(page);
        assert!(
            self.shards >> shard & 1 != 0,
            "page {page:#x}: its part is not held"
        );
        (self.shards & ((1u64 << shard) - 1)).count_ones() as usize
    }

    fn shard(&self, page: usize) -> &Shard {
        let at = self.place(page);
        if self.write.is_empty() {
            &self.read[at]
        } else {
            &self.write[at]
        }
    }

    /// See [`Shard::note`]; held for writing.
    fn note(&mut self, page: usize, now: u64, mask: u16) -> u64 {
        let at = self.place(page);
        self.write[at].note(page, now, mask)
    }

    /// The notes of pages `[first, last)` in page order; their parts held.
    fn range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        match shard_pieces(first, last) {
            Some(pieces) => {
                for (from, to) in pieces {
                    out.extend(
                        self.shard(from)
                            .written
                            .range(from..to)
                            .map(|(&p, &w)| (p, w)),
                    );
                }
            }
            None => {
                if self.write.is_empty() {
                    for s in &self.read {
                        out.extend(s.written.range(first..last).map(|(&p, &w)| (p, w)));
                    }
                } else {
                    for s in &self.write {
                        out.extend(s.written.range(first..last).map(|(&p, &w)| (p, w)));
                    }
                }
                out.sort_unstable();
            }
        }
        out
    }
}

/// Numbers the askings; 0 is "never". A fresh number is taken holding the
/// parts it notes or answers for (renderer port #7), so the notes of a
/// lower number are in before a reader of a higher one looks.
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// Renderer port #7's counts since the last line: takings of the journal
/// alone; of those, waits and nanoseconds; waits for it shared and
/// nanoseconds; answers noted shared; waits for a notes' part and
/// nanoseconds.
static PORT7: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];
const P7_ALONE: usize = 0;
const P7_ALONE_WAITS: usize = 1;
const P7_READ_WAITS: usize = 3;
const P7_SHARED_NOTES: usize = 5;
const P7_PART_WAITS: usize = 6;

fn port7_count(what: usize, n: u64) {
    PORT7[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// A wait of kind `what` (a count, its nanoseconds next to it) that began
/// then.
fn port7_waited(what: usize, began: std::time::Instant) {
    port7_count(what, 1);
    port7_count(what + 1, began.elapsed().as_nanos() as u64);
}

/// With [`port_journal`]: per frame, the journal's takings alone and waits
/// for it, the answers noted shared and waits for a notes' part.
pub(crate) fn port_journal_line(frames: f64) {
    if !port_journal() {
        return;
    }
    let c: [u64; 8] = std::array::from_fn(|i| {
        PORT7[i].swap(0, std::sync::atomic::Ordering::Relaxed)
    });
    let per = |i: usize| c[i] as f64 / frames;
    let ms = |i: usize| c[i] as f64 / 1e6 / frames;
    tracing::info!(
        "renderer port #7 (VICTORY_PORT_JOURNAL=1), per frame: the journal taken alone {:.1} times, waited for {:.1} times \
         ({:.2} ms); waited for it shared {:.1} times ({:.2} ms); {:.1} answers noted shared; waited for a notes' part {:.1} \
         times ({:.2} ms)",
        per(P7_ALONE),
        per(P7_ALONE_WAITS),
        ms(P7_ALONE_WAITS + 1),
        per(P7_READ_WAITS),
        ms(P7_READ_WAITS + 1),
        per(P7_SHARED_NOTES),
        per(P7_PART_WAITS),
        ms(P7_PART_WAITS + 1),
    );
}

// a submission's pre-asking leaves out view memory and ranges the kernel turned down lately (VICTORY_ASK_LEAN=1)
pub(crate) fn ask_lean() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_LEAN").is_some_and(|v| v == "1"))
}

// pre-askings between clearings of the turned-down ranges
const REFUSED_AGE: u32 = 512;

// ranges left out of pre-askings since the frame line: guarded views, turned down lately
pub(crate) static LEAN_SKIPPED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

// the ranges worth a pre-asking: a skipped one is asked by `writes` at its refresh, as before
fn lean_ranges(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    use std::sync::atomic::Ordering::Relaxed;
    let refused: Vec<bool> = {
        let mut j = journal_mut();
        j.refused_age += 1;
        if j.refused_age >= REFUSED_AGE {
            j.refused_age = 0;
            j.refused.clear();
        }
        ranges.iter().map(|r| j.refused.contains(&(r.0 / PAGE))).collect()
    };
    let mut out = Vec::with_capacity(ranges.len());
    for (&(start, end), refused) in ranges.iter().zip(refused) {
        if start >= end {
            continue;
        }
        if refused {
            LEAN_SKIPPED[1].fetch_add(1, Relaxed);
        } else if known_view(start) {
            LEAN_SKIPPED[0].fetch_add(1, Relaxed);
        } else {
            out.push((start, end));
        }
    }
    out
}

// notes `page` written at `now` in the pieces of `mask`
fn note(j: &mut Journal, page: usize, now: u64, mask: u16) {
    j.notes.note(page, now, mask);
}

// notes the kernel's answer (4 KiB page addresses, in order) at `now`, a page at a time
fn note_found(j: &mut Journal, count: usize, now: u64) {
    let found = &j.found;
    let notes = &mut j.notes;
    let mut k = 0;
    while k < count {
        let page = found[k] / PAGE;
        let mut mask = 0u16;
        while k < count && found[k] / PAGE == page {
            mask |= 1 << ((found[k] % PAGE) / KERNEL_PAGE);
            k += 1;
        }
        notes.note(page, now, mask);
    }
}

// the bits of the pieces of `page` that `[from, to)` touches
fn piece_mask(page: usize, from: usize, to: usize) -> u16 {
    let (a, b) = (from.max(page * PAGE), to.min((page + 1) * PAGE));
    if a >= b {
        return 0;
    }
    let (first, last) = ((a - page * PAGE) / KERNEL_PAGE, (b - page * PAGE).div_ceil(KERNEL_PAGE));
    ((((1u32 << last) - 1) & !((1u32 << first) - 1)) & 0xffff) as u16
}

/// The pieces noted for the pages of `[start, end)` (whole pages), in page
/// order; empty without [`fine_pages`].
pub(crate) fn pieces(start: usize, end: usize) -> Vec<(usize, Pieces)> {
    if !fine_pages() {
        return Vec::new();
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    journal().notes.pieces(first, last)
}

// the pieces of a page a copy stamped `since` lacks, given the page's last write and its noted pieces
pub(crate) fn pieces_needed(since: u64, write: u64, noted: Option<Pieces>) -> u16 {
    match noted {
        Some(n) if since != 0 && n.last == write && n.older <= since => n.mask,
        _ => u16::MAX,
    }
}

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer or to move the standing asking: the
/// notes' parts are the locks that make the answers meet
/// ([`Notes::hold`]).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    notes: Notes::new(),
    found: Vec::new(),
    stats: AskStats { calls: [0; 7], pages: [0; 7] },
    ahead: Vec::new(),
    ordered: false,
    ahead_asked: 0,
    kept: false,
    refused: BTreeSet::new(),
    refused_age: 0,
});

/// The journal, held shared: what its notes say and what the standing
/// asking is.
fn journal() -> RwLockReadGuard<'static, Journal> {
    let port = port_journal();
    match JOURNAL.try_read() {
        Ok(j) => j,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let began = std::time::Instant::now();
            let j = JOURNAL.read().unwrap_or_else(|e| e.into_inner());
            if port {
                port7_waited(P7_READ_WAITS, began);
            }
            j
        }
    }
}

/// The journal, held alone: changes the standing asking, or notes an answer
/// with no part's lock (no shared holder can be looking then).
fn journal_mut() -> RwLockWriteGuard<'static, Journal> {
    let port = port_journal();
    if port {
        port7_count(P7_ALONE, 1);
    }
    match JOURNAL.try_write() {
        Ok(j) => j,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let began = std::time::Instant::now();
            let j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
            if port {
                port7_waited(P7_ALONE_WAITS, began);
            }
            j
        }
    }
}

/// Count actual kernel crossings, including failures. The older timing also
/// includes answers from view guards, which never enter GetWriteWatch.
#[derive(Clone, Copy)]
enum Caller {
    Once,
    Ahead,
    Run,
    Other,
    Texture,
    Merge,
    Buffer,
}

/// Who asks through [`writes`] on this thread ([`asking_for`]), for
/// `VICTORY_WATCH_STATS`: the askings outside a submission's one asking
/// were all "other".
#[derive(Clone, Copy)]
pub(crate) enum Asker {
    /// A staged texture's refresh (`crate::texture`).
    Texture,
    /// Title bytes put in beside flights' writes (`Shadow::merge_under_writes`).
    Merge,
    /// A buffer copy's refresh where no shader writes (`Shadow::update_free`).
    Buffer,
}

thread_local! {
    static ASKER: std::cell::Cell<Option<Asker>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with its [`writes`] askings counted as `who`'s.
pub(crate) fn asking_for<R>(who: Asker, f: impl FnOnce() -> R) -> R {
    let before = ASKER.replace(Some(who));
    let r = f();
    ASKER.set(before);
    r
}

fn asker() -> Caller {
    match ASKER.get() {
        Some(Asker::Texture) => Caller::Texture,
        Some(Asker::Merge) => Caller::Merge,
        Some(Asker::Buffer) => Caller::Buffer,
        None => Caller::Other,
    }
}

#[derive(Default)]
struct AskStats {
    calls: [u64; 7],
    pages: [u64; 7],
}

fn count_asks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_STATS").is_some_and(|v| v == "1"))
}

/// Opt-in (`VICTORY_WATCH_RESERVATION=1`; off by default): without it a
/// submission uses the distance-based runs, recursive splits and remaining
/// single ranges.
fn by_reservation() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_RESERVATION").is_some_and(|v| v == "1"))
}

/// Taken on the one-second frame clock, under the same lock as the calls
/// so the page and call counts cover exactly the same requests.
pub(crate) fn asks_per_frame(frames: f64) -> String {
    if !count_asks() {
        return String::new();
    }
    let stats = {
        let mut j = journal_mut();
        std::mem::take(&mut j.stats)
    };
    let pages = stats.pages.iter().sum::<u64>() as f64 / frames;
    let calls = stats.calls.iter().sum::<u64>() as f64 / frames;
    let [once, ahead, run, other, texture, merge, buffer] = stats.calls.map(|n| n as f64 / frames);
    let [once_pages, ahead_pages, run_pages, other_pages, texture_pages, merge_pages, buffer_pages] =
        stats.pages.map(|n| n as f64 / frames);
    format!(
        ", GetWriteWatch/frame {calls:.1} calls covering {pages:.1} 4 KiB pages ({:.0} bytes), \
         calls/pages by caller (ask_once {once:.1}/{once_pages:.1}, ask_ahead {ahead:.1}/{ahead_pages:.1}, \
         ask_run splits {run:.1}/{run_pages:.1}, texture refreshes {texture:.1}/{texture_pages:.1}, \
         merges beside flights {merge:.1}/{merge_pages:.1}, buffer refreshes {buffer:.1}/{buffer_pages:.1}, \
         other {other:.1}/{other_pages:.1})",
        pages * KERNEL_PAGE as f64
    )
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    // With `journal_split`: its pages held while it asks ([`Held`]).
    let _held = Held::hold_if_split(|| sorted_pages(ranges));
    ask_ahead_held(ranges);
}

/// [`ask_ahead`], the caller holding its pages if it must.
fn ask_ahead_held(ranges: &[(usize, usize)]) {
    let pieces = sorted_pages(ranges);
    if pieces.len() < 2 {
        return;
    }
    let mut j = journal_mut();
    if !j.kept {
        ask_nearby(&mut j, &pieces);
    }
}

fn sorted_pages(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut pieces: Vec<_> = ranges
        .iter()
        .filter(|r| r.0 < r.1)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    pieces.sort_unstable();
    pieces
}

fn ask_nearby(j: &mut Journal, pieces: &[(usize, usize)]) {
    // View memory the guards hold is left to `writes`, which answers it
    // from the guards ([`known_view`]): the kernel's write watch can only
    // fail there. Asked here with the others, a run holding such a range
    // failed, was asked again by halves down to single ranges, failing
    // each time, and the range then went to `writes` all the same (after
    // triippywhale d0581a55). `VICTORY_VIEW_ASK=1` asks as before.
    let mut pieces = pieces.to_vec();
    #[cfg(feature = "diagnostics")]
    let all = pieces.len();
    pieces.retain(|&(first, _)| !known_view(first * PAGE));
    #[cfg(feature = "diagnostics")]
    AHEAD_VIEWS.fetch_add((all - pieces.len()) as u64, std::sync::atomic::Ordering::Relaxed);
    let pieces = &pieces[..];
    j.ahead_asked = next_asking();
    j.ahead.clear();
    j.ordered = false;
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(j, &pieces[i..k], Caller::Ahead);
        i = k;
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// Since the last frame line: ranges of view memory the guards hold that a
/// submission's askings ahead ([`ask_ahead`], [`ask_once`]) left out. Each
/// was a kernel asking that failed, or several, before.
#[cfg(feature = "diagnostics")]
pub(crate) static AHEAD_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    // Renderer port #7: nothing to change is seen shared.
    if port_journal() {
        let j = journal();
        if j.kept || j.ahead.is_empty() {
            return;
        }
    }
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; on by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    ABSENT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if !once() {
        return;
    }
    // A re-ask after a flight settled retires the old answer immediately.
    // Other refresh threads can ask for its writes while we sort the pieces.
    ask_once_end();
    let lean = ask_lean().then(|| lean_ranges(ranges));
    let ranges = lean.as_deref().unwrap_or(ranges);
    // With `journal_split`: every page it may ask about held until its
    // answers are noted ([`Held`]).
    let _held = Held::hold_if_split(|| ranges.iter().map(|&(a, b)| (a / PAGE, b.div_ceil(PAGE))).collect());
    if by_reservation() {
        let pieces = sorted_pages(ranges);
        let mut j = journal_mut();
        ask_reservations(&mut j, &pieces);
        return;
    }
    ask_ahead_held(ranges);
    let mut j = journal_mut();
    ask_remaining(&mut j, ranges);
}

fn ask_remaining(j: &mut Journal, ranges: &[(usize, usize)]) {
    j.ordered = false;
    if j.ahead.is_empty() {
        // `ask_ahead` asked nothing (fewer than two ranges).
        j.ahead_asked = next_asking();
    }
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        // View memory the guards hold is not asked about: the asking can
        // only fail there, one failed kernel call for each such copy at
        // every submission, and `writes` answers it from the guards
        // (after triippywhale cc368c7c).
        if known_view(start) {
            #[cfg(feature = "diagnostics")]
            AHEAD_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
            if ask_kernel(j, first, last, Caller::Once) {
                j.ahead.push((first, last));
            } else if ask_lean() {
                j.refused.insert(first);
            }
        }
    }
    j.kept = !j.ahead.is_empty();
}

/// The profile put 51 of 245 busy samples in GetWriteWatch. Seven were
/// below a recursive split after a combined asking failed. Query the
/// allocation boundary once for its sorted pieces, including reserved
/// holes. A mapped view is left to the existing guard path.
fn reservation(first: usize) -> Option<(usize, bool)> {
    use windows_sys::Win32::System::Memory::{
        MemoryRegionInfo, QueryVirtualMemoryInformation, WIN32_MEMORY_REGION_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut info = WIN32_MEMORY_REGION_INFORMATION::default();
    // SAFETY: the query takes an address as input and fills our structure.
    let ok = unsafe {
        QueryVirtualMemoryInformation(
            GetCurrentProcess(), (first * PAGE) as *const _, MemoryRegionInfo,
            (&raw mut info).cast(), size_of_val(&info), std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return None;
    }
    let end = (info.AllocationBase as usize).checked_add(info.RegionSize)? / PAGE;
    // SAFETY: the successful query filled the flags; bit zero is Private.
    Some((end, unsafe { info.Anonymous.Flags } & 1 != 0))
}

/// Beyond the old eight MiB gap, join only substantial neighbours. Two
/// tiny copies far apart shouldn't walk a GiB of page tables.
fn can_join(first: usize, last: usize, (start, end): (usize, usize)) -> bool {
    last.max(end) - first <= AHEAD_MAX
        && start.saturating_sub(last) <= AHEAD_GAP.max((last - first).min(end - start))
}

/// Only a successful read-and-reset supplies an answer. Remember every
/// returned page, even in a gap, but reuse the answer only on requested
/// pieces. An unrelated refresh in the gap still asks for later writes.
/// Every submission starts a fresh asking, including after a flight settles.
fn ask_reservations(j: &mut Journal, mut pieces: &[(usize, usize)]) {
    j.ahead_asked = next_asking();
    j.ahead.clear();
    j.ordered = true;
    // Even an all-view submission has finished its ahead pass. The guards
    // still check every refresh; its flushes need no speculative kernel calls.
    j.kept = !pieces.is_empty();
    let mut allocation = None;
    while let Some(&(first, end)) = pieces.first() {
        if allocation.is_none_or(|(limit, _)| first >= limit) {
            // An isolated piece already takes just one call. Spend a
            // query on its boundary only to join neighbours or avoid a
            // failed asking on a view. No boundary outlives this pass.
            let neighbour = pieces.get(1).is_some_and(|&next| can_join(first, end, next));
            allocation = if neighbour || known_view(first * PAGE) { reservation(first) } else { None };
        }
        let (limit, private) = allocation.unwrap_or((end, true));
        let mut last = end;
        let mut n = 1;
        while let Some(&next) = pieces.get(n) {
            if last > limit || next.1 > limit || !can_join(first, last, next) {
                break;
            }
            last = last.max(next.1);
            n += 1;
        }
        if (private || force_view_ask()) && ask_kernel(j, first, last, Caller::Once) {
            keep_requested(&mut j.ahead, &pieces[..n]);
        }
        // Failed or raced with a remap: nothing was cached for this group.
        // Its individual refreshes still go through read_writes.
        pieces = &pieces[n..];
    }
}

/// Starts arrive in order. Keep ends in order too, so thousands of copies
/// can look up their answers without walking every earlier piece. Touching
/// requests can share an entry only when this call covered them both.
fn keep_requested(ahead: &mut Vec<(usize, usize)>, pieces: &[(usize, usize)]) {
    let mut same_call = false;
    for &(start, end) in pieces {
        if let Some((_, last)) = ahead.last_mut() {
            if end <= *last {
                continue;
            }
            if same_call && start <= *last {
                *last = end;
                continue;
            }
        }
        ahead.push((start, end));
        same_call = true;
    }
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    // Renderer port #7: none standing is seen shared.
    if port_journal() && !journal().kept {
        return;
    }
    let mut j = journal_mut();
    if j.kept {
        j.kept = false;
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    // Renderer port #7: with no asking standing there is nothing to note,
    // which is seen shared. (Standing, its number moves: alone, as before.)
    if port_journal() && (len == 0 || !journal().kept) {
        return;
    }
    let mut j = journal_mut();
    if !j.kept || j.ahead.is_empty() || len == 0 {
        return;
    }
    let now = next_asking();
    // The asking that stands moves with it: `writes` gives it as "now", and
    // a page noted written after "now" stays stale for every copy that
    // takes it (copied at `now`, written at `now + 1`): copied again at
    // every refresh, and a reason to settle flights
    // (fxceless/victory-fork#410).
    j.ahead_asked = now;
    let end = at.saturating_add(len);
    for page in at / PAGE..end.div_ceil(PAGE) {
        note(&mut j, page, now, piece_mask(page, at, end));
    }
}

/// We wrote the 64 KiB page numbered `page` of title memory through a
/// view of our own (`crate::inplace::write_own`): no guard was opened and
/// no kernel write-watch bit set, so the journal is told here. The page,
/// and the same physical page at its other title addresses (`others`,
/// page numbers), count as written at a new asking, which every host copy
/// that holds them takes at its next refresh. Returns the asking that had
/// last found `page` written (0: never) and the new one, for the copy
/// that wrote to note itself current.
pub(crate) fn wrote_own(page: usize, others: &[usize]) -> (u64, u64) {
    let mut j = journal_mut();
    let now = next_asking();
    // As in [`wrote`]: an asking that stands for a submission, or for a
    // flush, moves with it, or a copy taking the page at the standing
    // asking would find it written "later" at every refresh.
    if j.kept || !j.ahead.is_empty() {
        j.ahead_asked = now;
    }
    let before = j.notes.set(page, now);
    for &other in others {
        if other != page {
            j.notes.set(other, now);
        }
    }
    (before, now)
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)], caller: Caller) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, first, last, caller) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a, Caller::Run);
    ask_run(j, b, Caller::Run);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
fn ask_kernel(j: &mut Journal, first: usize, last: usize, caller: Caller) -> bool {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let Some(count) = kernel_pages(j, first, last, caller) else {
        return false;
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let now = j.ahead_asked;
    note_found(j, count, now);
    true
}

/// A single read and reset. Even if every 4 KiB page was written the
/// answer fits, and a concurrent store cannot fall between a read and a
/// separate reset.
fn kernel_pages(j: &mut Journal, first: usize, last: usize, caller: Caller) -> Option<usize> {
    if count_asks() {
        let count = (last - first) * PAGE / KERNEL_PAGE;
        j.stats.calls[caller as usize] += 1;
        j.stats.pages[caller as usize] += count as u64;
    }
    kernel_into(&mut j.found, first, last)
}

/// [`kernel_pages`] into `found`, with nothing noted or counted.
fn kernel_into(found: &mut Vec<usize>, first: usize, last: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    found.resize(count.max(found.len()), 0);
    let mut granularity = 0;
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    (!failed).then_some(count)
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    cached(&journal(), first, last)
}

fn cached(j: &Journal, first: usize, last: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let covered = if j.ordered {
        let i = j.ahead.partition_point(|&(_, end)| end < last);
        j.ahead.get(i).is_some_and(|&(start, _)| start <= first)
    } else {
        j.ahead.iter().any(|&(a, b)| a <= first && last <= b)
    };
    // (The standing number changes only with the journal held alone, so its
    // notes are all in: a part at a time will do.)
    covered.then(|| (j.ahead_asked, j.notes.range(first, last)))
}

/// Whether [`writes`] holds the journal only to look up and to note, and not
/// across its kernel asking and the guards' (`VICTORY_JOURNAL_SPLIT=1`; off
/// by default). Run batch34: with refreshes on several threads, 6.2 % of
/// the submitting thread and 12.8 % of the wide threads waited for the
/// journal inside `writes`, which held it across `GetWriteWatch` and
/// `guard`. After the 7900XTX fork (avatarmanz), which asks with the range
/// held ([`Held`]) instead.
///
/// What the journal's one lock gave, and how it is kept without it: an
/// asking resets the kernel's written bits of its pages, and until it has
/// noted what it found, another asking of those pages would find neither
/// the bits nor the notes. So every asking that resets bits (`writes`, and
/// the submission's pre-askings `ask_ahead`, `ask_once`) holds its pages in
/// [`Held`] from before it looks at the journal until its answer is noted,
/// and askings of overlapping pages take turns. Askings of other pages go
/// on beside it. Numbers are taken holding the notes' parts the asking
/// notes or answers for (renderer port #7, [`ASKED`]), so they grow in the
/// order answers are noted per part, and a page's note never goes back to
/// an older one. The lock order is [`Held`], then the journal (shared) and
/// the notes' parts (ascending), never one of those while waiting for
/// [`Held`]; the journal is never held while the guards are asked here.
fn journal_split() -> bool {
    #[cfg(test)]
    {
        SPLIT_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_JOURNAL_SPLIT").is_some_and(|v| v == "1"))
    }
}

/// Renderer port #7's switch (`VICTORY_PORT_JOURNAL=1`; off by default),
/// from Belobug/VIctory-Belobug-AMD 673be0e: with it the answers of
/// [`writes_split`] are noted holding the journal shared and the notes'
/// parts for writing, and the notes of other pages are read beside them;
/// without it they are noted with the journal held alone, as before. The
/// parts exist either way, and a fresh number is taken holding the parts
/// it answers for, so a run that mixes both is safe.
fn port_journal() -> bool {
    #[cfg(test)]
    {
        PORT_JOURNAL_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_JOURNAL").is_some_and(|v| v == "1"))
    }
}

#[cfg(test)]
thread_local! {
    /// [`journal_split`], for what this thread asks.
    static SPLIT_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// [`port_journal`], for what this thread asks.
    static PORT_JOURNAL_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// A pause in [`writes_split`] between the kernel's answer and its note
    /// (the window [`Held`] closes), to make a test's askings meet there.
    static PAUSE_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`journal_split`]: the page ranges being asked about, and a turn for
/// askings that overlap one of them.
static ASKING: (Mutex<Vec<(usize, usize)>>, std::sync::Condvar) = (Mutex::new(Vec::new()), std::sync::Condvar::new());

/// Page ranges held in [`ASKING`] until dropped.
struct Held(Vec<(usize, usize)>);

impl Held {
    /// Waits until none of `ranges` (pages, `[first, last)`) overlaps a
    /// range held by another asking, then holds them all at once.
    fn hold(ranges: Vec<(usize, usize)>) -> Held {
        let ranges: Vec<(usize, usize)> = ranges.into_iter().filter(|r| r.0 < r.1).collect();
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        while held.iter().any(|h| ranges.iter().any(|r| r.0 < h.1 && h.0 < r.1)) {
            held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
        }
        held.extend(ranges.iter().copied());
        Held(ranges)
    }

    /// [`Held::hold`] when [`journal_split`] is on; nothing held otherwise.
    fn hold_if_split(ranges: impl FnOnce() -> Vec<(usize, usize)>) -> Option<Held> {
        journal_split().then(|| Held::hold(ranges()))
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        for r in &self.0 {
            if let Some(i) = held.iter().position(|h| h == r) {
                held.swap_remove(i);
            }
        }
        drop(held);
        ASKING.1.notify_all();
    }
}

thread_local! {
    /// [`writes_split`]: the kernel's answer, this thread's.
    static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`writes`] with [`journal_split`]: the same answer, the journal held
/// only to look up and to note.
fn writes_split(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if let Some(answer) = cached(&journal(), first, last) {
        return Some(answer);
    }
    // Asked, and the answer noted, with the pages held: no other asking of
    // any of them in between.
    let _held = Held::hold(vec![(first, last)]);
    // A pre-asking may have covered them while this one waited.
    if let Some(answer) = cached(&journal(), first, last) {
        return Some(answer);
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let known_view = (guarded || views_skip()) && known_view(first * PAGE);
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        let asked = (!known_view).then(|| (last - first) * PAGE / KERNEL_PAGE);
        let answer = if known_view { None } else { kernel_into(&mut found, first, last) };
        #[cfg(test)]
        if PAUSE_IN_TEST.get() {
            std::thread::sleep(std::time::Duration::from_micros(300));
        }
        let failed = answer.is_none();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            if known_view {
                crate::copystat::C::WatchKnownView
            } else {
                crate::copystat::C::WatchFailed
            },
            failed as u64,
        );
        #[cfg(feature = "diagnostics")]
        if failed && !known_view && guarded {
            failed_asking(first * PAGE, last * PAGE);
        }
        let guarded = if failed {
            if !guarded {
                if let Some(pages) = asked {
                    let mut j = journal_mut();
                    count_ask(&mut j, pages);
                }
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let written = guard(first * PAGE, last * PAGE);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
            written?
        } else {
            Vec::new()
        };
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
        }
        if let Some(pages) = asked {
            let mut j = journal_mut();
            count_ask(&mut j, pages);
        }
        let count = answer.unwrap_or(0);
        if port_journal() {
            // Renderer port #7: the journal shared, the range's and the
            // guards' parts held for writing. The range is held too: no
            // other asking notes any of it meanwhile.
            let j = journal();
            let mut held = j
                .notes
                .hold(shards_of(first, last) | shards_of_pages(guarded.iter().copied()), true);
            let now = next_asking();
            note_pages_held(&mut held, &found[..count], now);
            // guarded blocks are known by the 64 KiB only
            for page in guarded {
                held.note(page, now, u16::MAX);
            }
            port7_count(P7_SHARED_NOTES, 1);
            Some((now, held.range(first, last)))
        } else {
            let mut j = journal_mut();
            let now = next_asking();
            note_pages(&mut j, &found[..count], now);
            // guarded blocks are known by the 64 KiB only
            for page in guarded {
                note(&mut j, page, now, u16::MAX);
            }
            Some((now, j.notes.range(first, last)))
        }
    })
}

/// [`kernel_pages`]'s count of an asking of `pages` 4 KiB pages.
fn count_ask(j: &mut Journal, pages: usize) {
    if count_asks() {
        let caller = asker();
        j.stats.calls[caller as usize] += 1;
        j.stats.pages[caller as usize] += pages as u64;
    }
}

/// Notes the kernel's answer `found` (4 KiB page addresses, in order) at
/// `now`, a page at a time (as [`note_found`]).
fn note_pages(j: &mut Journal, found: &[usize], now: u64) {
    let notes = &mut j.notes;
    let mut k = 0;
    while k < found.len() {
        let page = found[k] / PAGE;
        let mut mask = 0u16;
        while k < found.len() && found[k] / PAGE == page {
            mask |= 1 << ((found[k] % PAGE) / KERNEL_PAGE);
            k += 1;
        }
        notes.note(page, now, mask);
    }
}

/// [`note_pages`] into the parts held for writing (renderer port #7).
fn note_pages_held(held: &mut HeldParts, found: &[usize], now: u64) {
    let mut k = 0;
    while k < found.len() {
        let page = found[k] / PAGE;
        let mut mask = 0u16;
        while k < found.len() && found[k] / PAGE == page {
            mask |= 1 << ((found[k] % PAGE) / KERNEL_PAGE);
            k += 1;
        }
        held.note(page, now, mask);
    }
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    if journal_split() {
        return writes_split(start, end, guarded);
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut j = journal_mut();
    // Asked ahead with the submission's other ranges: the journal has it.
    if let Some(answer) = cached(&j, first, last) {
        return Some(answer);
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // View memory the guards already hold cannot be write-watched: the
    // kernel asking would only fail. Copies of it are flushed many times a
    // frame, each time paying that failed call before the guards answer.
    // Unguarded too with `VICTORY_WATCH_VIEWS_SKIP=1`: a texture's refresh
    // asks unguarded first, and for one in view memory that asking can only
    // fail (run batch9: 200 failed askings a frame, all texture refreshes)
    // before its guarded one; an unguarded asking that fails says `None`,
    // which is what it says here without the kernel call.
    let known_view = (guarded || views_skip()) && known_view(first * PAGE);
    let answer = if known_view { None } else { kernel_pages(&mut j, first, last, asker()) };
    let failed = answer.is_none();
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        if known_view {
            crate::copystat::C::WatchKnownView
        } else {
            crate::copystat::C::WatchFailed
        },
        failed as u64,
    );
    #[cfg(feature = "diagnostics")]
    if failed && !known_view && guarded {
        failed_asking(first * PAGE, last * PAGE);
    }
    let guarded = if failed {
        if !guarded {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let guarding = std::time::Instant::now();
        let written = guard(first * PAGE, last * PAGE);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
        written?
    } else {
        Vec::new()
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let now = next_asking();
    note_found(&mut j, answer.unwrap_or(0), now);
    // guarded blocks are known by the 64 KiB only
    for page in guarded {
        note(&mut j, page, now, u16::MAX);
    }
    Some((now, j.notes.range(first, last)))
}

/// Diagnostics: one in 2,048 of the askings the kernel's write watch
/// refused for memory the guards did not know (some 200 a frame in the
/// first rooms, each followed by a question to Windows about the memory):
/// what the memory is and what the guards hold of its first block.
#[cfg(feature = "diagnostics")]
fn failed_asking(start: usize, end: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if !N.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(2048) {
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(start as *const _, &mut info, size_of_val(&info)) };
    let (protected, clean, absent, viewed, aliased) = {
        let g = guards();
        let b = start / BLOCK;
        (g.protected.contains(&b), g.clean.contains(&b), g.absent.contains(&b), g.views.contains(&b), g.aliased.contains(&b))
    };
    tracing::info!(
        "a failed write-watch asking (one in 2048): {start:#x}+{:#x}; Windows says (answered {n}): base {:#x} region {:#x} state {:#x} type {:#x} protect {:#x} allocation protect {:#x}; \
         the guards of its first block: protected {protected} clean {clean} absent {absent} viewed {viewed} aliased {aliased}; is a view: {}",
        end - start,
        info.BaseAddress as usize,
        info.RegionSize,
        info.State,
        info.Type,
        info.Protect,
        info.AllocationProtect,
        is_view(start, end)
    );
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (page, write) in pages {
            if seen.get(&page).is_some_and(|&last| last >= write) {
                continue;
            }
            let (start, end) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
            if start >= end {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            match ranges.last_mut() {
                Some((_, last)) if *last == start => *last = end,
                _ => ranges.push((start, end)),
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the block holding `start` is view memory the guards already
/// hold (read-only by our hand, or noted absent): asking the kernel's write
/// watch about it can only fail. `VICTORY_VIEW_ASK=1` (or
/// `VICTORY_GUARD_ASK=1`) asks the kernel anyway, as before.
fn known_view(start: usize) -> bool {
    if force_view_ask() {
        return false;
    }
    let first = start / BLOCK;
    if view_memo() && VIEW_MEMO.with(|m| m.borrow_mut().holds(first)) {
        return true;
    }
    let g = guards();
    let view = g.protected.contains(&first) || ((seen_views() || view_known()) && g.views.contains(&first));
    if view && view_memo() {
        VIEW_MEMO.with(|m| m.borrow_mut().keep(first));
    }
    view || g.absent.contains(&first)
}

/// Whether [`writes`] skips the kernel for view memory the guards hold also
/// when it is asked unguarded (`VICTORY_WATCH_VIEWS_SKIP=1`; off by default).
fn views_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_VIEWS_SKIP").is_some_and(|v| v == "1"))
}

/// Whether [`known_view`] remembers, on each thread, the blocks it found to
/// be view memory until the runtime maps or unmaps title memory
/// (`VICTORY_VIEW_MEMO=1`; off by default).
///
/// Why: in the s2-prep-1 profile the submitting thread waited 6.4 ms a
/// frame for the guards' lock in [`known_view`] alone, asking about the
/// same blocks at every submission. A block stays view memory until
/// [`title_memory_remapped`]; blocks noted absent are not remembered (an
/// ordinary commit fills them with no word to us).
fn view_memo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_MEMO").is_some_and(|v| v == "1"))
}

/// Mappings and unmappings of title memory so far: [`ViewMemo`] forgets
/// what it held when this moves.
static REMAPPINGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A thread's view blocks, as of a count of [`REMAPPINGS`].
#[derive(Default)]
struct ViewMemo {
    remappings: u64,
    blocks: std::collections::HashSet<usize>,
}

impl ViewMemo {
    fn current(&mut self) {
        let now = REMAPPINGS.load(std::sync::atomic::Ordering::Acquire);
        if now != self.remappings {
            self.remappings = now;
            self.blocks.clear();
        }
    }

    fn holds(&mut self, block: usize) -> bool {
        self.current();
        self.blocks.contains(&block)
    }

    fn keep(&mut self, block: usize) {
        self.current();
        self.blocks.insert(block);
    }
}

thread_local! {
    static VIEW_MEMO: std::cell::RefCell<ViewMemo> = std::cell::RefCell::new(ViewMemo::default());
}

fn force_view_ask() -> bool {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASK.get_or_init(|| {
        ["VICTORY_VIEW_ASK", "VICTORY_GUARD_ASK"]
            .iter()
            .any(|n| std::env::var_os(n).is_some_and(|v| v == "1"))
    })
}

struct Guards {
    /// Blocks we made read-only.
    protected: BTreeSet<usize>,
    /// Of those, the ones not written since a copy took them.
    clean: BTreeSet<usize>,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: BTreeSet<usize>,
    /// Blocks whose physical page was guarded together with its other views
    /// (those views' blocks are in it too): a write to one opens them all.
    /// A write range can be huge (`fread`), so only these are looked up.
    aliased: BTreeSet<usize>,
    /// blocks guarded since their last remap: still views (VICTORY_GUARD_SEEN)
    views: BTreeSet<usize>,
    /// [`rest`]: blocks a write fault opened, and when.
    opened: std::collections::BTreeMap<usize, std::time::Instant>,
}

impl Guards {
    /// Whether `block` is left open for now: the title has just written it.
    fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        !rest.is_zero() && self.opened.get(&block).is_some_and(|at| at.elapsed() < rest)
    }

    /// A write fault opened `block`.
    fn opened(&mut self, block: usize) {
        const MANY: usize = 1 << 13;
        if self.opened.len() >= MANY {
            self.opened.retain(|_, at| at.elapsed().as_millis() < 50);
            if self.opened.len() >= MANY {
                self.opened.clear();
            }
        }
        self.opened.insert(block, std::time::Instant::now());
    }
}

/// How long a block the title has just opened by a write is left open by
/// the guards' askings (`VICTORY_GUARD_REST=<microseconds>`, `1` for 3,000;
/// unset or `0`: not at all, as before). After the 7900XTX fork
/// (avatarmanz), where 220 of a frame's 586 faults came within 3 ms after a
/// refresh had made the block read-only again while the title was still
/// writing it: made read-only, written, opened, up to a dozen times a frame.
/// A block that rests counts as written at each asking, so nothing is
/// missed; it is made read-only at the first asking after its rest. Only
/// the block written rests: the other views of its pages are guarded as
/// before.
fn rest() -> std::time::Duration {
    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let us = *US.get_or_init(|| {
        std::env::var("VICTORY_GUARD_REST")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(0, |us| if us == 1 { 3000 } else { us.min(100_000) })
    });
    std::time::Duration::from_micros(us)
}

/// With [`rest`]: since the last line, blocks write faults opened, and
/// blocks an asking left open because they rested.
static REST_COUNTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// With the frame line, when [`rest`] is on: faults and rests per frame.
pub(crate) fn rest_line(frames: f64) {
    if rest().is_zero() {
        return;
    }
    let [opened, rested] = [0, 1].map(|i| REST_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "guards at rest, per frame (VICTORY_GUARD_REST={} us): {opened:.0} blocks opened by write faults, \
         {rested:.0} left open by askings",
        rest().as_micros()
    );
}

/// Whether a block once guarded stays known as view memory while its
/// guard is open (`VICTORY_VIEW_KNOWN=1`; off by default).
///
/// A range whose first block the title wrote since the last check has
/// that block neither read-only nor noted absent, so nothing says it is a
/// view: the kernel's write watch is asked and fails, and then Windows is
/// asked what the memory is (`is_view`), a walk of the page tables to the
/// end of the pages that share the first one's state. In runs 222 and 225
/// that was 338-450 failed askings a frame and 6.5-7.8 ms a frame of the
/// submitting thread in `VirtualQuery`. With the switch the block is
/// remembered from the time it was first made read-only until the runtime
/// maps or unmaps it ([`title_memory_remapped`]).
// the same set as VICTORY_GUARD_SEEN: either switch keeps it
///
/// `VICTORY_VIEW_KNOWN=alt`: twenty seconds with, twenty without, in turn,
/// each change said in the log, for measuring it in one scene. (Blocks
/// noted in one phase are forgotten at a remapping in either.)
fn view_known() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_VIEW_KNOWN").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "view memory stays known while its guard is open from now (VICTORY_VIEW_KNOWN=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// Whether the guards keep their clean blocks in bits too, and an asking
/// whose blocks are all clean is answered from them with no lock
/// (`VICTORY_GUARD_BITS=1`; off by default). After the 7900XTX fork's
/// light refresh (avatarmanz). Run batch29's profile: `guard` took 8.7 % of
/// the submitting thread, about half of it outside Windows, most of that
/// reading the clean set block by block for ranges that turned out all
/// clean (some 150,000 blocks a frame).
///
/// A block's bit is set once it is read-only by our hand and noted clean,
/// under the guards' lock, and cleared under it before it is made writable
/// or forgotten. So a set bit says what `clean` says: nothing wrote the
/// block since its copies took it; a write that comes while the bits are
/// read is as one that comes just after an asking.
fn guard_bits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_BITS").is_some_and(|v| v == "1"))
}

/// Whether [`CLEAN_BITS`] are kept (and read): with [`guard_bits`], or with
/// the bindless fast path (`VICTORY_BINDLESS_FAST=1`, [`crate::texture`]),
/// which reads them to skip textures nothing wrote (Marvisak/VIctory
/// #3484's cached dirty bit, here the guards' own clean bits).
fn clean_bits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if BITS_IN_TEST.with(std::cell::Cell::get) {
        return true;
    }
    *ON.get_or_init(|| guard_bits() || crate::texture::bindless_fast())
}

#[cfg(test)]
thread_local! {
    /// [`clean_bits`] for this thread's test, whose bits stand alone.
    static BITS_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// One bit per block of the process's address space, in 4 GiB pieces made
/// when first set and never freed.
struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES]);

/// The bits of 4 GiB of blocks.
type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    const WORDS: usize = (4 << 30) / BLOCK / 64;
    /// 128 TiB, what a process has.
    const PIECES: usize = (128 << 40) / (4 << 30);

    const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / Bits::WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `piece_made`, never freed.
        unsafe { piece.as_ref() }
    }

    fn piece_made(&self, word: usize) -> Option<&BitsPiece> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let slot = self.0.get(word / Bits::WORDS)?;
        if slot.load(Acquire).is_null() {
            let made: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let made = Box::into_raw(made);
            if slot.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire).is_err() {
                // SAFETY: ours, never shared.
                drop(unsafe { Box::from_raw(made) });
            }
        }
        self.piece(word)
    }

    /// The bits of `[first, last)` within one word: (word, mask).
    fn words(first: usize, last: usize) -> impl Iterator<Item = (usize, u64)> {
        (first / 64..last.div_ceil(64)).map(move |word| {
            let lo = (word * 64).max(first) - word * 64;
            let hi = ((word + 1) * 64).min(last) - word * 64;
            let mask = if hi - lo == 64 { u64::MAX } else { ((1u64 << (hi - lo)) - 1) << lo };
            (word, mask)
        })
    }

    fn set(&self, first: usize, last: usize) {
        for (word, mask) in Bits::words(first, last) {
            if let Some(piece) = self.piece_made(word) {
                piece[word % Bits::WORDS].fetch_or(mask, std::sync::atomic::Ordering::Release);
            }
        }
    }

    fn clear(&self, first: usize, last: usize) {
        for (word, mask) in Bits::words(first, last) {
            if let Some(piece) = self.piece(word) {
                piece[word % Bits::WORDS].fetch_and(!mask, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// Whether every bit of `[first, last)` is set (`first < last`).
    fn all(&self, first: usize, last: usize) -> bool {
        Bits::words(first, last).all(|(word, mask)| {
            self.piece(word)
                .is_some_and(|piece| piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Acquire) & mask == mask)
        })
    }
}

/// [`guard_bits`]: the blocks in `Guards::clean`.
static CLEAN_BITS: Bits = Bits::new();

/// With [`guard_bits`]: since the last line, askings answered by the bits.
static BITS_ANSWERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// With the frame line, when [`guard_bits`] is on.
pub(crate) fn bits_line(frames: f64) {
    if !guard_bits() {
        return;
    }
    let answered = BITS_ANSWERED.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames;
    tracing::info!("guarded askings answered all clean by their bits, per frame (VICTORY_GUARD_BITS=1): {answered:.0}");
}

/// Whether every 64 KiB block of `[at, at + len)` is guarded and clean
/// ([`clean_bits`]): nothing wrote any of them since the guards last took
/// them. A block is set only once it is read-only by our hand and noted
/// clean, and cleared before it is made writable, forgotten or remapped,
/// so a set bit is what `guard`'s all-clean answer is: the invariant
/// `crate::texture`'s fast path relies on.
pub(crate) fn clean_blocks(at: usize, len: usize) -> bool {
    len != 0 && clean_bits() && CLEAN_BITS.all(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK))
}

/// Whether any page of `[start, end)` was reported written at an asking
/// after `since` (an asking number, as [`writes`] returns). This is the
/// journal's word for a write another asking found and noted: the clean
/// bits alone would not show it to a copy whose own last asking is older.
pub(crate) fn written_since(start: usize, end: usize, since: u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Renderer port #7: the notes live in parts (each under its own lock);
    // `Notes::range` reads them a part at a time.
    let j = journal();
    j.notes.range(first, last).iter().any(|&(_, written)| written > since)
}

/// Whether a texture's staging buffer still holds what its title memory
/// holds: every block of it is guarded and clean, and no asking after
/// `asked` (the staging's last one, which took every write it found) has
/// reported a write in the range. A write racing this check is found at
/// the next refresh, as one racing an asking.
pub(crate) fn texture_unchanged(at: usize, len: usize, asked: u64) -> bool {
    asked != 0 && clean_blocks(at, len) && !written_since(at, at.saturating_add(len), asked)
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: BTreeSet::new(),
    clean: BTreeSet::new(),
    absent: BTreeSet::new(),
    aliased: BTreeSet::new(),
    views: BTreeSet::new(),
    opened: std::collections::BTreeMap::new(),
});

fn guards() -> std::sync::MutexGuard<'static, Guards> {
    GUARDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the block `page` is read-only by our hand and unwritten since a
/// copy took it (diagnostics of `VICTORY_BACK_OWN_CHECK`).
pub(crate) fn clean(page: usize) -> bool {
    guards().clean.contains(&page)
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // All clean by the bits: nothing written since the range was last taken,
    // as the clean set would say below, without its lock.
    if guard_bits() && start < end && CLEAN_BITS.all(start / BLOCK, end.div_ceil(BLOCK)) {
        BITS_ANSWERED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Some(Vec::new());
    }
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1")) && {
        let g = guards();
        let first = start / BLOCK;
        g.protected.contains(&first) || g.absent.contains(&first) || ((seen_views() || view_known()) && g.views.contains(&first))
    };
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    let rest = rest();
    let mut g = guards();
    let mut written = Vec::new();
    let mut run: Option<usize> = None;
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // The range's clean blocks, in order: read off the set in one pass,
    // not looked up one block at a time. A frame asks about some 10 GB of
    // view memory, 150,000 blocks, nearly all clean: the lookups were most
    // of the 60-90 ms a frame of "guards" (run 54). What the loop adds to
    // the set meanwhile is the block it stands at or ones before it.
    let clean: Vec<usize> = g.clean.range(first..last).copied().collect();
    if clean.len() == last - first {
        // Nothing written, mapped or new since the range was last taken.
        return Some(written);
    }
    let mut next_clean = 0;
    let mut uncommitted_until = first;
    for block in first..=last {
        while next_clean < clean.len() && clean[next_clean] < block {
            next_clean += 1;
        }
        let is_clean = next_clean < clean.len() && clean[next_clean] == block;
        let mut open = block < last && !is_clean;
        if open && g.absent.contains(&block) {
            // Ordinary commits need no runtime mapping notification. Reuse
            // this asking's query for the following blocks in the same region.
            if block >= uncommitted_until {
                uncommitted_until = uncommitted_end(block);
            }
            open = block >= uncommitted_until;
            if open {
                g.absent.remove(&block);
                ABSENT_COUNTS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if open {
            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
            if g.protected.contains(&block) {
                // Written through the runtime, still read-only.
                g.clean.insert(block);
                if clean_bits() {
                    CLEAN_BITS.set(block, block + 1);
                }
            } else if g.rests(block, rest) {
                // The title is writing it: left open, and so written again
                // at the next asking.
                REST_COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                run.get_or_insert(block);
                continue;
            }
        }
        if let Some(from) = run.take() {
            protect(&mut g, from, block);
        }
    }
    Some(written)
}

/// skip is_view's query for blocks opened since we guarded them (VICTORY_GUARD_SEEN=1; off by default)
fn seen_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_SEEN").is_some_and(|v| v == "1"))
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VICTORY_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(g: &mut Guards, from: usize, to: usize) {
    protect_here(g, from, to);
    if !view_guard() {
        return;
    }
    for (base, bytes) in crate::inplace::views_between(from.saturating_mul(BLOCK), to.saturating_mul(BLOCK)) {
        let first = (base / BLOCK).max(from);
        let last = (base.saturating_add(bytes).div_ceil(BLOCK)).min(to);
        for block in first..last {
            let shown = crate::inplace::pages_of(block * BLOCK);
            // One view (nothing else to guard), or the page the title shows
            // wherever it has nothing (thousands of views): each view of
            // that one is guarded by itself.
            if shown.len() < 2 || shown.len() > MANY_VIEWS {
                continue;
            }
            #[cfg(feature = "diagnostics")]
            ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            for alias in shown {
                let alias = alias / BLOCK;
                g.aliased.insert(alias);
                if alias != block {
                    protect_alias(g, alias);
                }
            }
        }
    }
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Makes `block` read-only: another view of pages a copy has just taken
/// through its own view, so that a write through this one faults too. It is
/// not noted clean. The copies of title memory at this view have not taken
/// the pages: noted clean, the block would not be reported written at their
/// next check and they would keep the bytes from before the write (`guard`
/// reports a block that is read-only and not clean as written, then notes it
/// clean). A block that is clean stays so: had the pages been written since
/// its copies took them, `open` would have opened it.
fn protect_alias(g: &mut Guards, block: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    if g.protected.contains(&block) {
        return;
    }
    let mut old = 0;
    // SAFETY: title view memory; only its protection changes.
    if unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0 {
        g.protected.insert(block);
        if seen_views() || view_known() {
            g.views.insert(block);
        }
    }
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        }
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.extend(from..to);
        g.clean.extend(from..to);
        if clean_bits() {
            CLEAN_BITS.set(from, to);
        }
        if seen_views() || view_known() {
            g.views.extend(from..to);
        }
    };
    if set(from, to) {
        note(g, from, to);
        return;
    }
    for block in from..to {
        if set(block, block + 1) {
            note(g, block, block + 1);
        } else {
            #[cfg(feature = "diagnostics")]
            let error = std::io::Error::last_os_error();
            if block < uncommitted_end(block) {
                g.absent.insert(block);
            } else {
                // Diagnostics: a committed block that will not be made
                // read-only is reported written at every asking and never
                // known to the guards (one in 1,024 said).
                #[cfg(feature = "diagnostics")]
                {
                    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(1024) {
                        tracing::info!("a block of title memory could not be made read-only (one in 1024): {:#x}: {error}", block * BLOCK);
                    }
                }
            }
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    if absent_cache() != 0 {
        use std::sync::atomic::Ordering::Relaxed;
        let at = ABSENT_EPOCH.load(Relaxed);
        let mut cache = ABSENT.lock().unwrap_or_else(|e| e.into_inner());
        if cache.0 != at && absent_cache() == 4 {
            // Mode 4: entries live past submissions, each until its age
            // (below) or a remap over it.
            cache.0 = at;
        } else if cache.0 != at {
            cache.0 = at;
            if absent_cache() == 3 {
                // Mode 3: a placeholder region gains pages only by a mapping
                // the runtime announces (which drops it); the title's own
                // reserved memory may be committed with no word, and is
                // asked about again.
                cache.1.retain(|_, &mut (_, mapped, _)| mapped);
            } else {
                cache.1.clear();
            }
        }
        let now = absent_now_ms();
        if let Some((_, &(end, _, stamp))) = cache.1.range(..=block).next_back()
            && end > block
            && (absent_cache() != 4 || now.saturating_sub(stamp) < absent_ms())
        {
            ABSENT_COUNTS[0].fetch_add(1, Relaxed);
            return end;
        }
        drop(cache);
        let (base, end, mapped) = uncommitted_region(block);
        ABSENT_COUNTS[1].fetch_add(1, Relaxed);
        if mapped {
            ABSENT_COUNTS[2].fetch_add(1, Relaxed);
        }
        if end > block {
            let mut cache = ABSENT.lock().unwrap_or_else(|e| e.into_inner());
            if cache.0 == at {
                // Mode 2 and 3: under the region's first block, so that every
                // block of it finds the answer (mode 1: under the block asked
                // about).
                cache.1.insert(if absent_cache() >= 2 { base } else { block }, (end, mapped, now));
            }
        }
        return end;
    }
    uncommitted_region(block).1
}

/// With [`absent_cache`]: since the last line, regions answered from the
/// cache, asked of Windows, and of those asked the placeholders of views.
static ABSENT_COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// With [`absent_cache`] 4: how long an absent region stands without being
/// asked about again, `VICTORY_GUARD_ABSENT_MS` (10 to 10,000; 250 by default).
fn absent_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_GUARD_ABSENT_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(250, |m| m.clamp(10, 10_000))
    })
}

/// Milliseconds since the first call, for [`absent_cache`]'s ages.
fn absent_now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// With the frame line, when [`absent_cache`] is on: what the guards' looks
/// at absent memory came to per frame over `frames`.
pub(crate) fn absent_line(frames: f64) {
    if absent_cache() == 0 {
        return;
    }
    let [hits, asked, mapped, committed] =
        [0, 1, 2, 3].map(|i| ABSENT_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if hits + asked == 0.0 {
        return;
    }
    tracing::info!(
        "absent memory the guards looked at, per frame (VICTORY_GUARD_ABSENT_CACHE={}): {hits:.0} answered from the cache, \
         {asked:.0} asked of Windows ({mapped:.0} of them placeholders of views); absent blocks found committed at a look: \
         {committed:.1}",
        absent_cache()
    );
}

/// With [`absent_cache`] 2: a mapping the runtime announces over
/// `[at, at + len)` drops only the cached regions it touches.
fn absent_remapped(at: usize, len: usize) {
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut cache = ABSENT.lock().unwrap_or_else(|e| e.into_inner());
    let gone: Vec<usize> = cache
        .1
        .range(..last)
        .rev()
        // The regions do not overlap: below the first that ends before
        // `first`, none reaches it.
        .take_while(|&(_, &(end, _, _))| end > first)
        .map(|(&start, _)| start)
        .collect();
    for start in gone {
        cache.1.remove(&start);
    }
}

/// Whether [`uncommitted_end`]'s answers stand for the rest of a
/// submission's preparation (`VICTORY_GUARD_ABSENT_CACHE=1`; off by
/// default). [`guard`] asks Windows about the blocks it noted absent at every
/// call, since an ordinary commit comes with no word to us: run batch18's
/// profile had about 9 ms a frame of the submitting thread in VirtualQuery
/// from there, the same regions asked again for each copy over a view. With
/// the switch the uncommitted regions it was told of are kept until the
/// next submission's asking (`ask_once`) or a mapping the runtime announces
/// ([`title_memory_remapped`]): a commit in between is seen by the next
/// submission instead.
///
/// `VICTORY_GUARD_ABSENT_CACHE=2`: each region kept under its first block
/// (any block of it then finds it), and a mapping the runtime announces
/// drops only the regions it touches. `=3`: as 2, and the regions Windows
/// calls placeholders of views (the page pool, whose askings walk gigabytes
/// of pages) stay cached past each submission's asking, until a mapping the
/// runtime announces over them; the title's own reserved memory is asked
/// about again at each (an unmapped placeholder reports itself private, so
/// this keeps little: run batch29). `=4`: as 2, and no region is asked about
/// again at a submission's asking, only once it is older than
/// `VICTORY_GUARD_ABSENT_MS` (250 by default) or a remap is announced over
/// it: a commit with no word is seen within that time. Run batch26: mode 1 still left 11.5
/// ms a frame of VirtualQuery, the regions kept under the block first asked
/// about and every announced mapping (about 17 a frame) emptying them all.
fn absent_cache() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_GUARD_ABSENT_CACHE").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        Ok("3") => 3,
        Ok("4") => 4,
        _ => 0,
    })
}

/// [`absent_cache`]: the time the regions below stand for, and those
/// regions (first block, end block) found uncommitted in it.
static ABSENT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ABSENT: Mutex<(u64, BTreeMap<usize, (usize, bool, u64)>)> = Mutex::new((0, BTreeMap::new()));

/// The uncommitted region holding `block`: its first block, its end, and
/// whether Windows says it is a placeholder of views (mapped); or
/// `(block, block, false)` if `block` is committed.
fn uncommitted_region(block: usize) -> (usize, usize, bool) {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_MAPPED, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        let end = (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK;
        ((info.BaseAddress as usize / BLOCK).min(block), end, info.Type == MEM_MAPPED)
    } else {
        (block, block, false)
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; true if any was guarded. The same physical pages at
/// every other view of them are opened too: the write that faulted (or is
/// ours, `crate::host::copy_mapped`) goes through one view, and every
/// guard over the pages must copy them again.
fn open(g: &mut Guards, start: usize, end: usize) -> bool {
    open_with(g, start, end, false)
}

/// Whether a write fault opens only the view that was written and leaves
/// the page's other views read-only, no longer clean
/// (`VICTORY_OPEN_ONE_VIEW=1`; off by default: opens them all). After the
/// 7900XTX fork (avatarmanz), where 586 faults a frame opened 880 blocks:
/// each other view opened was a change of protection under the guards'
/// lock, with other faults waiting, and made read-only again when the page
/// was next taken, though the title writes through one of them. A view
/// left read-only and not clean is written at the next asking (its copies
/// take the page) and noted clean again with no change of protection; a
/// write through it faults, and opens it.
fn open_one_view() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OPEN_ONE_VIEW").is_some_and(|v| v == "1"))
}

/// [`open`]; with `one_view`, the other views of the pages are left
/// read-only and only noted not clean ([`open_one_view`]).
fn open_with(g: &mut Guards, start: usize, end: usize, one_view: bool) -> bool {
    let any = open_here(g, start, end);
    if start >= end || g.aliased.is_empty() {
        return any;
    }
    let aliased: Vec<usize> = g.aliased.range(start / BLOCK..end.div_ceil(BLOCK)).copied().collect();
    for block in aliased {
        g.aliased.remove(&block);
        for alias in crate::inplace::pages_of(block * BLOCK) {
            if one_view && alias / BLOCK != block {
                // Its copies no longer hold the page; still read-only.
                g.clean.remove(&(alias / BLOCK));
                CLEAN_BITS.clear(alias / BLOCK, alias / BLOCK + 1);
            } else if alias / BLOCK != block && open_here(g, alias, alias.saturating_add(BLOCK)) {
                #[cfg(feature = "diagnostics")]
                ALIASES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            g.aliased.remove(&(alias / BLOCK));
        }
    }
    any
}

/// [`open`] for one range, without the other views of its pages.
fn open_here(g: &mut Guards, start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let blocks: Vec<usize> = g
        .protected
        .range(start / BLOCK..end.div_ceil(BLOCK))
        .copied()
        .collect();
    for &block in &blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
        CLEAN_BITS.clear(block, block + 1);
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
    }
    !blocks.is_empty()
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    open(&mut guards(), at, at.saturating_add(len));
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    {
        let mut g = guards();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&mut g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again — and are, the pages noted written, which also has the next check
/// guard the new view (`protect`).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    if ranges.is_empty() {
        return;
    }
    let mut g = guards();
    for &(at, n) in &ranges {
        if open_here(&mut g, at, at.saturating_add(n)) {
            #[cfg(feature = "diagnostics")]
            ALIASES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>, std::time::Instant);

/// remappings since the frame line: count, us waiting for the lock, us held, longest hold, bytes remapped
pub(crate) static REMAPS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

impl Drop for Remapping {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        let held = self.1.elapsed().as_micros() as u64;
        REMAPS[2].fetch_add(held, Relaxed);
        REMAPS[3].fetch_max(held, Relaxed);
        // the frame log's remap time (fxceless counts from the asking: here from the lock got)
        crate::framelog::add(crate::framelog::T::RemapUs, held);
    }
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    use std::sync::atomic::Ordering::Relaxed;
    let asked = std::time::Instant::now();
    let guard = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    let got = std::time::Instant::now();
    REMAPS[0].fetch_add(1, Relaxed);
    REMAPS[1].fetch_add((got - asked).as_micros() as u64, Relaxed);
    crate::framelog::add(crate::framelog::T::Remaps, 1);
    crate::framelog::add(crate::framelog::T::RemapWaitUs, (got - asked).as_micros() as u64);
    Remapping(guard, got)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    if absent_cache() >= 2 {
        absent_remapped(at, len);
    } else {
        ABSENT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    REMAPS[4].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    let mut g = guards();
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    let absent: Vec<usize> = g.absent.range(range.clone()).copied().collect();
    for block in absent {
        g.absent.remove(&block);
    }
    let blocks: Vec<usize> = g.protected.range(range).copied().collect();
    for block in blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
        CLEAN_BITS.clear(block, block + 1);
    }
    let aliased: Vec<usize> = g.aliased.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).copied().collect();
    for block in aliased {
        g.aliased.remove(&block);
    }
    if view_known() {
        // The runtime calls this for two things only (`xmem`: `map` and
        // `unmap`): a range it has just mapped a section's pages into,
        // and a view it is about to make a placeholder again. Either way
        // what stands there is view memory or a hole in it, which is what
        // `is_view` would answer for a range that begins there; and the
        // write watch's asking can only fail there. The title remaps some
        // 83 times a frame, and each time the blocks were forgotten, so
        // that the next asking about each range went to the kernel twice
        // (run 235: 266 to 565 failed askings a frame with the blocks
        // remembered from their guards alone, no fewer than without).
        g.views.extend(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK));
        return;
    }
    // What the range shows is new: no longer known to be a view.
    let views: Vec<usize> = g.views.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).copied().collect();
    for block in views {
        g.views.remove(&block);
    }
    // under the guards' lock: a block remembered before this was found before it
    REMAPPINGS.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // Held across both checks: another thread may have opened the block
        // since this one faulted, and a copy may have guarded it again since
        // (then it is ours again, not read-only for some other reason).
        let mut g = guards();
        if open_with(&mut g, at, at + 1, open_one_view()) {
            if !rest().is_zero() {
                g.opened(at / BLOCK);
                REST_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            crate::framelog::add(crate::framelog::T::GuardFaults, 1);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if writable(at) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(test)]
mod submission_tests;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// VICTORY_GUARD_BITS: the bits say all set only where every block was
    /// set and none cleared since, across words and pieces.
    #[test]
    fn guard_bits_answer_only_whole_runs() {
        let bits = Bits::new();
        let piece = Bits::WORDS * 64;
        let (a, b) = (piece - 70, piece + 70);
        assert!(!bits.all(a, b), "nothing set");
        bits.set(a, b);
        assert!(bits.all(a, b) && bits.all(a + 1, a + 2) && bits.all(piece - 1, piece + 1));
        assert!(!bits.all(a - 1, b) && !bits.all(a, b + 1), "the ends are not set");
        bits.clear(piece, piece + 1);
        assert!(!bits.all(a, b) && bits.all(a, piece) && bits.all(piece + 1, b));
        bits.clear(0, 1);
        assert!(bits.all(a, piece), "clearing an unmade piece is nothing");
    }

    /// VICTORY_VIEW_MEMO: a remembered view block is forgotten once title
    /// memory is mapped or unmapped.
    #[test]
    fn a_remembered_view_is_forgotten_at_a_remapping() {
        let mut memo = ViewMemo::default();
        memo.keep(7);
        assert!(memo.holds(7));
        assert!(!memo.holds(8));
        REMAPPINGS.fetch_add(1, std::sync::atomic::Ordering::Release);
        assert!(!memo.holds(7));
        memo.keep(9);
        assert!(memo.holds(9));
    }
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn lean_pre_askings_leave_out_turned_down_ranges() {
        let (down, kept) = (0x7ff0_0000_0000usize, 0x7ff1_0000_0000usize);
        journal_mut().refused.insert(down / PAGE);
        let out = lean_ranges(&[(down, down + PAGE), (kept, kept + PAGE), (kept, kept)]);
        assert_eq!(out, [(kept, kept + PAGE)]);
        journal_mut().refused.remove(&(down / PAGE));
    }

    #[test]
    fn piece_masks_and_needs() {
        assert_eq!(piece_mask(1, PAGE, 2 * PAGE), u16::MAX);
        assert_eq!(piece_mask(1, PAGE + 4096, PAGE + 4097), 0b10);
        assert_eq!(piece_mask(1, PAGE - 5, PAGE + 1), 0b1);
        assert_eq!(piece_mask(1, 0, PAGE), 0);
        assert_eq!(piece_mask(0, 15 * 4096 + 1, 99 * PAGE), 0x8000);
        let n = Pieces { last: 7, older: 5, mask: 0b100 };
        assert_eq!(pieces_needed(6, 7, Some(n)), 0b100, "copied after the older writes");
        assert_eq!(pieces_needed(5, 7, Some(n)), 0b100);
        assert_eq!(pieces_needed(4, 7, Some(n)), u16::MAX, "an older write it lacks");
        assert_eq!(pieces_needed(0, 7, Some(n)), u16::MAX, "never copied");
        assert_eq!(pieces_needed(6, 8, Some(n)), u16::MAX, "the journal moved on");
        assert_eq!(pieces_needed(6, 7, None), u16::MAX);
    }

    /// VICTORY_JOURNAL_SPLIT: askings of overlapping pages take turns,
    /// askings of other pages do not wait.
    #[test]
    fn held_ranges_take_turns_only_when_they_overlap() {
        use std::sync::mpsc;
        use std::time::Duration;
        let base = 0x7e00_0000_0000usize / PAGE;
        let first = Held::hold(vec![(base + 10, base + 20)]);
        let (tx, rx) = mpsc::channel();
        let over = {
            let tx = tx.clone();
            std::thread::spawn(move || {
                let _h = Held::hold(vec![(base + 30, base + 31), (base + 19, base + 21)]);
                tx.send("over").unwrap();
            })
        };
        let beside = std::thread::spawn(move || {
            let _h = Held::hold(vec![(base + 20, base + 30), (base + 5, base + 10)]);
            tx.send("beside").unwrap();
        });
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok("beside"), "other pages go on");
        beside.join().unwrap();
        assert!(rx.recv_timeout(Duration::from_millis(200)).is_err(), "overlapping pages wait");
        drop(first);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok("over"), "and go once let go");
        over.join().unwrap();
        assert!(ASKING.0.lock().unwrap().iter().all(|h| h.1 <= base || h.0 >= base + 40), "nothing left held");
    }

    /// A cheap deterministic random number below `n`, for the concurrency
    /// tests.
    fn rng(seed: &mut u64, n: usize) -> usize {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as usize % n.max(1)
    }

    /// VICTORY_JOURNAL_SPLIT: threads that ask about overlapping pages while
    /// the title writes them, each keeping a copy by the journal's answers
    /// as the host copies do (a page taken again when its write is newer
    /// than the asking it was taken at), miss no write even for one refresh:
    /// the title's values only grow, so after a refresh every word of the
    /// copy is at least what memory held before the refresh asked. (A write
    /// whose bit another asking had reset and not yet noted was missed by
    /// that refresh and taken only at a later one.) And each thread's
    /// askings come back numbered in order.
    #[test]
    fn split_askings_lose_no_write() {
        split_askings_lose_no_write_with(0);
    }

    /// Renderer port #7: the same refresh-by-refresh check with the answers
    /// noted holding the journal shared and the notes' parts for writing
    /// (the switch on in all threads).
    #[test]
    fn port_journal_split_askings_lose_no_write() {
        split_askings_lose_no_write_with(1);
    }

    /// Renderer port #7: the same with the switch on in every other thread,
    /// as in an A/B run (`VICTORY_AB`).
    #[test]
    fn port_journal_mixed_split_askings_lose_no_write() {
        split_askings_lose_no_write_with(2);
    }

    /// `port`: 0, [`port_journal`] off in every thread; 1, on in all; 2, in
    /// every other.
    fn split_askings_lose_no_write_with(port: u8) {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        const N: usize = 16;
        const WORDS: usize = N * PAGE / 8;
        let shared_before = PORT7[P7_SHARED_NOTES].load(Relaxed);
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe { VirtualAlloc(std::ptr::null(), N * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        // Set once the writer is joined: the askers' last refresh, after it,
        // is the one compared with memory. (Before it, the writer's last
        // store could land after the refresh and look like a loss.)
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let writer = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
                let mut value = 1u64;
                while !stop.load(Relaxed) {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    // SAFETY: a word of our allocation.
                    unsafe { ((p as *mut u64).add(x as usize % WORDS)).write_volatile(value) };
                    value += 1;
                }
            })
        };
        let askers: Vec<_> = (0..4)
            .map(|t| {
                let stop = stop.clone();
                let done = done.clone();
                std::thread::spawn(move || {
                    SPLIT_IN_TEST.set(true);
                    PORT_JOURNAL_IN_TEST.set(port == 1 || (port == 2 && t % 2 == 0));
                    PAUSE_IN_TEST.set(t % 2 == 0);
                    let base = p / PAGE;
                    let mut copy = vec![0u64; WORDS];
                    let mut copied = [0u64; N];
                    let mut last_now = 0u64;
                    let mut refresh = |a: usize, b: usize, copy: &mut Vec<u64>, last_now: &mut u64| {
                        let words = a * PAGE / 8..b * PAGE / 8;
                        // SAFETY: words of our allocation.
                        let before: Vec<u64> = words.clone().map(|w| unsafe { (p as *const u64).add(w).read_volatile() }).collect();
                        let (now, written) = writes((base + a) * PAGE, (base + b) * PAGE, false).expect("watched");
                        assert!(now > *last_now, "askings numbered in order");
                        *last_now = now;
                        for (page, write) in written {
                            let i = page - base;
                            if (a..b).contains(&i) && write > copied[i] {
                                copied[i] = now;
                                for w in i * PAGE / 8..(i + 1) * PAGE / 8 {
                                    // SAFETY: a word of our allocation.
                                    copy[w] = unsafe { (p as *const u64).add(w).read_volatile() };
                                }
                            }
                        }
                        let missed = words.clone().zip(&before).filter(|&(w, &was)| copy[w] < was).count();
                        assert_eq!(missed, 0, "a refresh of pages {a}..{b} missed writes made before it asked");
                    };
                    let mut x = 0x2545_f491_4f6c_dd1du64 ^ t as u64;
                    while !stop.load(Relaxed) {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let a = x as usize % N;
                        let b = (a + 1 + (x >> 32) as usize % 6).min(N);
                        refresh(a, b, &mut copy, &mut last_now);
                    }
                    // The title is done: one last refresh of everything.
                    while !done.load(Relaxed) {
                        std::thread::yield_now();
                    }
                    refresh(0, N, &mut copy, &mut last_now);
                    copy
                })
            })
            .collect();
        std::thread::sleep(std::time::Duration::from_millis(1500));
        stop.store(true, Relaxed);
        writer.join().unwrap();
        done.store(true, Relaxed);
        let copies: Vec<Vec<u64>> = askers.into_iter().map(|h| h.join().unwrap()).collect();
        // SAFETY: our allocation; nothing writes it any more.
        let memory: Vec<u64> = (0..WORDS).map(|w| unsafe { (p as *const u64).add(w).read_volatile() }).collect();
        for (t, copy) in copies.iter().enumerate() {
            let lost = copy.iter().zip(&memory).filter(|(c, m)| c != m).count();
            assert_eq!(lost, 0, "asker {t}: {lost} words its copy lost");
        }
        if port != 0 {
            assert!(
                PORT7[P7_SHARED_NOTES].load(Relaxed) > shared_before,
                "the answers were noted shared (the switch was on)"
            );
        }
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Renderer port #7: the parts of a range, its pieces, and what is read
    /// of it a part at a time or holding its parts, over ranges across the
    /// parts' bounds.
    #[test]
    fn port7_parts_pieces_and_ranges_agree() {
        const P: usize = 1 << SHARD_SHIFT;
        assert_eq!(shards_of(0, 0), 0);
        assert_eq!(shards_of(0, 1), 1);
        assert_eq!(shards_of(P - 1, P + 1), 0b11);
        assert_eq!(shards_of(63 * P, 65 * P), 1 << 63 | 1);
        assert_eq!(shards_of(5, 5 + SHARDS * P), u64::MAX);
        assert_eq!(
            shard_pieces(P - 2, 2 * P + 3),
            Some(vec![(P - 2, P), (P, 2 * P), (2 * P, 2 * P + 3)])
        );
        assert_eq!(shard_pieces(0, 1 << 40), None);
        let notes = Notes::new();
        let mut want: BTreeMap<usize, u64> = BTreeMap::new();
        let mut seed = 7;
        for n in 1..4000u64 {
            let page = rng(&mut seed, 70 * P);
            let mut held = notes.hold(shards_of_pages([page]), true);
            held.note(page, n, u16::MAX);
            want.insert(page, n);
        }
        for _ in 0..500 {
            let first = rng(&mut seed, 70 * P);
            let last = first + rng(&mut seed, 3 * P);
            let expected: Vec<(usize, u64)> =
                want.range(first..last).map(|(&p, &w)| (p, w)).collect();
            assert_eq!(
                notes.range(first, last),
                expected,
                "{first}..{last} a part at a time"
            );
            assert_eq!(
                notes.hold(shards_of(first, last), false).range(first, last),
                expected,
                "{first}..{last} held"
            );
        }
        // The whole space: each part once.
        assert_eq!(
            notes.range(0, usize::MAX / 2),
            want.iter().map(|(&p, &w)| (p, w)).collect::<Vec<_>>()
        );
        assert_eq!(
            notes.hold(u64::MAX, false).range(0, usize::MAX / 2).len(),
            want.len()
        );
    }

    /// Renderer port #7: a page's note only goes up, and a lower asking
    /// noted after a higher one leaves the higher number in place.
    #[test]
    fn port7_notes_only_go_up() {
        let mut s = Shard::new();
        assert_eq!(s.note(3, 9, u16::MAX), 0);
        assert_eq!(s.note(3, 5, 0b11), 9);
        assert_eq!(s.written[&3], 9);
        assert_eq!(s.note(3, 12, 0b100), 9);
        assert_eq!(s.written[&3], 12);
        assert_eq!(s.note(3, 10, u16::MAX), 12);
        assert_eq!(s.written[&3], 12);
    }

    /// Renderer port #7: a writer holding one part does not hold a reader of
    /// another; a reader of the part it holds waits for it. (One lock for
    /// all the notes would make the other part wait, and fail this.)
    #[test]
    fn port7_parts_do_not_wait_for_each_other() {
        use std::sync::mpsc;
        use std::time::Duration;
        const P: usize = 1 << SHARD_SHIFT;
        static NOTES: Notes = Notes::new();
        let (held_page, other_page) = (0usize, P); // parts 0 and 1
        let mut held = NOTES.hold(shards_of_pages([held_page]), true);
        let now = next_asking();
        held.note(held_page, now, u16::MAX);
        let (tx, rx) = mpsc::channel();
        let beside = {
            let tx = tx.clone();
            std::thread::spawn(move || {
                let _ = NOTES
                    .hold(shards_of_pages([other_page]), false)
                    .range(other_page, other_page + 1);
                tx.send("beside").unwrap();
            })
        };
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5)),
            Ok("beside"),
            "another part goes on"
        );
        beside.join().unwrap();
        let over = std::thread::spawn(move || {
            let _ = NOTES
                .hold(shards_of_pages([held_page]), false)
                .range(held_page, held_page + 1);
            tx.send("over").unwrap();
        });
        assert!(
            rx.recv_timeout(Duration::from_millis(200)).is_err(),
            "the held part waits"
        );
        held.note(held_page, next_asking(), u16::MAX);
        drop(held);
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5)),
            Ok("over"),
            "and goes once let go"
        );
        over.join().unwrap();
    }

    /// Renderer port #7 (Belobug/VIctory-Belobug-AMD 673be0e): the journal's
    /// functions themselves, with the switch on in all threads and in every
    /// other one (as in an A/B run). Writers and askers of one region; a
    /// submission's one asking standing over another region, its thread
    /// writing there (told with `wrote` or found by its asking), and other
    /// threads asking about that region meanwhile. Whoever wrote a page
    /// before asking is told of that write, at every refresh.
    #[test]
    fn no_write_is_lost_with_port_7() {
        port7_askers_and_a_submission(1);
        port7_askers_and_a_submission(2);
    }

    /// `port`: 1, renderer port #7 on in all threads; 2, in every other.
    fn port7_askers_and_a_submission(port: u8) {
        use std::sync::atomic::Ordering::Relaxed;
        const PAGES: usize = 32;
        const HALF: usize = PAGES / 2;
        const THREADS: usize = 4;
        let shared_before = PORT7[P7_SHARED_NOTES].load(Relaxed);
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGES * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            // Writers and askers of the first half.
            for t in 0..THREADS {
                s.spawn(move || {
                    SPLIT_IN_TEST.set(true);
                    PORT_JOURNAL_IN_TEST.set(port == 1 || t % 2 == 0);
                    let mut last = [0u64; HALF];
                    let mut seed = t as u64 * 7919 + 1;
                    for _ in 0..800 {
                        let page = rng(&mut seed, HALF);
                        let from = page - rng(&mut seed, page.min(8) + 1);
                        let to = page + 1 + rng(&mut seed, (HALF - page).min(8));
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) =
                            writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written
                            .iter()
                            .find(|w| w.0 == at / PAGE + page)
                            .map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "page {page}: {number} is not after {}",
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                        // Now and then a no-op of the standing asking's.
                        if rng(&mut seed, 16) == 0 {
                            wrote(at + page * PAGE, 8);
                            ask_ahead_done();
                        }
                    }
                });
            }
            // Askers of the second half that write nothing there: they take
            // the kernel's answers from the submission's thread.
            for t in 0..2 {
                s.spawn(move || {
                    SPLIT_IN_TEST.set(true);
                    PORT_JOURNAL_IN_TEST.set(port == 1 || t == 0);
                    let mut seed = t as u64 * 31 + 5;
                    for _ in 0..1000 {
                        let page = HALF + rng(&mut seed, HALF);
                        let to = (page + 1 + rng(&mut seed, 4)).min(PAGES);
                        let _ = writes(at + page * PAGE, at + to * PAGE, false);
                    }
                });
            }
            // The submission: writes pages of the second half, asks once over
            // all of it, writes more and tells `wrote`, reads everything from
            // the standing asking, ends it.
            s.spawn(move || {
                let mut last = [0u64; HALF];
                let mut seed = 99;
                for round in 0..200 {
                    SPLIT_IN_TEST.set(true);
                    PORT_JOURNAL_IN_TEST.set(port == 1 || round % 2 == 0);
                    let before: Vec<usize> = (0..3).map(|_| rng(&mut seed, HALF)).collect();
                    for &p in &before {
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + (HALF + p) * PAGE) as *mut u64).write_volatile(round) };
                    }
                    let ranges: Vec<(usize, usize)> = (0..4)
                        .map(|k| {
                            (
                                at + (HALF + k * 4) * PAGE,
                                at + (HALF + k * 4 + 4) * PAGE,
                            )
                        })
                        .collect();
                    ask_once(&ranges);
                    let told = rng(&mut seed, HALF);
                    // SAFETY: committed memory of ours.
                    unsafe {
                        ((at + (HALF + told) * PAGE + 64) as *mut u64)
                            .write_volatile(round)
                    };
                    wrote(at + (HALF + told) * PAGE + 64, 8);
                    let mut read: Vec<usize> = before.iter().copied().chain([told]).collect();
                    read.sort_unstable();
                    read.dedup();
                    for p in read {
                        let (now, written) =
                            writes(at + (HALF + p) * PAGE, at + (HALF + p + 1) * PAGE, false)
                                .expect("write-watched");
                        let number = written
                            .iter()
                            .find(|w| w.0 == at / PAGE + HALF + p)
                            .map_or(0, |w| w.1);
                        assert!(
                            number > last[p],
                            "round {round}, page {p}: {number} is not after {}",
                            last[p]
                        );
                        last[p] = now;
                    }
                    ask_ahead_done();
                    ask_once_end();
                }
            });
        });
        assert!(
            PORT7[P7_SHARED_NOTES].load(Relaxed) > shared_before,
            "the answers were noted shared (the switch was on)"
        );
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        let (_, before) = writes(start, end, false).expect("watched");
        assert!(before.is_empty());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        assert_eq!(after, [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(again, [(p / PAGE + 1, now)]);
        // Run the submission boundaries and the copy's own seen-page
        // bookkeeping together. The second submission must see the new
        // store even though the first copied and reset this very page.
        let copy = track(start, end - start, false).unwrap();
        ask_once(&[(start, end)]);
        copy.take(start, end);
        ask_once_end();
        // SAFETY: an ordinary store between submissions to the same page.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(2) };
        ask_once(&[(start, end)]);
        assert_eq!(copy.take(start, end), [(p + PAGE, p + 2 * PAGE)]);
        assert!(copy.take(start, end).is_empty());
        ask_once_end();
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// VICTORY_BINDLESS_FAST: a texture's clean blocks stand for "nothing
    /// wrote it since its last check", and a write within the window is
    /// never skipped: the bits clear at once, and the asking that took it
    /// leaves a journal number newer than the check's, so the fast path
    /// holds until the texture is checked again.
    #[test]
    fn a_written_texture_is_not_skipped_as_clean() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, UnmapViewOfFile,
        };
        BITS_IN_TEST.set(true);
        assert!(clean_bits(), "the test's clean bits are kept");
        const SIZE: usize = 2 * BLOCK;
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize
        };
        assert_ne!(view, 0);
        let (start, end) = (view, view + SIZE);
        // The first asking takes both blocks (nothing was clean yet).
        let (asked, written) = writes(start, end, true).expect("guarded");
        assert_eq!(written.len(), 2);
        assert!(clean_blocks(start, SIZE), "the asking left both blocks clean");
        assert!(texture_unchanged(start, SIZE, asked), "unchanged after the take");
        assert!(!texture_unchanged(start, SIZE, 0), "never taken: not skipped");
        // A write within the window: the block faults, is opened and is no
        // longer clean; the next asking reports it at a newer number.
        // SAFETY: our mapped view.
        unsafe { (start as *mut u8).write_volatile(0x5a) };
        assert!(!clean_blocks(start, SIZE), "a written block is not clean");
        assert!(!texture_unchanged(start, SIZE, asked), "a written texture is not skipped");
        let (newer, written) = writes(start, end, true).expect("guarded");
        assert!(newer > asked);
        assert_eq!(written.iter().filter(|&&(_, w)| w == newer).count(), 1, "the written block");
        assert!(clean_blocks(start, SIZE), "taken again: clean");
        assert!(
            !texture_unchanged(start, SIZE, asked),
            "the write is newer than the texture's last check: not skipped until it is taken"
        );
        assert!(texture_unchanged(start, SIZE, newer), "taken at the newer asking");
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: start as *mut _ });
        }
        // Forget the blocks (as the other guard tests do through
        // `title_memory_remapped`, without its global remapping count) and
        // the journal's word of our write: a later test given this address
        // starts clean.
        {
            let mut g = guards();
            let blocks = start / BLOCK..(start + SIZE) / BLOCK;
            for block in blocks.clone() {
                g.protected.remove(&block);
                g.clean.remove(&block);
                g.views.remove(&block);
            }
            CLEAN_BITS.clear(blocks.start, blocks.end);
        }
        // Forget the journal's notes of our pages (renderer port #7 keeps
        // them in parts; the test clears the pages it used).
        {
            let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
            for page in start / PAGE..(start + SIZE) / PAGE {
                let shard = j.notes.shard_mut(page);
                shard.written.remove(&page);
                shard.pieces.remove(&page);
            }
        }
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, 2 * BLOCK);
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_remapped(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    pub(crate) fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    pub(crate) fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    #[test]
    fn a_change_of_mapping_counts_its_hold() {
        use std::sync::atomic::Ordering::Relaxed;
        let before = [0, 2, 3].map(|i| super::REMAPS[i].load(Relaxed));
        {
            let _changing = title_memory_remapping();
            std::thread::sleep(Duration::from_millis(20));
        }
        let after = [0, 2, 3].map(|i| super::REMAPS[i].load(Relaxed));
        assert!(after[0] > before[0], "the change was not counted");
        assert!(after[1] - before[1] >= 20_000, "the hold was not counted");
        assert!(after[2] >= 20_000, "the longest hold was not kept");
    }

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}
