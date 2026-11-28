//! Uploads of immutable submission snapshots on a copy queue of their own
//! (`VICTORY_UPLOAD_QUEUE=1`; off by default). Ported from
//! trustno1-coder/VIctory-NVIDIA PR #60 ("fenced copy-queue uploads of
//! submission snapshots"), adapted to the relay and the copy queues here.
//!
//! A submission's changed bytes are taken into a private snapshot when the
//! submission is prepared. The CPU sides they came from are refreshed again
//! by later submissions (two frames of them with `VICTORY_RELAY`), so they
//! are not immutable for an asynchronous transfer; the snapshot is.
//!
//! The copy queue moves the snapshot, whole, into a buffer in the card's
//! memory (a "bounce" buffer of this module's own, one per submission in
//! the air). The direct queue is told to wait for that copy, then copies the
//! bytes from the bounce buffer into the copies in its memory, at the same
//! place in its order as before. Only the crossing from the PC's memory
//! leaves the direct queue; the copies themselves change exactly when they
//! did on one queue.
//!
//! What orders what:
//!
//! - The copy queue's job is sent and its fence signalled behind it; the
//!   direct queue waits on that fence before anything sent after it
//!   (`ID3D12CommandQueue::Wait`), so the direct copies read the bounce
//!   buffer only once it holds the submission's bytes.
//! - A slot (its allocator, list, snapshot and bounce buffer) is given back
//!   only when the submission's plan is done (`Host::card_done`), which
//!   follows the card's fence for that submission: by then the copy queue
//!   has finished reading the snapshot and the direct queue has finished
//!   reading the bounce buffer. `Host::card_done` runs on the thread that
//!   lands flights, so the slot's next use is serialised with this one.
//! - Buffers only. A buffer in the common state is promoted for a copy and
//!   decays after `ExecuteCommandLists`, and it may be read on one queue
//!   while another queue's work on it is in the air; a texture may not, so
//!   no texture goes this way.
//! - Nothing new is waited for forever: the copy queue only ever waits for
//!   no fence at all here (its jobs are independent), and the direct queue
//!   only waits for a value already signalled on the copy queue.
//!
//! Only the plain ranges a submission sends up go this way. Everything that
//! could still change (the masked merges, whose pass reads the CPU sides on
//! the direct queue) stays on the old path; any failure of this module also
//! falls back to it, counted in the frame line. While on, it takes the place
//! of `VICTORY_QUEUE2` bit 2's landing-buffer path for those ranges; the
//! queue's fetch lane (bit 1) is not affected.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

/// `VICTORY_UPLOAD_QUEUE=1`: on; unset or anything else: off.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_QUEUE").is_some_and(|v| v == "1"))
}

/// One submission's bytes may be this large at most; past it the old path.
const MOST: u64 = 512 << 20;

/// Buffers are made and grown by this much (4 MB), so that a frame's size
/// moving a little does not replace a slot every frame. (The source PR
/// rounds to powers of two; the card's memory here is tight enough that a
/// 40 MB frame should not take 64.)
const GRAIN: u64 = 4 << 20;

/// The most bytes of bounce buffers kept free between submissions
/// (`VICTORY_UPLOAD_QUEUE_MB`, 128). A slot is held until its submission
/// has run, so a few of them wait through the relay's flights; past this,
/// the largest are let go and made again when needed.
fn kept_most() -> u64 {
    static MOST_KEPT: OnceLock<u64> = OnceLock::new();
    *MOST_KEPT.get_or_init(|| {
        std::env::var("VICTORY_UPLOAD_QUEUE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(128)
            << 20
    })
}

/// One source of a submission's upload: a copy's CPU side, and the runs of
/// it that changed.
pub(crate) struct Source<'a> {
    /// The CPU side's mapping; `len` bytes of it may be read.
    pub(crate) data: *const u8,
    /// The bytes of `data` that may be read (the copy's size, rounded up).
    pub(crate) len: u64,
    /// (offset, end) runs of it that go up, in order and joined.
    pub(crate) runs: &'a [(usize, usize)],
}

/// A submission's bytes, mapped, in the PC's memory.
struct Snapshot {
    buffer: ID3D12Resource,
    data: *mut u8,
    size: u64,
}

/// A buffer in the card's memory a snapshot is moved to.
struct Bounce {
    buffer: ID3D12Resource,
    size: u64,
}

/// What one submission's upload uses: an allocator and list of the copy
/// type, the snapshot taken from the CPU sides, and the bounce buffer.
/// Given back by [`give_back`] once the submission has run.
pub(crate) struct Slot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    snapshot: Snapshot,
    bounce: Bounce,
}

// SAFETY: D3D12 objects are free-threaded; the mapping is handed from the
// submitting thread to the landing thread and back, never used by two.
unsafe impl Send for Slot {}

/// What a submission's upload did: where its bytes are in the bounce buffer
/// (per source, `(offset in the source, offset in the bounce, bytes)`), for
/// the direct queue's copies to read from.
pub(crate) struct Plan {
    slot: Slot,
    runs: Vec<Vec<(usize, u64, u64)>>,
}

impl Plan {
    /// The buffer in the card's memory the copy queue filled.
    pub(crate) fn source(&self) -> &ID3D12Resource {
        &self.slot.bounce.buffer
    }

    /// Source `source`'s runs, in the order its changes were taken.
    pub(crate) fn runs(&self, source: usize) -> &[(usize, u64, u64)] {
        self.runs.get(source).map_or(&[], Vec::as_slice)
    }
}

struct Queue {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// Waited on this thread only if the direct queue cannot be told to.
    event: HANDLE,
    /// Jobs sent: the last value signalled on `fence`.
    sent: u64,
    /// Slots whose submissions have run.
    free: Vec<Slot>,
}

// SAFETY: free-threaded D3D12 objects; access is serialised by `QUEUE`.
unsafe impl Send for Queue {}

/// None before the first use; the inner None: a queue could not be made.
static QUEUE: Mutex<Option<Option<Queue>>> = Mutex::new(None);
/// Since the last frame-rate line: uploads sent, their bytes, fallbacks,
/// slots made, and the microseconds spent taking the snapshots (on the
/// submitting thread: the cost this path adds there).
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A copy queue with a fence of its own; None if it cannot be made (the
/// old path is used for good).
fn make_queue(device: &ID3D12Device) -> Option<Queue> {
    // SAFETY: plain object creation.
    let made = unsafe {
        (|| -> windows::core::Result<Queue> {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Queue {
                queue,
                fence,
                event,
                sent: 0,
                free: Vec::new(),
            })
        })()
    };
    match made {
        Ok(queue) => {
            tracing::info!("VICTORY_UPLOAD_QUEUE=1: independent buffer copy queue ready");
            Some(queue)
        }
        Err(e) => {
            tracing::warn!(error = %e, "VICTORY_UPLOAD_QUEUE=1: no copy queue; uploads go through the direct queue");
            None
        }
    }
}

/// The sizes buffers are made and grown to for `total` bytes.
fn grown(total: u64) -> u64 {
    total.next_multiple_of(GRAIN).max(GRAIN)
}

/// A new slot, its buffers made for `total` bytes.
fn fresh(
    device: &ID3D12Device,
    total: u64,
    upload: &mut dyn FnMut(u64) -> Option<(ID3D12Resource, *mut u8)>,
    card: &mut dyn FnMut(u64) -> Option<ID3D12Resource>,
) -> Option<Slot> {
    // SAFETY: plain object creation of the copy type.
    let allocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.ok()?;
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None) }.ok()?;
    unsafe { list.Close() }.ok()?;
    let size = grown(total);
    let (snapshot, data) = upload(size)?;
    crate::host::name(&snapshot, || "a submission's upload snapshot".into());
    let Some(bounce) = card(size) else {
        tracing::warn!(size, "VICTORY_UPLOAD_QUEUE=1: no buffer on the card for an upload");
        return None;
    };
    crate::host::name(&bounce, || "a submission's uploads, in the card's memory".into());
    STATS[3].fetch_add(1, Ordering::Relaxed);
    Some(Slot {
        allocator,
        list,
        snapshot: Snapshot {
            buffer: snapshot,
            data: data.cast(),
            size,
        },
        bounce: Bounce { buffer: bounce, size },
    })
}

impl Slot {
    fn capacity(&self) -> u64 {
        self.bounce.size
    }

    /// Makes the slot's buffers hold `total` bytes, if they do not already.
    fn ensure(
        &mut self,
        total: u64,
        upload: &mut dyn FnMut(u64) -> Option<(ID3D12Resource, *mut u8)>,
        card: &mut dyn FnMut(u64) -> Option<ID3D12Resource>,
    ) -> Option<()> {
        if self.capacity() >= total && self.snapshot.size >= total {
            return Some(());
        }
        let size = grown(total);
        let (snapshot, data) = upload(size)?;
        crate::host::name(&snapshot, || "a submission's upload snapshot".into());
        let bounce = card(size)?;
        crate::host::name(&bounce, || "a submission's uploads, in the card's memory".into());
        self.snapshot = Snapshot {
            buffer: snapshot,
            data: data.cast(),
            size,
        };
        self.bounce = Bounce { buffer: bounce, size };
        STATS[3].fetch_add(1, Ordering::Relaxed);
        Some(())
    }
}

/// A free slot that holds `total` bytes, made or grown if none does. The
/// smallest that fits is taken, so big slots stay for big submissions.
fn take_slot(
    queue: &mut Queue,
    device: &ID3D12Device,
    total: u64,
    upload: &mut dyn FnMut(u64) -> Option<(ID3D12Resource, *mut u8)>,
    card: &mut dyn FnMut(u64) -> Option<ID3D12Resource>,
) -> Option<Slot> {
    let mut fit: Option<usize> = None;
    for (i, slot) in queue.free.iter().enumerate() {
        if slot.capacity() >= total && fit.is_none_or(|best| queue.free[best].capacity() > slot.capacity()) {
            fit = Some(i);
        }
    }
    let mut slot = match fit {
        Some(i) => queue.free.swap_remove(i),
        None => {
            // Grow the largest free one if there is one; else make a slot.
            match queue.free.iter().enumerate().max_by_key(|(_, s)| s.capacity()).map(|(i, _)| i) {
                Some(i) => queue.free.swap_remove(i),
                None => fresh(device, total, upload, card)?,
            }
        }
    };
    slot.ensure(total, upload, card)?;
    Some(slot)
}

/// Takes `sources`' runs into a snapshot, moves the snapshot to the card's
/// memory on a copy queue of its own, and records the direct queue's wait
/// for that copy into `drawing`'s order. Returns None if nothing was sent:
/// the caller must then record its original uploads.
///
/// # Safety
/// Each source's `runs` lie inside its `data` mapping (`len` bytes), and
/// that mapping is readable and not being written by another thread for
/// the duration of the call.
pub(crate) unsafe fn take(
    device: &ID3D12Device,
    drawing: &ID3D12CommandQueue,
    sources: &[Source<'_>],
    upload: &mut dyn FnMut(u64) -> Option<(ID3D12Resource, *mut u8)>,
    card: &mut dyn FnMut(u64) -> Option<ID3D12Resource>,
) -> Option<Plan> {
    // What goes up, checked before anything is read or made.
    let mut total = 0u64;
    for source in sources {
        for &(from, to) in source.runs {
            if from >= to || to as u64 > source.len {
                return None;
            }
            total = total.checked_add((to - from) as u64)?;
        }
    }
    if total == 0 || total > MOST {
        return None;
    }
    let mut guard = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let queue = guard.get_or_insert_with(|| make_queue(device)).as_mut()?;
    let slot = take_slot(queue, device, total, upload, card)?;
    // The snapshot: the only bytes the copy queue will read, and no one
    // else writes them until the submission has run.
    let took = std::time::Instant::now();
    let data = slot.snapshot.data;
    let mut runs: Vec<Vec<(usize, u64, u64)>> = Vec::with_capacity(sources.len());
    let mut at = 0u64;
    for source in sources {
        let mut mine = Vec::with_capacity(source.runs.len());
        for &(from, to) in source.runs {
            let n = (to - from) as u64;
            // SAFETY: checked above; the caller keeps the mapping live and
            // unmodified for the call; the snapshot has room for `total`.
            unsafe {
                std::ptr::copy_nonoverlapping(source.data.add(from), data.add(at as usize), n as usize);
            }
            mine.push((from, at, n));
            at += n;
        }
        runs.push(mine);
    }
    debug_assert_eq!(at, total);
    STATS[4].fetch_add(took.elapsed().as_micros() as u64, Ordering::Relaxed);
    // SAFETY: the slot's list and allocator are not in use (their last job
    // was waited for by the direct queue before the slot was given back);
    // live buffers; the queue's fence is ours.
    let made = (|| -> windows::core::Result<Plan> {
        unsafe {
            slot.allocator.Reset()?;
            slot.list.Reset(&slot.allocator, None)?;
            slot.list.CopyBufferRegion(&slot.bounce.buffer, 0, &slot.snapshot.buffer, 0, total);
            slot.list.Close()?;
            let list = slot.list.cast::<ID3D12CommandList>()?;
            queue.queue.ExecuteCommandLists(&[Some(list)]);
            queue.sent += 1;
            let value = queue.sent;
            if let Err(e) = queue.queue.Signal(&queue.fence, value) {
                crate::host::fail(format_args!(
                    "VICTORY_UPLOAD_QUEUE: the upload copy queue could not be signalled ({e})"
                ));
            }
            // The direct queue reads the bounce buffer only after this.
            if let Err(e) = drawing.Wait(&queue.fence, value) {
                tracing::warn!(error = %e, "VICTORY_UPLOAD_QUEUE: the direct queue cannot be told to wait; waiting on this thread");
                if let Err(e) = queue.fence.SetEventOnCompletion(value, queue.event) {
                    crate::host::fail(format_args!(
                        "VICTORY_UPLOAD_QUEUE: an upload's copy could not be waited for ({e})"
                    ));
                }
                if WaitForSingleObject(queue.event, INFINITE) != WAIT_OBJECT_0 {
                    crate::host::fail(format_args!("VICTORY_UPLOAD_QUEUE: an upload's copy did not finish"));
                }
            }
            Ok(Plan { slot, runs })
        }
    })();
    match made {
        Ok(plan) => {
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[1].fetch_add(total, Ordering::Relaxed);
            Some(plan)
        }
        Err(e) => {
            tracing::warn!(error = %e, "VICTORY_UPLOAD_QUEUE: an upload could not be prepared; using the original uploads");
            None
        }
    }
}

/// The submission's plan is done: its copies have run. The slot may be
/// used again; the largest are let go past the kept limit.
pub(crate) fn give_back(plan: Plan) {
    let mut guard = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(queue)) = guard.as_mut() else {
        return;
    };
    queue.free.push(plan.slot);
    // One slot is always kept (a submission of that size needs it back);
    // past the kept limit the largest of the rest are let go.
    while queue.free.len() > 1 && queue.free.iter().map(|s| s.capacity()).sum::<u64>() > kept_most() {
        let Some((at, _)) = queue.free.iter().enumerate().max_by_key(|(_, s)| s.capacity()) else {
            break;
        };
        queue.free.swap_remove(at);
    }
}

/// The submission's bytes fell back to the old path (counted for the frame
/// line).
pub(crate) fn fallback() {
    STATS[2].fetch_add(1, Ordering::Relaxed);
}

/// For the frame-rate line: what the upload queue did per frame.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let [uploads, bytes, fallbacks] = [0, 1, 2].map(|i| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let taking = STATS[4].swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
    tracing::info!(
        "VICTORY_UPLOAD_QUEUE: {uploads:.1} uploads/frame, {:.1} MB/frame, {fallbacks:.1} fallbacks/frame, \
         {taking:.1} ms/frame taking the snapshots",
        bytes / 1048576.0
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
    };

    /// The software adapter with a direct queue and a fence of its own.
    struct Warp {
        device: ID3D12Device,
        direct: ID3D12CommandQueue,
        fence: ID3D12Fence,
        event: HANDLE,
        sent: u64,
    }

    impl Warp {
        fn new() -> Option<Warp> {
            // SAFETY: plain DXGI and D3D12 set-up on the software adapter.
            unsafe {
                let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
                let desc = adapter.cast::<windows::Win32::Graphics::Dxgi::IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                    return None;
                }
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                let device = device?;
                let direct: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                Some(Warp {
                    device,
                    direct,
                    fence,
                    event,
                    sent: 0,
                })
            }
        }

        /// A committed buffer; `map` returns its mapping for CPU-visible heaps.
        fn buffer(
            &self,
            size: u64,
            heap: D3D12_HEAP_TYPE,
            state: D3D12_RESOURCE_STATES,
            uav: bool,
        ) -> Option<(ID3D12Resource, *mut u8)> {
            let properties = D3D12_HEAP_PROPERTIES {
                Type: heap,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(1),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: if uav {
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                } else {
                    D3D12_RESOURCE_FLAG_NONE
                },
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain creation and mapping.
            unsafe {
                self.device
                    .CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut buffer)
                    .ok()?;
                let buffer = buffer?;
                let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
                if heap == D3D12_HEAP_TYPE_DEFAULT {
                    return Some((buffer, data.cast()));
                }
                buffer.Map(0, None, Some(&mut data)).ok()?;
                Some((buffer, data.cast()))
            }
        }

        fn upload(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
            self.buffer(size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)
        }

        fn card(&self, size: u64) -> Option<ID3D12Resource> {
            Some(self.buffer(size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?.0)
        }

        fn direct_list(&self) -> Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
            // SAFETY: plain object creation.
            unsafe {
                let allocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list = self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
                Some((allocator, list))
            }
        }

        /// Sends `list` on the direct queue and waits for it on this thread.
        fn run(&mut self, list: &ID3D12GraphicsCommandList) {
            // SAFETY: a closed direct list; the queue and fence are ours.
            unsafe {
                self.direct.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                self.sent += 1;
                self.direct.Signal(&self.fence, self.sent).unwrap();
                self.fence.SetEventOnCompletion(self.sent, self.event).unwrap();
                assert_eq!(WaitForSingleObject(self.event, INFINITE), WAIT_OBJECT_0);
            }
        }
    }

    fn free_slots() -> usize {
        QUEUE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|q| q.as_ref())
            .map_or(0, |q| q.free.len())
    }

    /// Nothing to send and more than a submission may send are turned down
    /// before anything is read or made.
    #[test]
    fn empty_and_oversize_uploads_send_nothing() {
        let Some(warp) = Warp::new() else {
            eprintln!("no WARP adapter; skipped");
            return;
        };
        let small = [0u8; 8];
        let mut upload = |n: u64| warp.upload(n);
        let mut card = |n: u64| warp.card(n);
        let none = [Source {
            data: small.as_ptr(),
            len: 8,
            runs: &[],
        }];
        assert!(unsafe { take(&warp.device, &warp.direct, &none, &mut upload, &mut card) }.is_none());
        let oversize = [(0usize, (MOST + 1) as usize)];
        let huge = [Source {
            data: std::ptr::NonNull::<u8>::dangling().as_ptr(),
            len: u64::MAX,
            runs: &oversize,
        }];
        assert!(unsafe { take(&warp.device, &warp.direct, &huge, &mut upload, &mut card) }.is_none());
        // A run outside the mapping is turned down without being read.
        let outside = [(4usize, 9usize)];
        let bad = [Source {
            data: small.as_ptr(),
            len: 8,
            runs: &outside,
        }];
        assert!(unsafe { take(&warp.device, &warp.direct, &bad, &mut upload, &mut card) }.is_none());
    }

    /// The snapshot arrives whole through the copy queue, the direct queue
    /// reads it byte for byte after its wait, and a slot is reused only once
    /// its submission's plan is given back.
    #[test]
    fn snapshots_arrive_whole_and_slots_return_after_giving_back() {
        let Some(mut warp) = Warp::new() else {
            eprintln!("no WARP adapter; skipped");
            return;
        };
        let first: Vec<u8> = (0..1024u32).map(|i| (i as u8).wrapping_mul(37)).collect();
        let second: Vec<u8> = (0..512u32).map(|i| (i as u8) ^ 0xa5).collect();
        let runs_first = [(3usize, 16usize), (300, 557)];
        let runs_second = [(1usize, 512usize)];
        let sources = [
            Source {
                data: first.as_ptr(),
                len: 1024,
                runs: &runs_first,
            },
            Source {
                data: second.as_ptr(),
                len: 512,
                runs: &runs_second,
            },
        ];
        let made_before = STATS[3].load(Ordering::Relaxed);
        let mut upload = |n: u64| warp.upload(n);
        let mut card = |n: u64| warp.card(n);
        // SAFETY: the vectors live through the copy (the snapshot is taken
        // in the call itself), and the runs lie inside them.
        let plan = unsafe { take(&warp.device, &warp.direct, &sources, &mut upload, &mut card) }.expect("a copy queue");

        // First range at 0 of the bounce buffer, second after it, then the
        // second source: offsets as taken, in the order the caller's copies
        // will read them.
        assert_eq!(plan.runs(0), &[(3usize, 0u64, 13u64), (300, 13, 257)][..]);
        assert_eq!(plan.runs(1), &[(1usize, 270u64, 511u64)][..]);
        assert_eq!(free_slots(), 0, "a slot in the air is not free");

        // The direct queue's copies read the bounce buffer after the wait.
        let Some((a_card, _)) = warp.buffer(1024, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, false)
        else {
            eprintln!("no card buffer; skipped");
            return;
        };
        let Some((b_card, _)) = warp.buffer(512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, false)
        else {
            return;
        };
        let Some((readback, readback_data)) =
            warp.buffer(1024 + 512, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)
        else {
            return;
        };
        let Some((_allocator, list)) = warp.direct_list() else {
            return;
        };
        // SAFETY: live buffers, ranges inside them; the list is ours (fresh
        // from `direct_list`, so it is open and needs no reset).
        unsafe {
            for &(at, from, n) in plan.runs(0) {
                list.CopyBufferRegion(&a_card, at as u64, plan.source(), from, n);
            }
            for &(at, from, n) in plan.runs(1) {
                list.CopyBufferRegion(&b_card, at as u64, plan.source(), from, n);
            }
            list.ResourceBarrier(&[
                crate::host::transition(&a_card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(&b_card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            list.CopyBufferRegion(&readback, 0, &a_card, 0, 1024);
            list.CopyBufferRegion(&readback, 1024, &b_card, 0, 512);
            list.Close().unwrap();
        }
        warp.run(&list);

        // SAFETY: the readback buffer is mapped and the copy has run.
        let bytes = unsafe { std::slice::from_raw_parts(readback_data as *const u8, 1024 + 512) };
        assert_eq!(&bytes[3..16], &first[3..16]);
        assert_eq!(&bytes[300..557], &first[300..557]);
        assert_eq!(&bytes[1024 + 1..1024 + 512], &second[1..512]);
        // Nothing else was touched: no runt bytes beside the runs.
        assert!(bytes[..3].iter().all(|&b| b == 0));
        assert!(bytes[16..300].iter().all(|&b| b == 0));
        assert!(bytes[557..1024].iter().all(|&b| b == 0));
        assert_eq!(bytes[1024], 0);

        // A second submission while the first is in the air gets a slot of
        // its own; the first's is still not free.
        let mut upload = |n: u64| warp.upload(n);
        let mut card = |n: u64| warp.card(n);
        // SAFETY: as above.
        let second_plan = unsafe { take(&warp.device, &warp.direct, &sources, &mut upload, &mut card) }
            .expect("a second copy queue upload");
        assert_eq!(free_slots(), 0);
        assert!(STATS[3].load(Ordering::Relaxed) >= made_before + 2);
        give_back(plan);
        assert_eq!(free_slots(), 1);
        give_back(second_plan);
        assert_eq!(free_slots(), 2);
        // SAFETY: as above.
        let third = unsafe { take(&warp.device, &warp.direct, &sources, &mut upload, &mut card) }
            .expect("a reused slot");
        assert_eq!(free_slots(), 1, "one of the two free slots was taken");
        assert_eq!(STATS[3].load(Ordering::Relaxed), made_before + 2, "no new slot for a size that fits");
        give_back(third);
    }
}
