//! Which view-heap slots shaders read (`VICTORY_SLOT_READS=1`; opt-in).
//!
//! Shaders that pick views from the heap by an index they compute store 1
//! at dword `i` of a buffer the host maps (`victory_shader::emit::SLOT_READS`)
//! for each slot `i` they make a handle of (pixel shaders only). Every
//! [`every`] frames the host reads the marks, notes the frame for each
//! marked slot and clears them ([`Reads`]).
//!
//! What it is for: the card held 5.3-5.5 GB of its 5.15 GB budget in the
//! diner of the title's second chapter (runs batch172/173), nearly all of
//! it host copies of textures that heap slots hold. A slot keeps what it
//! views (`descriptor::host::HostHeap::kept`), so the sweep
//! (`resource::let_go_idle`) never lets those copies go, the texture queue
//! is refused, and 50,000-78,000 slots stay null: black and missing faces.
//! With the reads known:
//! - the slots read lately are served first by the texture queue
//!   (`HostHeap::texture_slots_due`);
//! - with `VICTORY_SLOT_EVICT=<frames>`, slots holding a texture view that
//!   no shader read for that many frames are made null again while the
//!   card has no room, and parked in the queue until a shader reads one
//!   (it then reads null once and is due at once). Their host copies are
//!   then the sweep's to let go.
//!
//! shortcut: one buffer for every view heap (the title binds one).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12CommandQueue, ID3D12Fence, ID3D12GraphicsCommandList, ID3D12Resource,
};

use victory_shader::emit::SLOT_STRIDES_COUNT;

/// Since the start: samples taken; marks found; slots made null for want
/// of reads; parked slots woken by a read; draws and dispatches that bound
/// the buffer; slots made on a full card because a shader read them.
pub(crate) static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `VICTORY_SLOT_READS_WHEN_FULL=1`: the texture queue makes the slots read
/// in the latest sample although the card has no room (`draw.rs`).
pub(crate) fn when_full() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var_os("VICTORY_SLOT_READS_WHEN_FULL").is_some_and(|v| v == "1"))
}

/// The marks live in the card's memory (a shader store over PCIe into a
/// buffer the PC maps cost the GPU 12 -> 306 ms a frame in run batch179).
/// Every sample, a copy queue of ours copies them into a read-back buffer
/// and clears them from a buffer of zeros; the next sample reads that copy.
/// (A buffer may be used by several queues at once; a mark that races the
/// clear is made again by the next read.)
struct Reads {
    marks: ID3D12Resource,
    gpu: u64,
    back_data: *const u32,
    copy: std::sync::Mutex<Copier>,
    /// Per slot, the frame (plus one; 0: never) of the sample that last
    /// found it marked.
    last: Vec<AtomicU32>,
}

struct Copier {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    /// The fence value of the copy in flight (0: none yet).
    sent: u64,
    zeros: ID3D12Resource,
    marks: ID3D12Resource,
    back: ID3D12Resource,
}

// SAFETY: device objects any thread may use; the mapping is of a read-back
// buffer read only after the fence says the copy into it is done.
unsafe impl Send for Reads {}
// SAFETY: as above; the copy state is behind its lock.
unsafe impl Sync for Reads {}

/// Whether shaders note their reads (the translator's switch).
pub(crate) fn on() -> bool {
    victory_shader::emit::slot_reads()
}

fn reads() -> Option<&'static Reads> {
    static READS: OnceLock<Option<Reads>> = OnceLock::new();
    READS
        .get_or_init(|| {
            if !on() {
                return None;
            }
            let made = make();
            if made.is_none() {
                tracing::warn!("slot reads: the buffers or the copy queue could not be made; no marks");
            }
            made
        })
        .as_ref()
}

fn make() -> Option<Reads> {
    use windows::Win32::Graphics::Direct3D12::*;
    let host = crate::host::host()?;
    let bytes = u64::from(SLOT_STRIDES_COUNT) * 4;
    let marks = host.uav_buffer(bytes)?;
    crate::host::name(&marks, || "view-heap slots read by shaders".into());
    let back = host.read_back_buffer(bytes)?;
    let (zeros, zero_data) = host.upload_buffer(bytes)?;
    // SAFETY: a fresh mapping of that many bytes.
    unsafe { std::ptr::write_bytes(zero_data, 0, bytes as usize) };
    let mut back_data = std::ptr::null_mut();
    // SAFETY: plain calls on live objects of the device.
    let (queue, allocator, list, fence) = unsafe {
        back.Map(0, None, Some(&mut back_data)).ok()?;
        let queue: ID3D12CommandQueue = host
            .device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
            .ok()?;
        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
        let list: ID3D12GraphicsCommandList =
            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
        list.Close().ok()?;
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        (queue, allocator, list, fence)
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { marks.GetGPUVirtualAddress() };
    tracing::info!(every = every(), evict = ?evict_frames(), "shaders note the view-heap slots they read (VICTORY_SLOT_READS=1)");
    let last = (0..SLOT_STRIDES_COUNT).map(|_| AtomicU32::new(0)).collect();
    let copy = Copier { queue, allocator, list, fence, sent: 0, zeros, marks: marks.clone(), back };
    Some(Reads { marks, gpu, back_data: back_data.cast(), copy: std::sync::Mutex::new(copy), last })
}

impl Copier {
    /// Whether the last copy is done (or none was sent).
    fn done(&self) -> bool {
        // SAFETY: a live fence.
        self.sent == 0 || unsafe { self.fence.GetCompletedValue() } >= self.sent
    }

    /// Copies the marks out and clears them.
    fn send(&mut self, bytes: u64) -> bool {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;
        // SAFETY: the allocator's last list is done (`done`); live objects.
        let ok = unsafe {
            self.allocator.Reset().is_ok() && self.list.Reset(&self.allocator, None).is_ok() && {
                self.list.CopyBufferRegion(&self.back, 0, &self.marks, 0, bytes);
                let barriers = [D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(self.marks.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                            StateAfter: D3D12_RESOURCE_STATE_COPY_DEST,
                        }),
                    },
                }];
                self.list.ResourceBarrier(&barriers);
                // The barrier's reference to the buffer.
                let [b] = barriers;
                let t = std::mem::ManuallyDrop::into_inner(b.Anonymous.Transition);
                drop(std::mem::ManuallyDrop::into_inner(t.pResource));
                self.list.CopyBufferRegion(&self.marks, 0, &self.zeros, 0, bytes);
                self.list.Close().is_ok()
            }
        };
        if !ok {
            return false;
        }
        let Ok(list) = self.list.cast::<ID3D12CommandList>() else {
            return false;
        };
        self.sent += 1;
        // SAFETY: a closed list of this queue's type; a live fence.
        unsafe {
            self.queue.ExecuteCommandLists(&[Some(list)]);
            self.queue.Signal(&self.fence, self.sent).is_ok()
        }
    }
}

/// The buffer's GPU address, for the root UAV (`draw.rs`), and the buffer
/// for the list to hold.
pub(crate) fn address() -> Option<(u64, &'static ID3D12Resource)> {
    reads().map(|r| (r.gpu, &r.marks))
}

/// Frames between samples: `VICTORY_SLOT_READS_EVERY` (30).
pub(crate) fn every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_SLOT_READS_EVERY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(30).max(1)
    })
}

/// `VICTORY_SLOT_EVICT=<frames>`: how long a slot may go unread before it
/// is made null on a full card (none: never).
pub(crate) fn evict_frames() -> Option<u64> {
    static N: OnceLock<Option<u64>> = OnceLock::new();
    *N.get_or_init(|| {
        if !on() {
            return None;
        }
        std::env::var("VICTORY_SLOT_EVICT").ok().and_then(|v| v.trim().parse().ok()).filter(|&n: &u64| n > 0)
    })
}

/// The frame of the first sample (plus one; 0: none yet).
static FIRST: AtomicU64 = AtomicU64::new(0);
/// The frame of the last sample.
static LAST: AtomicU64 = AtomicU64::new(0);

/// Takes a sample if one is due at `frame`: the first `count` slots.
/// Returns whether it did.
pub(crate) fn sample(frame: u64, count: u32) -> bool {
    let Some(r) = reads() else {
        return false;
    };
    let last = LAST.load(Relaxed);
    if FIRST.load(Relaxed) != 0 && frame < last + every() {
        return false;
    }
    let Ok(mut copy) = r.copy.try_lock() else {
        return false;
    };
    if !copy.done() {
        // Looked at again next frame.
        return false;
    }
    LAST.store(frame, Relaxed);
    let _ = FIRST.compare_exchange(0, frame + 1, Relaxed, Relaxed);
    let stamp = (frame as u32).wrapping_add(1).max(1);
    let (mut marked, mut beyond) = (0u64, 0u64);
    if copy.sent > 0 {
        let count = count.min(SLOT_STRIDES_COUNT) as usize;
        // SAFETY: the read-back mapping, written by a copy that is done.
        let back = unsafe { std::slice::from_raw_parts(r.back_data, SLOT_STRIDES_COUNT as usize) };
        for (i, &mark) in back.iter().enumerate() {
            if mark == 0 {
                continue;
            }
            if i < count {
                r.last[i].store(stamp, Relaxed);
                marked += 1;
            } else {
                beyond += 1;
            }
        }
    }
    if !copy.send(u64::from(SLOT_STRIDES_COUNT) * 4) {
        tracing::warn!("slot reads: the copy of the marks could not be sent");
    }
    drop(copy);
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(marked, Relaxed);
    let n = STATS[0].load(Relaxed);
    if n <= 3 || n.is_multiple_of(20) {
        tracing::info!(
            frame,
            marked,
            beyond,
            count,
            bound = STATS[4].load(Relaxed),
            samples = n,
            evicted = STATS[2].load(Relaxed),
            woken = STATS[3].load(Relaxed),
            made_when_full = STATS[5].load(Relaxed),
            "slot reads: view-heap slots shaders read since the last sample"
        );
    }
    true
}

/// Whether heap `heap` (any number naming it) is due an eviction pass at
/// `frame`: every [`every`] frames per heap.
pub(crate) fn evict_due(heap: usize, frame: u64) -> bool {
    static LAST: std::sync::Mutex<Vec<(usize, u64)>> = std::sync::Mutex::new(Vec::new());
    if evict_frames().is_none() {
        return false;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    match last.iter_mut().find(|(h, _)| *h == heap) {
        Some((_, at)) if frame < *at + every() => false,
        Some((_, at)) => {
            *at = frame;
            true
        }
        None => {
            last.push((heap, frame));
            false
        }
    }
}

/// Whether slot `index` was found read within the last `frames` frames
/// before `frame`.
pub(crate) fn read_within(index: u32, frame: u64, frames: u64) -> bool {
    let Some(r) = reads() else {
        return false;
    };
    let stamp = r.last.get(index as usize).map_or(0, |s| s.load(Relaxed));
    stamp != 0 && u64::from((frame as u32).wrapping_add(1).wrapping_sub(stamp)) <= frames
}

/// Whether slot `index` was read in the latest sample.
pub(crate) fn read_lately(index: u32) -> bool {
    on() && read_within(index, LAST.load(Relaxed), 0)
}

/// Whether slot `index` may be made null for want of reads at `frame`:
/// samples have run for the eviction's frames, and none of the samples in
/// that time found it read.
pub(crate) fn unread(index: u32, frame: u64) -> bool {
    let Some(frames) = evict_frames() else {
        return false;
    };
    let first = FIRST.load(Relaxed);
    first != 0 && frame >= first - 1 + frames && !read_within(index, frame, frames)
}
