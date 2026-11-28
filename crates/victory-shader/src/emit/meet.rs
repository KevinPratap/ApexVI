//! Console waves of a multi-wave thread group meeting on their own
//! ([`with_pair_meetings`]): a group of 128 or 256 threads is several console
//! waves, and the console lets each wave take its branches and loops its own
//! way, so a group barrier the translation adds (between the two host waves of
//! a console wave) would wait for threads that took another way.
//!
//! The meeting is an LDS counter per console wave that its 64 lanes count up
//! and wait on (spinning, bounded): the host has no barrier for part of a
//! group. From VIctory-NVIDIA (trustno1-coder/VIctory-NVIDIA) 4f4970974f and
//! 89cfae291b.

use super::{Attr, Bin, Fields, Inst, Lower, NULL, Operand, Reg, Rmw, Term, Val, Value, pred};

thread_local! {
    /// See [`with_pair_meetings`].
    pub(super) static PAIR_MEETINGS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// LDS dwords a host thread group has (D3D12: 32 KiB).
pub(super) const HOST_LDS_DWORDS: u32 = 8192;

/// Polls of a meeting's counter before a host wave goes on without its partner
/// ([`Lower::meet`]): a partner that never comes (lanes cut out of a loop at
/// [`super::LOOP_LIMIT`]) costs wrong values, not a hung card. A poll is
/// a few hundred nanoseconds; the partner, in the same group on the same unit,
/// is at most a memory fetch behind.
const MEETING_POLLS: u32 = 1 << 12;

/// Runs `f` with the two host waves of each console wave meeting on their own
/// ([`Lower::meet`]) in console wave64 programs on 32-lane hosts whose thread
/// group holds several console waves, instead of with the whole group. Every
/// console wave of such a group takes its wave-wide branches
/// ([`crate::structure::structure_wide`]) its own way, as the console does: a
/// group barrier inside one would wait for threads that took the other way.
/// Groups of whole console waves only.
pub(in crate::emit) fn with_pair_meetings<R>(f: impl FnOnce() -> R) -> R {
    let was = PAIR_MEETINGS.replace(true);
    let r = f();
    PAIR_MEETINGS.set(was);
    r
}

impl<'a> Lower<'a> {
    /// With console waves meeting on their own: the ballots of the lane masks
    /// `inst` reads as numbers, and "some lane" of the SCC it reads, exchanged
    /// before its own code is lowered. Their meetings start new blocks
    /// ([`Self::meet`]), and an instruction's code goes on in the block it began
    /// in; made here, its code finds them made. What fails here fails again, and
    /// is told, where the instruction reads it.
    pub(super) fn exchange_first(&mut self, inst: &Inst) {
        let needs = super::NEEDS.with_borrow(|n| n.clone());
        let st = self.x.st;
        let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
        let ops: Vec<Operand> = match &inst.fields {
            Fields::Sop { src, .. } => src.clone(),
            Fields::Valu(v) => v.src.clone(),
            _ => Vec::new(),
        };
        for op in ops {
            let Operand::Scalar { code, .. } = op else { continue };
            if code == NULL {
                continue;
            }
            for c in [code, code + 1] {
                if let Some(v) = inst.read(Reg::S(c)).filter(|&v| is_mask(v)) {
                    let lo = st.highs.get(&v).copied().unwrap_or(v);
                    if !self.ballots.contains_key(&lo) {
                        let _ = self.mask_dword(v);
                    }
                }
            }
        }
        if let Some(v) = inst.read(Reg::Scc)
            && st.scc_some.contains_key(&v)
            && matches!(self.vals.get(&v), None | Some(Val::Missing(_)))
            && let Ok(x) = self.scc_some(v)
        {
            self.vals.insert(v, Val::Bit(x));
        }
        super::NEEDS.with_borrow_mut(|n| *n = needs);
    }

    /// The two host waves of this thread's console wave meet: what either wrote
    /// to LDS before is seen by both after. A group barrier with an LDS fence;
    /// with [`with_pair_meetings`], the console wave's own meeting: each of its
    /// 64 lanes counts itself in on the console wave's LDS counter and waits
    /// (polling, at most [`MEETING_POLLS`] times) until the count reaches the
    /// next multiple of 64. The code after it is in a new block
    /// ([`Lower::cur`]).
    pub(super) fn meet(&mut self) {
        let Some(first) = self.pairs else {
            let c = self.cur;
            self.group_sync(c);
            return;
        };
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let fence = self.s.m.i32(8);
        let head = self.cur;
        self.s.op(head, "barrier", Attr::NoDuplicate, void, 80, &[fence]);
        if super::super::group_sync() == 0 {
            return;
        }
        let index = match self.meeting {
            Some(v) => v,
            None => {
                let e = self.s.entry;
                let thread = self.console_thread();
                let six = self.s.m.i32(6);
                let wave = self.s.m.bin(e, Bin::LShr, thread, six);
                let base = self.s.m.i32(first);
                let v = self.s.m.bin(e, Bin::Add, base, wave);
                self.meeting = Some(v);
                v
            }
        };
        let lds = self.s.lds();
        let ptr = self.s.m.element(head, lds, index);
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let old = self.s.m.atomic(head, Rmw::Add, ptr, one);
        let (low, k64) = (self.s.m.i32(!63u32), self.s.m.i32(64));
        let base = self.s.m.bin(head, Bin::And, old, low);
        let target = self.s.m.bin(head, Bin::Add, base, k64);
        let (wait, done) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(head, Term::Br(wait));
        let n = self.s.m.phi(wait, i32t);
        let now = self.s.m.atomic(wait, Rmw::Add, ptr, zero);
        let short = self.s.m.bin(wait, Bin::Sub, now, target);
        let early = self.s.m.cmp(wait, pred::SLT, short, zero);
        let n1 = self.s.m.bin(wait, Bin::Add, n, one);
        let limit = self.s.m.i32(MEETING_POLLS);
        let more = self.s.m.cmp(wait, pred::IULT, n1, limit);
        let again = self.s.m.bin(wait, Bin::And, early, more);
        self.s.m.terminate(wait, Term::CondBr(again, wait, done));
        self.s.m.set_phi(n, vec![(zero, head), (n1, wait)]);
        self.cur = done;
        self.s.op(done, "barrier", Attr::NoDuplicate, void, 80, &[fence]);
    }
}
