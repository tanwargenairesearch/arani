//! What a model and its drafter offer the engine: a model runs tokens through its layers into a
//! per-sequence state (`SeqState`: a KV cache, recurrent state, or both), and a drafter guesses
//! the tokens after an anchor for one verify forward to judge (spec.rs). Dispatch is static: the
//! speculative loop is generic over `M: Model, D: Drafter<M>`, and each model keeps its own
//! concrete types and kernels.
//!
//! Positions: a state that `len()` is n holds positions 0 .. n, the tokens `tokens()`. A forward
//! of t tokens runs them at positions n .. n + t and leaves the state holding n + t.

use anyhow::Result;
use mtl::{Batch, Buffer};

use crate::KvType;

/// Something that reads a model's hidden states while a forward runs: a drafter's context (the
/// DFlash drafter's, Muse's). Per chunk of a forward, the model copies the outputs of `layers()`
/// side by side into `buffer()` rows, lets the tap encode its own work on them into the chunk's
/// command buffer, and reports when the chunk ran. `M` is the model, whose kernels and settings
/// the tap's work may run through.
pub trait Tap<M: ?Sized> {
    /// The tap points it reads, as the model numbers them (Muse: the layer outputs 0 .. num_layers;
    /// a model may add its final-norm output as index num_layers).
    fn layers(&self) -> &[usize];
    /// Row r of a chunk holds token r's values at layers() side by side, each point as wide as
    /// the model documents for it (Muse: hidden; a multi-stream residual is wider): at least chunk
    /// x the sum of those widths floats.
    fn buffer(&self) -> &Buffer<f32>;
    /// Whether it reads the chunk of t tokens at positions pos0 ..
    fn wants(&self, pos0: usize, t: usize) -> bool;
    /// Encodes its work on the chunk's rows of buffer() into `b`, after the model's own (only if
    /// wants() said yes).
    fn encode(&mut self, m: &M, b: &mut Batch, pos0: usize, t: usize);
    /// The chunk `ids` at pos0 .. ran; `read`: wants() said yes, so encode() ran with it.
    fn ran(&mut self, pos0: usize, ids: &[u32], read: bool);
    /// The model's state now holds `prefix` and the next forward continues it (a prefill that
    /// reused part of what the state held).
    fn rewind(&mut self, prefix: &[u32]);
}

/// One sequence's state in a model: KV per position (full or in rings), recurrent states, or both.
pub trait SeqState {
    /// A copy of the state at its length, kept off the GPU, to start other states from.
    type Snap;

    /// Positions held: the next forward runs at len().
    fn len(&self) -> usize;
    /// Positions it can hold at most: forwards past this fail.
    fn max_len(&self) -> usize;
    /// The tokens at positions 0 .. len().
    fn tokens(&self) -> &[u32];
    /// Bytes of state it holds (its buffers, at their allocated size).
    fn bytes(&self) -> usize;
    /// Saves what a later prefill needs to rewind to len() when it could not otherwise: for KV, the
    /// sliding-window rings (global layers keep every position); for recurrent state, the state and
    /// its convolution tail at len(). One checkpoint is kept; a rewind before it drops it.
    fn checkpoint(&mut self);
    /// After a verify forward and the accept decision: keep positions 0 .. keep (at most the
    /// verify's last row), forget the rest. For KV, a truncate (the rejected rows' slots are
    /// rewritten before anything reads them, as a step writes at most a chunk past `keep`). For
    /// recurrent state, the state after row keep - 1, computed from what the verify kept.
    fn commit(&mut self, keep: usize);
    /// A copy of the state as it is now.
    fn snapshot(&self) -> Self::Snap;
    /// Puts a snapshot's state in this one (of the same shape); its checkpoint is dropped.
    fn restore(&mut self, s: &Self::Snap) -> Result<()>;
}

/// A model the engine runs: its forward, prefill with reuse, and the sequence state they work on.
pub trait Model {
    type State: SeqState;

    /// A short name for logs and reports.
    fn name(&self) -> &str;
    /// Logits per row.
    fn vocab(&self) -> usize;
    /// The tokens that end a reply.
    fn eos(&self) -> &[u32];
    /// The longest forward it runs in one go (longer ones run in chunks of this); read live, as a
    /// model may let it be changed after load. A speculative step's verify stays under it.
    fn chunk(&self) -> usize;

    /// An empty state for up to `max_len` positions, KV stored as `kv`.
    fn new_state(&self, max_len: usize, kv: KvType) -> Self::State;
    /// How many tokens of `ids` `prefill` would keep from `st` (it runs the rest), without running
    /// anything. For KV in rings, as far as the rings (or the checkpoint) still reach; for
    /// recurrent state, len() or a saved state at or before the common prefix.
    fn reusable(&self, st: &Self::State, ids: &[u32]) -> usize;
    /// The same for a state just restored from `s`.
    fn reusable_from(&self, s: &<Self::State as SeqState>::Snap, ids: &[u32]) -> usize;
    /// Makes `st` hold as long a prefix of `ids` as it can reuse (rewinding KV, or going back to a
    /// checkpoint), runs the rest, and returns the last token's logits and the tokens reused.
    /// `tap` reads the hidden states of the tokens it runs (and is told the prefix it kept).
    fn prefill(&self, st: &mut Self::State, ids: &[u32], tap: Option<&mut dyn Tap<Self>>) -> Result<(Vec<f32>, usize)>;
    /// Runs `ids` at positions st.len() .., adds them to the state (KV appended, recurrent state
    /// advanced), and returns float32 logits: for every token if `all`, else for the last one.
    /// Runs in chunks of chunk(); `tap` reads the hidden states.
    fn forward(&self, ids: &[u32], st: &mut Self::State, all: bool, tap: Option<&mut dyn Tap<Self>>) -> Result<Vec<f32>>;

    /// GPU seconds spent in forwards so far.
    fn gpu_seconds(&self) -> f64;
    /// Bytes of weights.
    fn weight_bytes(&self) -> usize;
    /// Of weight_bytes(), what is read in place from the mapped checkpoint rather than copied.
    fn mapped_bytes(&self) -> usize;
    /// Tables computed from the weights at load (process memory on top of the weights).
    fn derived_bytes(&self) -> usize;
}

/// A drafter's own per-sequence state (DFlash: its context K/V in a ring).
pub trait DraftState {
    /// A copy of the state, kept beside the target's snapshot (a server's snapshot pairs): a
    /// drafter whose state can't be rebuilt from the target's (an MTP layer's own KV over the
    /// whole sequence) keeps it here; DFlash keeps nothing (`()`).
    type Snap;

    /// Positions it has context for (in step with the target's state between steps).
    fn len(&self) -> usize;
    /// Bytes of state it holds.
    fn bytes(&self) -> usize;
    /// Forgets everything: the next forward that feeds it starts it over.
    fn reset(&mut self);
    /// A copy of the state as it is now.
    fn snapshot(&self) -> Self::Snap;
    /// Puts a snapshot's state in this one, to go with the target state restored from its pair
    /// (DFlash: a reset, as before snapshots had drafter halves).
    fn restore(&mut self, s: &Self::Snap) -> Result<()>;
}

/// A state's contents in logical order, for tests that compare two states (after a rollback
/// against a twin that decoded plainly): named parts (KV by position with ring layouts undone,
/// recurrent states, pooled keys, a drafter's own KV), 16-bit values widened to f32. Test-only;
/// each model implements it for its own state types.
pub trait StateDump {
    fn dump(&self) -> Vec<(String, Vec<f32>)>;
}

/// A drafter for model `M`: guesses the tokens after an anchor, for one verify forward of `M` to
/// judge (spec.rs).
pub trait Drafter<M: Model> {
    type State: DraftState;
    /// The tap through which it reads `M`'s hidden states while `M` runs (prefill, and each step's
    /// verify).
    type Context<'a>: Tap<M>
    where
        Self: 'a;

    /// An empty state.
    fn new_state(&self) -> Self::State;
    /// A tap for `M`'s forward that adds the tokens it runs to `st`, skipping chunks that end at
    /// or before position `from` (a long prompt needs only the tail context_window() reads).
    fn context<'a>(&'a self, st: &'a mut Self::State, from: usize) -> Self::Context<'a>;
    /// How much of the prompt's tail it reads (DFlash: its sliding window): a prefill passes
    /// `from` = prompt length - this to context().
    fn context_window(&self) -> usize;
    /// k guesses for positions pos + 1 .. pos + k, given `anchor` at `pos` (the target's length,
    /// not yet run through it). `target` is the target model's state, for a drafter that attends
    /// over it; `st` is mutable for one that writes its own state while drafting (an MTP chain's KV,
    /// a carried hidden state).
    fn propose(&self, m: &M, target: &M::State, st: &mut Self::State, anchor: u32, pos: usize, k: usize) -> Result<Vec<u32>>;
    /// After the verify and the accept decision: the target now holds `keep` positions (its
    /// `commit(keep)` ran first) and `next` is the new anchor. The verify's rows that the Context
    /// captured are still in `st`. DFlash: truncate its context to `keep`. A drafter with KV of its
    /// own recomputes it over the kept rows here; one that carries a hidden state keeps row keep - 1.
    fn commit(&self, m: &M, target: &M::State, st: &mut Self::State, keep: usize, next: u32) -> Result<()>;
    /// The most drafts one propose() returns (DFlash: its block - 1).
    fn max_drafts(&self) -> usize;
    /// GPU seconds spent drafting so far.
    fn gpu_seconds(&self) -> f64;
    /// Bytes of its own weights (not the target's it shares).
    fn weight_bytes(&self) -> usize;
    /// Of weight_bytes(), what is read in place from the mapped checkpoint rather than copied.
    fn mapped_bytes(&self) -> usize;
}
