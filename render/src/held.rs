//! AQW build: draws into bitmaps that wait for their shapes (see `ruffle_core`'s
//! `deferred_shapes::DrawScope`).
//!
//! A script's `BitmapData.draw` is normally handed to the backend at once. One with many new
//! shapes is held instead: its shapes are made on the other cores while the script goes on,
//! and it's handed over, in its turn, before anything that could tell: a backend that says it
//! `holds_draws` calls `let_go` at the start of everything that reads or writes a texture that
//! exists. Whoever holds draws lets go of them at the end of the update as well.
use crate::backend::RenderBackend;
use std::cell::Cell;

type LetGo = fn(&mut dyn RenderBackend);

thread_local! {
    static HELD: Cell<Option<LetGo>> = const { Cell::new(None) };
}

/// Something is held on this thread from now on; `let_go` hands it over.
pub fn hold(let_go: LetGo) {
    HELD.set(Some(let_go));
}

/// Hands over what is held on this thread, if anything is.
#[inline]
pub fn let_go(renderer: &mut dyn RenderBackend) {
    if let Some(let_go) = HELD.take() {
        let_go(renderer);
    }
}

/// Nothing is held any more (it was thrown away).
pub fn forget() {
    HELD.set(None);
}

pub fn any() -> bool {
    HELD.get().is_some()
}
