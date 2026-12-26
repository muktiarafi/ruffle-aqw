//! AQW build: the threads that help with a picture (rayon's global pool).
//!
//! Left to itself, rayon starts a thread for every logical processor. On a big processor that
//! is too many for the small pieces of a picture: waking 32 threads and moving the pieces
//! between them costs more than it saves, and every thread keeps pages of its own in the
//! allocator. Measured with 32 of them, a room with 60 players (medians of 5 and 7 runs):
//!
//! | threads | pictures a second | memory | the room's longest first picture |
//! |--------:|------------------:|-------:|---------------------------------:|
//! |      32 |               116 | 572 MB |                           133 ms |
//! |      16 |               118 | 572 MB |                           133 ms |
//! |      10 |               123 | 523 MB |                           139 ms |
//! |       8 |               125 | 506 MB |                           153 ms |
//!
//! Limited to 4 cores with 8 threads, every one of the 8 still helps (4 are 14 % slower in a
//! crowd), so smaller processors keep one for each.

use std::sync::Once;

const MOST: usize = 10;

/// Sets the pool up. To be called before it is first used. (`RAYON_NUM_THREADS` wins.)
pub(crate) fn start() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let processors = std::thread::available_parallelism().map_or(1, |n| n.get());
        if processors > MOST && std::env::var_os("RAYON_NUM_THREADS").is_none() {
            // (An error: this process has a pool already. That one is used, then.)
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(MOST)
                .thread_name(|i| format!("picture-{i}"))
                .build_global();
        }
    });
}

/// Runs `f` once on every one of these threads and waits for all of them. For the allocator: a
/// thread's freed memory can only be given back by that thread.
pub fn on_every_worker(f: impl Fn() + Sync) {
    rayon::broadcast(|_| f());
}

/// The same, without waiting: each worker runs `f` when it is next free.
pub fn on_every_worker_later(f: impl Fn() + Send + Sync + 'static) {
    rayon::spawn_broadcast(move |_| f());
}
