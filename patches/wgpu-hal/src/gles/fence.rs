use alloc::{sync::Arc, vec::Vec};
use core::sync::atomic::Ordering;
use parking_lot::RwLock;

use glow::HasContext;

use crate::AtomicFenceValue;

#[derive(Debug)]
struct GLFence {
    // Since a fence can be `Copy`ed, there can exist some
    // cases where a fence could be destroyed while something
    // else is still using it. Therefore, while a function is
    // using this fence (and doesn't keep pending read locked),
    // it should clone the `Arc` to show it needs this to
    // stay alive.
    //
    // The arc should not be kept after a function has finished
    sync: Arc<glow::Fence>,
    value: crate::FenceValue,
}

#[derive(Debug)]
pub struct Fence {
    last_completed: AtomicFenceValue,
    pending: RwLock<Vec<GLFence>>,
    fence_behavior: wgt::GlFenceBehavior,
}

impl crate::DynFence for Fence {}

/// AQW build (Turu): how a [`Fence::wait`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Waited {
    Signalled,
    TimedOut,
    /// Waiting longer won't help: the value was never signalled, or the driver refused the wait.
    Failed,
}

/// AQW build (Turu): the longest one wait for the GPU keeps the context's lock, in nanoseconds
/// (see [`wait_in_slices`]). Over 1 ms, so that parking_lot hands the lock to a thread waiting
/// for it rather than let this one take it straight back.
const WAIT_SLICE_NS: u32 = 2_000_000;

/// AQW build (Turu): waits up to `timeout_ns` by calling `wait` with at most [`WAIT_SLICE_NS`]
/// at a time. `wait` locks the context itself, so other threads get it between the slices.
///
/// One wait used to hold the lock to its end: with the GPU over a second behind, the present
/// thread's wait for an old frame (2 s at most) could outlast the second another thread waited
/// for the lock on Windows, a panic ("Could not lock adapter context") with nothing deadlocked.
/// A wait that ends within its first slice locks once, as before. (A thread inside EGL's
/// `AdapterContext::hold` keeps the lock between the slices too.)
///
/// `elapsed_ns` is the time since the wait began.
pub(super) fn wait_in_slices(
    timeout_ns: u32,
    elapsed_ns: impl Fn() -> u128,
    mut wait: impl FnMut(u32) -> Waited,
) -> bool {
    let mut left = timeout_ns;
    loop {
        match wait(left.min(WAIT_SLICE_NS)) {
            Waited::Signalled => return true,
            Waited::Failed => return false,
            Waited::TimedOut => {}
        }
        left = u128::from(timeout_ns)
            .saturating_sub(elapsed_ns())
            .try_into()
            .unwrap_or(0);
        if left == 0 {
            return false;
        }
    }
}

#[cfg(send_sync)]
unsafe impl Send for Fence {}
#[cfg(send_sync)]
unsafe impl Sync for Fence {}

impl Fence {
    pub fn new(options: &wgt::GlBackendOptions) -> Self {
        Self {
            last_completed: AtomicFenceValue::new(0),
            pending: RwLock::new(Vec::new()),
            fence_behavior: options.fence_behavior,
        }
    }

    pub fn signal(
        &self,
        gl: &glow::Context,
        value: crate::FenceValue,
    ) -> Result<(), crate::DeviceError> {
        if self.fence_behavior.is_auto_finish() {
            self.last_completed.store(value, Ordering::Release);
            return Ok(());
        }

        let sync = unsafe { gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0) }
            .map_err(|_| crate::DeviceError::OutOfMemory)?;
        self.pending.write().push(GLFence {
            sync: Arc::new(sync),
            value,
        });

        Ok(())
    }

    pub fn satisfied(&self, value: crate::FenceValue) -> bool {
        self.last_completed.load(Ordering::Acquire) >= value
    }

    pub fn get_latest(&self, gl: &glow::Context) -> crate::FenceValue {
        let mut max_value = self.last_completed.load(Ordering::Acquire);

        if self.fence_behavior.is_auto_finish() {
            return max_value;
        }

        let pending = self.pending.read();

        for gl_fence in pending.iter() {
            if gl_fence.value <= max_value {
                // We already know this was good, no need to check again
                continue;
            }
            // We have pending `read` locked, so we shouldn't have to clone it.
            let status = unsafe { gl.get_sync_status(*gl_fence.sync) };
            if status == glow::SIGNALED {
                max_value = gl_fence.value;
            } else {
                // Anything after the first unsignalled is guaranteed to also be unsignalled
                break;
            }
        }

        // Track the latest value, to save ourselves some querying later
        self.last_completed.fetch_max(max_value, Ordering::AcqRel);

        max_value
    }

    pub fn maintain(&self, gl: &glow::Context) {
        if self.fence_behavior.is_auto_finish() {
            return;
        }

        let latest = self.get_latest(gl);
        let mut pending = self.pending.write();
        pending.retain_mut(|gl_fence| {
            if gl_fence.value > latest {
                true
            } else if let Some(fence) = Arc::get_mut(&mut gl_fence.sync) {
                unsafe {
                    gl.delete_sync(*fence);
                }
                false
            } else {
                // Another function is currently using this value. In general, these should finish
                // very quickly (for wait because the fence should already be signaled, an all
                // others are just fast), but submit should be very fast, so we shouldn't block on
                // this.
                true
            }
        });
    }

    /// AQW build (Turu): says how the wait ended, for [`wait_in_slices`].
    pub(super) fn wait(
        &self,
        gl: &glow::Context,
        wait_value: crate::FenceValue,
        timeout_ns: u32,
    ) -> Waited {
        let last_completed = self.last_completed.load(Ordering::Acquire);

        if self.fence_behavior.is_auto_finish() {
            return if last_completed >= wait_value {
                Waited::Signalled
            } else {
                Waited::Failed
            };
        }

        // We already know this fence has been signalled to that value. Return signalled.
        if last_completed >= wait_value {
            return Waited::Signalled;
        }

        let pending = self.pending.read();

        // Find a matching fence
        let gl_fence = pending.iter().find(|gl_fence| gl_fence.value >= wait_value);

        let Some(gl_fence) = gl_fence else {
            log::warn!("Tried to wait for {wait_value} but that value has not been signalled yet");
            return Waited::Failed;
        };

        // clone to show we're using the fence
        let sync = gl_fence.sync.clone();
        let fence_value = gl_fence.value;

        drop(pending);

        let status = unsafe {
            gl.client_wait_sync(
                *sync,
                glow::SYNC_FLUSH_COMMANDS_BIT,
                timeout_ns.min(i32::MAX as u32) as i32,
            )
        };

        drop(sync);

        let waited = match status {
            glow::ALREADY_SIGNALED | glow::CONDITION_SATISFIED => Waited::Signalled,
            glow::TIMEOUT_EXPIRED => Waited::TimedOut,
            glow::WAIT_FAILED => Waited::Failed,
            _ => {
                log::warn!("Unexpected result from client_wait_sync: {status}");
                Waited::Failed
            }
        };

        if waited == Waited::Signalled {
            self.last_completed.fetch_max(fence_value, Ordering::AcqRel);
        }

        waited
    }

    pub fn destroy(self, gl: &glow::Context) {
        if self.fence_behavior.is_auto_finish() {
            return;
        }

        for gl_fence in self.pending.into_inner() {
            unsafe {
                gl.delete_sync(
                    Arc::into_inner(gl_fence.sync)
                        .expect("A function has failed to drop all its references to this"),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    /// Runs a wait against a GPU that finishes at `done_at`, with a clock the waits move on.
    /// Returns whether it was signalled, the time it took, the longest single wait and how many
    /// there were.
    fn run(timeout: u32, done_at: u32) -> (bool, u32, u32, u32) {
        let now = Cell::new(0);
        let waits = Cell::new(0);
        let longest = Cell::new(0);
        let signalled = wait_in_slices(
            timeout,
            || u128::from(now.get()),
            |slice| {
                waits.set(waits.get() + 1);
                longest.set(longest.get().max(slice));
                let end = now.get() + slice;
                if done_at <= end {
                    now.set(now.get().max(done_at));
                    Waited::Signalled
                } else {
                    now.set(end);
                    Waited::TimedOut
                }
            },
        );
        (signalled, now.get(), longest.get(), waits.get())
    }

    #[test]
    fn a_long_wait_never_keeps_the_lock_past_a_slice() {
        let (signalled, took, longest, _) = run(2_000_000_000, 1_500_000_001);
        assert!(signalled);
        assert_eq!(took, 1_500_000_001);
        assert_eq!(longest, WAIT_SLICE_NS);
    }

    #[test]
    fn a_wait_ends_at_its_timeout() {
        let timeout = 2 * WAIT_SLICE_NS + 1;
        assert_eq!(run(timeout, u32::MAX), (false, timeout, WAIT_SLICE_NS, 3));
    }

    #[test]
    fn without_a_timeout_it_only_looks_once() {
        assert_eq!(run(0, 1), (false, 0, 0, 1));
        assert_eq!(run(0, 0), (true, 0, 0, 1));
    }

    #[test]
    fn a_failed_wait_is_not_tried_again() {
        let mut waits = 0;
        let signalled = wait_in_slices(
            2_000_000_000,
            || 0,
            |_| {
                waits += 1;
                Waited::Failed
            },
        );
        assert!(!signalled);
        assert_eq!(waits, 1);
    }

    /// With the context's kind of lock and a GPU that never finishes: another thread gets the lock
    /// while the wait goes on.
    #[test]
    fn another_thread_gets_the_lock_during_a_wait() {
        use core::time::Duration;
        use std::{sync::mpsc, thread, time::Instant};

        let context = parking_lot::Mutex::new(());
        let (waiting, begun) = mpsc::channel();
        thread::scope(|scope| {
            let wait = scope.spawn(|| {
                let start = Instant::now();
                let signalled = wait_in_slices(
                    1_000_000_000,
                    || start.elapsed().as_nanos(),
                    |slice| {
                        let _gl = context.lock();
                        let _ = waiting.send(());
                        thread::sleep(Duration::from_nanos(slice.into()));
                        Waited::TimedOut
                    },
                );
                assert!(!signalled);
            });
            begun.recv().expect("the wait has the lock");
            let gl = context.try_lock_for(Duration::from_millis(500));
            assert!(gl.is_some() && !wait.is_finished());
            drop(gl);
        });
    }
}
