//! Worker threads for jobs of a few microseconds. One frame is hundreds of such
//! jobs, too short to wake a thread for each, so the workers stay awake for the
//! length of a frame and sleep in between.

use std::hint::spin_loop;
use std::ptr::null_mut;
use std::sync::Arc;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize};
use std::thread::{self, JoinHandle};

type Call = unsafe fn(*const (), usize);

struct Shared {
    /// Job number, part count and next unclaimed part, in 32, 16 and 16 bits.
    /// Claiming a part is one compare-and-swap, which fails if the job changed.
    state: AtomicU64,
    done: AtomicUsize,
    /// The current job: a closure and the function that calls it.
    closure: AtomicPtr<()>,
    call: AtomicPtr<()>,
    awake: AtomicBool,
    stop: AtomicBool,
}

impl Shared {
    /// Runs one part of the current job, if any is left.
    fn run_part(&self) -> bool {
        let state = self.state.load(Acquire);
        let (parts, part) = (state >> 16 & 0xffff, state & 0xffff);
        if part >= parts {
            return false;
        }
        let closure = self.closure.load(Relaxed);
        let call = self.call.load(Relaxed);
        if self
            .state
            .compare_exchange(state, state + 1, AcqRel, Relaxed)
            .is_ok()
        {
            // SAFETY: the part was still unclaimed, so `run` is still waiting for
            // it: both pointers are that job's, and the closure is alive.
            unsafe {
                let call = std::mem::transmute::<*mut (), Call>(call);
                call(closure, part as usize);
            }
            self.done.fetch_add(1, Release);
        }
        true
    }

    fn work(&self) {
        while !self.stop.load(Acquire) {
            if !self.awake.load(Acquire) {
                thread::park();
            } else if !self.run_part() {
                spin_loop();
            }
        }
    }
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    /// `threads` counts the calling thread.
    pub fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared {
            state: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            closure: AtomicPtr::new(null_mut()),
            call: AtomicPtr::new(null_mut()),
            awake: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        });
        let workers = (1..threads)
            .map(|_| {
                let shared = shared.clone();
                thread::spawn(move || shared.work())
            })
            .collect();
        Self { shared, workers }
    }

    /// Keeps the workers awake until the result is dropped.
    pub fn wake(&mut self) -> Awake<'_> {
        self.shared.awake.store(true, Release);
        self.workers.iter().for_each(|w| w.thread().unpark());
        Awake(self)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Release);
        for worker in self.workers.drain(..) {
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}

pub struct Awake<'p>(&'p mut Pool);

impl Awake<'_> {
    /// Calls `job` once for each number below `parts`, spread over the threads.
    pub fn run<F: Fn(usize) + Sync>(&mut self, parts: usize, job: F) {
        /// A part that never finishes would leave `run` waiting forever.
        struct AbortOnPanic;
        impl Drop for AbortOnPanic {
            fn drop(&mut self) {
                if thread::panicking() {
                    std::process::abort();
                }
            }
        }
        unsafe fn call<F: Fn(usize)>(job: *const (), part: usize) {
            let _guard = AbortOnPanic;
            // SAFETY: `job` is the closure of type F that `run` stored.
            unsafe { (*job.cast::<F>())(part) }
        }

        assert!(parts < 1 << 16);
        if self.0.workers.is_empty() {
            return (0..parts).for_each(job);
        }
        let shared = &*self.0.shared;
        shared.done.store(0, Relaxed);
        shared
            .closure
            .store((&raw const job).cast_mut().cast(), Relaxed);
        shared.call.store(call::<F> as Call as *mut (), Relaxed);
        let number = (shared.state.load(Relaxed) >> 32) + 1;
        shared
            .state
            .store(number << 32 | (parts as u64) << 16, Release);

        while shared.run_part() {}
        let mut spins = 0;
        while shared.done.load(Acquire) < parts {
            spins += 1;
            if spins < 10_000 {
                spin_loop();
            } else {
                thread::yield_now(); // more threads than free cores
            }
        }
    }
}

impl Drop for Awake<'_> {
    fn drop(&mut self) {
        self.0.shared.awake.store(false, Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_part_runs_exactly_once() {
        for threads in [1, 2, 4, 16] {
            let mut pool = Pool::new(threads);
            for frame in 0..50 {
                let mut awake = pool.wake();
                for job in 0..100 {
                    let parts = (frame + job) % 37;
                    let hits: Vec<_> = (0..parts).map(|_| AtomicUsize::new(0)).collect();
                    awake.run(parts, |i| {
                        hits[i].fetch_add(1, Relaxed);
                    });
                    assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
                }
            }
        }
    }
}
