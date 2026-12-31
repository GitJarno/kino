//! Order-preserving map over jobs, on scoped threads when the `parallel` feature is enabled.

use crate::Error;
use alloc::vec::Vec;

/// Applies `work` to every job and returns the results in job order, or the first error.
///
/// Uses up to `threads` threads; without the `parallel` feature, or with one thread, it is a loop.
pub(crate) fn map<T: Send, R: Send>(
    threads: usize,
    jobs: impl Iterator<Item = T>,
    work: impl Fn(T) -> Result<R, Error> + Sync,
) -> Result<Vec<R>, Error> {
    #[cfg(feature = "parallel")]
    if threads > 1 {
        return threaded(threads, jobs.collect(), work);
    }
    _ = threads;
    let mut results = Vec::new();
    for job in jobs {
        results.push(work(job)?);
    }
    Ok(results)
}

#[cfg(feature = "parallel")]
fn threaded<T: Send, R: Send>(
    threads: usize,
    jobs: Vec<T>,
    work: impl Fn(T) -> Result<R, Error> + Sync,
) -> Result<Vec<R>, Error> {
    use std::{panic::resume_unwind, sync::Mutex, thread};
    let threads = threads.min(jobs.len());
    let queue = Mutex::new(jobs.into_iter().enumerate());
    // The lock is held only while taking a job, so a panicking job cannot poison it.
    let next = || queue.lock().ok()?.next();
    let worker = || {
        core::iter::from_fn(next)
            .map(|(i, job)| (i, work(job)))
            .collect::<Vec<_>>()
    };
    let mut done = thread::scope(|scope| {
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(worker)).collect();
        let results = workers
            .into_iter()
            .map(|w| w.join().unwrap_or_else(|e| resume_unwind(e)));
        results.flatten().collect::<Vec<_>>()
    });
    done.sort_unstable_by_key(|&(i, _)| i);
    done.into_iter().map(|(_, result)| result).collect()
}
