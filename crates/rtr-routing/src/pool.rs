//! Dedicated `rayon` thread-pool wrapper isolating routing CPU work from ML
//! inference and feed ingestion pools (plan §6).

use crate::error::{Result, RoutingError};

/// Isolated thread pool dedicated to routing queries (`/api/route`).
///
/// Keeping this separate from the inference pool prevents ~900 ms ML batches
/// from stalling interactive routing latency.
#[derive(Debug)]
pub struct RoutingPool {
    pool: rayon::ThreadPool,
    num_threads: usize,
}

impl RoutingPool {
    /// Builds a dedicated routing pool with the requested number of worker threads.
    /// Passing `0` defaults to `available_parallelism` clamped to `1..=8`.
    pub fn new(num_threads: usize) -> Result<Self> {
        let threads = if num_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 8))
                .unwrap_or(2)
        } else {
            num_threads
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("rtr-routing-{i}"))
            .build()
            .map_err(|e| RoutingError::ThreadPool(e.to_string()))?;
        Ok(Self {
            pool,
            num_threads: threads,
        })
    }

    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Runs a routing closure strictly inside this isolated thread pool.
    pub fn install<OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce() -> R + Send,
        R: Send,
    {
        self.pool.install(op)
    }

    /// Maps `op` over `items` in parallel on this isolated thread pool,
    /// preserving input order deterministically.
    pub fn map_parallel<T, U, F>(&self, items: Vec<T>, op: F) -> Vec<U>
    where
        T: Send,
        U: Send,
        F: Fn(T) -> U + Sync + Send,
    {
        use rayon::prelude::*;
        self.pool
            .install(|| items.into_par_iter().map(op).collect())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn routing_pool_isolates_execution() {
        let pool = RoutingPool::new(2).unwrap();
        assert_eq!(pool.num_threads(), 2);
        let sum: i32 = pool.install(|| (1..=100).into_par_iter().sum());
        assert_eq!(sum, 5050);
        let thread_name = pool.install(|| {
            std::thread::current()
                .name()
                .unwrap_or_default()
                .to_string()
        });
        assert!(
            thread_name.starts_with("rtr-routing-"),
            "unexpected thread name: {thread_name}"
        );
        let mapped = pool.map_parallel(vec![3, 1, 4, 1, 5], |x| x * 10);
        assert_eq!(mapped, vec![30, 10, 40, 10, 50]);
    }
}
