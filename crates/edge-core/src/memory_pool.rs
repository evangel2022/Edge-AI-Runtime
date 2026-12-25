// SPDX-License-Identifier: Apache-2.0
use crate::allocator::{Allocation, AllocationRecycler, Allocator};
use crate::error::{Error, Result};
use std::sync::{Arc, Mutex, MutexGuard};

const ALIGNMENT: usize = 64;

/// Point-in-time accounting for a [`MemoryPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolStats {
    /// Successful allocation requests, including cache hits.
    pub allocations: u64,
    /// New buffers reserved from the system allocator.
    pub reservations: u64,
    /// Requests served by a previously released buffer.
    pub reuses: u64,
    /// Capacity of buffers currently checked out, in bytes.
    pub in_use_bytes: usize,
    /// Highest `in_use_bytes` observed since the pool was created.
    pub peak_in_use_bytes: usize,
    /// Capacity of every buffer currently owned by the pool (free or checked out).
    pub reserved_bytes: usize,
    /// Highest `reserved_bytes` observed since the pool was created.
    pub peak_reserved_bytes: usize,
    /// Number of cached buffers available for reuse.
    pub free_blocks: usize,
    /// Pool byte limit.
    pub limit_bytes: usize,
}

#[derive(Debug, Default)]
struct PoolState {
    free: Vec<Vec<u64>>,
    in_use_bytes: usize,
    peak_in_use_bytes: usize,
    reserved_bytes: usize,
    peak_reserved_bytes: usize,
    allocations: u64,
    reservations: u64,
    reuses: u64,
}

struct PoolRecycler {
    state: Arc<Mutex<PoolState>>,
    limit_bytes: usize,
}

impl AllocationRecycler for PoolRecycler {
    fn recycle(&self, storage: Vec<u64>) {
        let capacity = storage.len() * std::mem::size_of::<u64>();
        let mut state = lock_state(&self.state);
        state.in_use_bytes = state.in_use_bytes.saturating_sub(capacity);
        if state.reserved_bytes > self.limit_bytes {
            // Cannot occur through public construction; drop rather than exceed
            // the pool's accounting limit.
            state.reserved_bytes = state.reserved_bytes.saturating_sub(capacity);
        } else {
            state.free.push(storage);
        }
    }
}

/// A bounded, reusable workspace allocator.
///
/// Blocks are rounded up to 64 bytes and reused by best fit. Capacity is never
/// grown beyond `limit_bytes`; cached blocks hold memory until the pool drops.
pub struct MemoryPool {
    state: Arc<Mutex<PoolState>>,
    limit_bytes: usize,
}

impl MemoryPool {
    /// Create an empty pool with a hard capacity limit in bytes.
    pub fn new(limit_bytes: usize) -> Result<Self> {
        if limit_bytes == 0 {
            return Err(Error::InvalidArgument(
                "memory pool limit must be greater than zero".into(),
            ));
        }
        Ok(Self {
            state: Arc::new(Mutex::new(PoolState::default())),
            limit_bytes,
        })
    }

    /// Current accounting snapshot.
    pub fn stats(&self) -> PoolStats {
        let state = lock_state(&self.state);
        PoolStats {
            allocations: state.allocations,
            reservations: state.reservations,
            reuses: state.reuses,
            in_use_bytes: state.in_use_bytes,
            peak_in_use_bytes: state.peak_in_use_bytes,
            reserved_bytes: state.reserved_bytes,
            peak_reserved_bytes: state.peak_reserved_bytes,
            free_blocks: state.free.len(),
            limit_bytes: self.limit_bytes,
        }
    }

    fn checked_size(byte_len: usize) -> Result<usize> {
        let rounded = byte_len
            .checked_add(ALIGNMENT - 1)
            .ok_or(Error::OutOfMemory {
                requested: byte_len,
                limit: usize::MAX,
            })?
            / ALIGNMENT
            * ALIGNMENT;
        Ok(rounded.max(ALIGNMENT))
    }
}

impl Allocator for MemoryPool {
    fn allocate(&self, byte_len: usize) -> Result<Allocation> {
        let needed = Self::checked_size(byte_len)?;
        let mut state = lock_state(&self.state);

        // Best fit among cached blocks that satisfy the request. Odd sizes are
        // accepted so a small bias tensor never consumes the largest workspace.
        let mut best: Option<(usize, usize)> = None;
        for (index, block) in state.free.iter().enumerate() {
            let capacity = block.len() * std::mem::size_of::<u64>();
            if capacity >= needed && best.is_none_or(|(_, best_capacity)| capacity < best_capacity)
            {
                best = Some((index, capacity));
            }
        }

        let capacity = if let Some((index, capacity)) = best {
            let mut storage = state.free.swap_remove(index);
            // Reused blocks may still contain the previous run's bytes. The
            // Allocator contract and Tensor::zeros_in promise zero-filled
            // storage, so clear the block before handing it out. This closes a
            // latent P0 bug where pooled MatMul outputs could retain stale data
            // (most visible with K=0).
            storage.fill(0);
            state.allocations = state.allocations.saturating_add(1);
            state.reuses = state.reuses.saturating_add(1);
            state.in_use_bytes = state.in_use_bytes.saturating_add(capacity);
            state.peak_in_use_bytes = state.peak_in_use_bytes.max(state.in_use_bytes);
            return Ok(Allocation::from_parts(
                storage,
                byte_len,
                Some(Arc::new(PoolRecycler {
                    state: Arc::clone(&self.state),
                    limit_bytes: self.limit_bytes,
                })),
            ));
        } else {
            needed
        };

        let next_reserved =
            state
                .reserved_bytes
                .checked_add(capacity)
                .ok_or(Error::OutOfMemory {
                    requested: capacity,
                    limit: self.limit_bytes,
                })?;
        if next_reserved > self.limit_bytes {
            return Err(Error::OutOfMemory {
                requested: capacity,
                limit: self.limit_bytes,
            });
        }

        let words = capacity / std::mem::size_of::<u64>();
        let storage = vec![0u64; words];
        state.allocations = state.allocations.saturating_add(1);
        state.reservations = state.reservations.saturating_add(1);
        state.reserved_bytes = next_reserved;
        state.peak_reserved_bytes = state.peak_reserved_bytes.max(next_reserved);
        state.in_use_bytes = state.in_use_bytes.saturating_add(capacity);
        state.peak_in_use_bytes = state.peak_in_use_bytes.max(state.in_use_bytes);
        // Allocate before mutating accounting would be cleaner for allocation
        // failure; `vec!` can abort on a true system OOM, while pool-limit OOM
        // is handled above and is the deterministic failure path tested here.
        Ok(Allocation::from_parts(
            storage,
            byte_len,
            Some(Arc::new(PoolRecycler {
                state: Arc::clone(&self.state),
                limit_bytes: self.limit_bytes,
            })),
        ))
    }
}

fn lock_state(mutex: &Mutex<PoolState>) -> MutexGuard<'_, PoolState> {
    // Pool state is just accounting plus free blocks. A panic while holding the
    // lock cannot corrupt ownership of those blocks, so poison is recoverable.
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
