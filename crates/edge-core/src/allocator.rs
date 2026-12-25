// SPDX-License-Identifier: Apache-2.0
use crate::error::{Error, Result};
use std::alloc::Layout as StdLayout;
use std::fmt;
use std::ptr::NonNull;
use std::sync::Arc;

/// Receiver that returns a storage block to a memory pool.
pub(crate) trait AllocationRecycler: Send + Sync {
    fn recycle(&self, storage: Vec<u64>);
}

/// Owned, 8-byte-aligned byte storage with an optional pool recycler.
///
/// Dropping the allocation returns its backing block to the pool, if any.
pub struct Allocation {
    storage: Vec<u64>,
    byte_len: usize,
    recycler: Option<Arc<dyn AllocationRecycler>>,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Some(recycler) = self.recycler.take() {
            let storage = std::mem::take(&mut self.storage);
            recycler.recycle(storage);
        }
    }
}

impl Allocation {
    /// Allocate zero-filled storage using the system allocator.
    pub fn new(byte_len: usize) -> Result<Self> {
        let storage = zeroed_words(byte_len)?;
        Ok(Self {
            storage,
            byte_len,
            recycler: None,
        })
    }

    pub(crate) fn from_parts(
        storage: Vec<u64>,
        byte_len: usize,
        recycler: Option<Arc<dyn AllocationRecycler>>,
    ) -> Self {
        Self {
            storage,
            byte_len,
            recycler,
        }
    }

    /// Requested logical byte length.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Backing capacity in bytes; at least `byte_len()` and a multiple of eight.
    pub fn capacity_bytes(&self) -> usize {
        self.storage.len() * std::mem::size_of::<u64>()
    }

    /// Pointer to the first byte. Valid while this allocation is alive.
    pub fn as_ptr(&self) -> *const u8 {
        self.storage.as_ptr().cast()
    }

    /// Mutable pointer to the first byte. Valid while this allocation is exclusively borrowed.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.storage.as_mut_ptr().cast()
    }
}

impl fmt::Debug for Allocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Allocation")
            .field("byte_len", &self.byte_len())
            .field("capacity_bytes", &self.capacity_bytes())
            .field("pooled", &self.recycler.is_some())
            .finish()
    }
}

fn zeroed_words(byte_len: usize) -> Result<Vec<u64>> {
    let words = byte_len.checked_add(7).ok_or(Error::OutOfMemory {
        requested: usize::MAX,
        limit: usize::MAX,
    })? / 8;
    let layout = StdLayout::array::<u64>(words).map_err(|_| Error::OutOfMemory {
        requested: byte_len,
        limit: usize::MAX,
    })?;
    // Allocate through the standard allocator so an oversized request produces
    // a normal allocation failure rather than an abort for capacity overflow.
    let pointer = if words == 0 {
        NonNull::<u64>::dangling()
    } else {
        // SAFETY: `layout` has non-zero size and alignment of u64.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        NonNull::new(raw.cast::<u64>()).ok_or(Error::OutOfMemory {
            requested: byte_len,
            limit: usize::MAX,
        })?
    };
    // SAFETY: memory came from the global allocator with this exact layout and
    // is initialized to zero. Capacity cannot exceed `isize::MAX`.
    Ok(unsafe { Vec::from_raw_parts(pointer.as_ptr(), words, words) })
}

/// Allocation interface used by tensor constructors and the execution workspace.
pub trait Allocator: Send + Sync {
    /// Allocate zero-filled storage of at least `byte_len` bytes.
    fn allocate(&self, byte_len: usize) -> Result<Allocation>;
}

/// Allocation through the system heap with no pooling.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemAllocator;

impl Allocator for SystemAllocator {
    fn allocate(&self, byte_len: usize) -> Result<Allocation> {
        Allocation::new(byte_len)
    }
}
