// SPDX-License-Identifier: Apache-2.0
//! A small reusable worker pool used by optimized CPU kernels.
//!
//! The pool owns OS threads and is created once per execution plan. Small tasks
//! bypass scheduling entirely (`parallel_map` falls back to inline execution),
//! and worker panics are converted into execution errors without killing the
//! pool. Task closures are `'static`; kernels move shared `Arc<Tensor>` inputs
//! and per-task output chunks, so the pool never needs raw pointers.

use edge_core::{Error, Result};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// Minimum estimated scalar multiply-add work before `parallel_map` schedules
/// worker tasks. Tuned from P1 benchmarks so small/medium graphs stay inline,
/// while large MatMul workloads still scale with worker threads.
pub const PARALLEL_MIN_WORK: usize = 4_000_000;

/// One measured worker invocation inside a parallel operator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParallelTaskSpan {
    /// Zero-based task/chunk index.
    pub task_index: usize,
    /// One-based worker thread id (`1..=worker_threads`).
    pub worker_id: usize,
    /// Start time relative to the enclosing parallel job, in nanoseconds.
    pub start_ns: u64,
    /// End time relative to the enclosing parallel job, in nanoseconds.
    pub end_ns: u64,
}

/// Evidence for one `ThreadPool::run_parallel` call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParallelTrace {
    /// Number of tasks/chunks in this call.
    pub tasks: usize,
    /// Number of distinct workers observed.
    pub workers_used: usize,
    /// Wall time of the parallel job in nanoseconds.
    pub elapsed_ns: u64,
    /// Per-task spans, ordered by task index.
    pub spans: Vec<ParallelTaskSpan>,
}

/// One node-level parallel execution record collected by the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParallelJobTrace {
    /// Monotonic job id from the owning pool.
    pub job_id: u64,
    /// Node/operator label.
    pub label: String,
    /// Worker threads configured for this pool.
    pub worker_threads: usize,
    /// Wall time from kernel entry to exit (including inline work).
    pub elapsed_ns: u64,
    /// Actual parallel calls made inside the kernel.
    pub calls: Vec<ParallelTrace>,
}

type Task = Box<dyn FnOnce(usize) + Send + 'static>;

struct ActiveJob {
    job_id: u64,
    label: String,
    worker_threads: usize,
    started: Instant,
    calls: Vec<ParallelTrace>,
}

struct PoolShared {
    queue: Mutex<VecDeque<Task>>,
    available: Condvar,
    idle: Condvar,
    idle_mutex: Mutex<()>,
    pending: AtomicUsize,
    stop: AtomicBool,
    active_job: Mutex<Option<ActiveJob>>,
    next_job_id: AtomicU64,
    total_tasks: AtomicU64,
    panicked_tasks: AtomicU64,
}

struct PendingGuard {
    shared: Arc<PoolShared>,
}

impl PendingGuard {
    fn new(shared: Arc<PoolShared>) -> Self {
        Self { shared }
    }
}

impl Drop for PendingGuard {
    fn drop(&mut self) {
        if self.shared.pending.fetch_sub(1, Ordering::SeqCst) == 1 {
            let _guard = lock(&self.shared.idle_mutex);
            self.shared.idle.notify_all();
        }
    }
}

/// Reusable fixed-size worker pool.
pub struct ThreadPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
    worker_threads: usize,
}

/// Result of one parallel call: ordered values plus trace evidence.
#[derive(Debug, Clone)]
pub struct ParallelOutcome<R> {
    /// Values in task-index order.
    pub values: Vec<R>,
    /// Worker ids, spans and wall time for this call.
    pub trace: ParallelTrace,
}

impl ThreadPool {
    /// Create a pool with `worker_threads` dedicated worker threads.
    pub fn new(worker_threads: usize) -> Result<Self> {
        if worker_threads == 0 || worker_threads > 256 {
            return Err(Error::InvalidArgument(format!(
                "thread pool worker count {worker_threads} is outside 1..=256"
            )));
        }
        let shared = Arc::new(PoolShared {
            queue: Mutex::new(VecDeque::new()),
            available: Condvar::new(),
            idle: Condvar::new(),
            idle_mutex: Mutex::new(()),
            pending: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            active_job: Mutex::new(None),
            next_job_id: AtomicU64::new(1),
            total_tasks: AtomicU64::new(0),
            panicked_tasks: AtomicU64::new(0),
        });
        let mut workers = Vec::with_capacity(worker_threads);
        for worker_index in 0..worker_threads {
            let shared_for_worker = Arc::clone(&shared);
            let worker_id = worker_index + 1;
            let handle = thread::Builder::new()
                .name(format!("edge-pool-{worker_id}"))
                .spawn(move || worker_loop(shared_for_worker, worker_id))
                .map_err(|error| Error::Internal(format!("cannot spawn worker thread: {error}")))?;
            workers.push(handle);
        }
        Ok(Self {
            shared,
            workers,
            worker_threads,
        })
    }

    /// Number of dedicated worker threads configured for this pool.
    pub fn worker_threads(&self) -> usize {
        self.worker_threads
    }

    /// Tasks submitted to the pool over its lifetime, including any that panicked.
    pub fn total_tasks(&self) -> u64 {
        self.shared.total_tasks.load(Ordering::SeqCst)
    }

    /// Tasks whose user closure panicked (and was converted to an error).
    pub fn panicked_tasks(&self) -> u64 {
        self.shared.panicked_tasks.load(Ordering::SeqCst)
    }

    /// Start a node-level trace job. The engine calls this immediately before a
    /// kernel and calls `end_job` immediately afterwards.
    pub fn begin_job(&self, label: impl Into<String>) -> u64 {
        let job_id = self.shared.next_job_id.fetch_add(1, Ordering::SeqCst);
        let mut active = lock(&self.shared.active_job);
        *active = Some(ActiveJob {
            job_id,
            label: label.into(),
            worker_threads: self.worker_threads,
            started: Instant::now(),
            calls: Vec::new(),
        });
        job_id
    }

    /// Record a completed parallel call into the active node job, if any.
    pub fn record_active_job_trace(&self, trace: ParallelTrace) {
        let mut active = lock(&self.shared.active_job);
        if let Some(job) = active.as_mut() {
            job.calls.push(trace);
        }
    }

    /// Finish the active node job and return its trace.
    pub fn end_job(&self, job_id: u64) -> Option<ParallelJobTrace> {
        let mut active = lock(&self.shared.active_job);
        if active.as_ref().map(|job| job.job_id) != Some(job_id) {
            return None;
        }
        let job = active.take()?;
        Some(ParallelJobTrace {
            job_id: job.job_id,
            label: job.label,
            worker_threads: job.worker_threads,
            elapsed_ns: elapsed_ns(job.started.elapsed().as_nanos()),
            calls: job.calls,
        })
    }

    /// Run `task_count` closures on the pool and return values in index order.
    ///
    /// The caller thread waits for completion; each closure must return normally
    /// or panic. A user panic becomes `Error::Execution` after all tasks have
    /// settled, and the affected worker remains usable for later calls.
    pub fn run_parallel<F, R>(&self, task_count: usize, operation: F) -> Result<ParallelOutcome<R>>
    where
        F: Fn(usize) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        if task_count == 0 {
            return Ok(ParallelOutcome {
                values: Vec::new(),
                trace: ParallelTrace {
                    tasks: 0,
                    workers_used: 0,
                    elapsed_ns: 0,
                    spans: Vec::new(),
                },
            });
        }
        let job_start = Instant::now();
        let (sender, receiver) =
            mpsc::channel::<std::result::Result<(usize, R, ParallelTaskSpan), String>>();
        let operation = Arc::new(operation);
        self.shared.pending.store(task_count, Ordering::SeqCst);
        {
            let mut queue = lock(&self.shared.queue);
            for task_index in 0..task_count {
                let sender = sender.clone();
                let operation = Arc::clone(&operation);
                let shared = Arc::clone(&self.shared);
                queue.push_back(Box::new(move |worker_id: usize| {
                    let _pending = PendingGuard::new(Arc::clone(&shared));
                    let start_ns = elapsed_ns(job_start.elapsed().as_nanos());
                    let outcome = catch_unwind(AssertUnwindSafe(|| operation(task_index)));
                    let end_ns = elapsed_ns(job_start.elapsed().as_nanos());
                    shared.total_tasks.fetch_add(1, Ordering::SeqCst);
                    match outcome {
                        Ok(value) => {
                            let span = ParallelTaskSpan {
                                task_index,
                                worker_id,
                                start_ns,
                                end_ns,
                            };
                            let _ = sender.send(Ok((task_index, value, span)));
                        }
                        Err(payload) => {
                            shared.panicked_tasks.fetch_add(1, Ordering::SeqCst);
                            let _ = sender.send(Err(panic_message(payload)));
                        }
                    }
                }));
            }
            self.shared.available.notify_all();
        }
        drop(sender);
        {
            let mut idle = lock(&self.shared.idle_mutex);
            while self.shared.pending.load(Ordering::SeqCst) != 0 {
                idle = self
                    .shared
                    .idle
                    .wait(idle)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
        let mut values: Vec<Option<R>> = (0..task_count).map(|_| None).collect();
        let mut spans = Vec::with_capacity(task_count);
        let mut panic_message: Option<String> = None;
        for message in receiver.try_iter() {
            match message {
                Ok((index, value, span)) => {
                    values[index] = Some(value);
                    spans.push(span);
                }
                Err(message) => panic_message = Some(message),
            }
        }
        if let Some(message) = panic_message {
            return Err(Error::Execution {
                node: "parallel-task".into(),
                message: format!("worker task panicked: {message}"),
            });
        }
        let mut values = values
            .into_iter()
            .map(|value| {
                value.ok_or_else(|| Error::Execution {
                    node: "parallel-task".into(),
                    message: "worker exited without reporting a result".into(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        spans.sort_by_key(|span| span.task_index);
        let mut worker_ids: Vec<usize> = spans.iter().map(|span| span.worker_id).collect();
        worker_ids.sort_unstable();
        worker_ids.dedup();
        Ok(ParallelOutcome {
            trace: ParallelTrace {
                tasks: task_count,
                workers_used: worker_ids.len(),
                elapsed_ns: elapsed_ns(job_start.elapsed().as_nanos()),
                spans,
            },
            values: std::mem::take(&mut values),
        })
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        {
            let _queue = lock(&self.shared.queue);
            self.shared.available.notify_all();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

fn worker_loop(shared: Arc<PoolShared>, worker_id: usize) {
    loop {
        let task = {
            let mut queue = lock(&shared.queue);
            loop {
                if let Some(task) = queue.pop_front() {
                    break Some(task);
                }
                if shared.stop.load(Ordering::SeqCst) {
                    break None;
                }
                queue = shared
                    .available
                    .wait(queue)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        };
        let Some(task) = task else {
            return;
        };
        let _ = catch_unwind(AssertUnwindSafe(|| task(worker_id)));
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn elapsed_ns(nanoseconds: u128) -> u64 {
    nanoseconds.min(u128::from(u64::MAX)) as u64
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".into()
    }
}

thread_local! {
    static ACTIVE_POOL: RefCell<Option<Arc<ThreadPool>>> = const { RefCell::new(None) };
}

/// RAII scope restoring the previous thread-local pool on drop.
pub struct ActivePoolGuard {
    previous: Option<Arc<ThreadPool>>,
}

impl Drop for ActivePoolGuard {
    fn drop(&mut self) {
        ACTIVE_POOL.with(|cell| {
            *cell.borrow_mut() = self.previous.take();
        });
    }
}

/// Install the active execution-plan pool for the current kernel invocation.
pub fn enter_thread_pool(pool: Option<&Arc<ThreadPool>>) -> ActivePoolGuard {
    let next = pool.map(Arc::clone);
    let previous = ACTIVE_POOL.with(|cell| {
        let mut slot = cell.borrow_mut();
        std::mem::replace(&mut *slot, next)
    });
    ActivePoolGuard { previous }
}

/// Worker count visible to the current kernel (1 when inline/sequential).
pub fn parallel_worker_count() -> usize {
    ACTIVE_POOL.with(|cell| {
        cell.borrow()
            .as_ref()
            .map_or(1, |pool| pool.worker_threads())
    })
}

/// Run `task_count` closure calls through the active pool, or inline when no
/// pool is installed, only one worker exists, or estimated work is too small.
///
/// Values are returned in task-index order. The returned `Vec<R>` is fully
/// owned, keeping the API safe for kernels that later copy chunks into a
/// contiguous output buffer.
pub fn parallel_map<F, R>(task_count: usize, total_work: usize, operation: F) -> Result<Vec<R>>
where
    F: Fn(usize) -> R + Send + Sync + 'static,
    R: Send + 'static,
{
    let pool = ACTIVE_POOL.with(|cell| cell.borrow().as_ref().map(Arc::clone));
    let Some(pool) = pool else {
        return Ok((0..task_count).map(operation).collect());
    };
    if task_count <= 1 || pool.worker_threads() <= 1 || total_work < PARALLEL_MIN_WORK {
        return Ok((0..task_count).map(operation).collect());
    }
    let outcome = pool.run_parallel(task_count, operation)?;
    pool.record_active_job_trace(outcome.trace.clone());
    Ok(outcome.values)
}
