// SPDX-License-Identifier: Apache-2.0
use edge_core::Error;
use edge_engine::ThreadPool;
use std::sync::{Arc, Barrier};

#[test]
fn pool_runs_four_workers_concurrently_with_overlapping_evidence() {
    let pool = ThreadPool::new(4).unwrap();
    let barrier = Arc::new(Barrier::new(4));
    let barrier_for_tasks = Arc::clone(&barrier);
    let outcome = pool
        .run_parallel(4, move |task| {
            barrier_for_tasks.wait();
            task * 10 + 1
        })
        .unwrap();
    assert_eq!(outcome.values, vec![1, 11, 21, 31]);
    assert_eq!(outcome.trace.tasks, 4);
    assert_eq!(outcome.trace.spans.len(), 4);
    assert_eq!(outcome.trace.workers_used, 4);
    let mut worker_ids: Vec<_> = outcome
        .trace
        .spans
        .iter()
        .map(|span| span.worker_id)
        .collect();
    worker_ids.sort_unstable();
    assert_eq!(worker_ids, vec![1, 2, 3, 4]);
    let overlaps = outcome.trace.spans.iter().enumerate().any(|(i, left)| {
        outcome.trace.spans.iter().skip(i + 1).any(|right| {
            left.worker_id != right.worker_id
                && left.start_ns < right.end_ns
                && right.start_ns < left.end_ns
        })
    });
    assert!(
        overlaps,
        "worker spans should overlap: {:?}",
        outcome.trace.spans
    );
    assert_eq!(pool.total_tasks(), 4);
    assert_eq!(pool.panicked_tasks(), 0);
}

#[test]
fn task_panic_is_contained_reported_and_pool_remains_usable() {
    let pool = ThreadPool::new(2).unwrap();
    let error = pool
        .run_parallel(2, |task| {
            if task == 0 {
                panic!("injected worker panic");
            }
            task + 7
        })
        .unwrap_err();
    match error {
        Error::Execution { node, message } => {
            assert_eq!(node, "parallel-task");
            assert!(message.contains("worker task panicked"));
            assert!(message.contains("injected worker panic"));
        }
        other => panic!("unexpected error {other:?}"),
    }
    assert_eq!(pool.panicked_tasks(), 1);
    let outcome = pool.run_parallel(4, |task| task * 2).unwrap();
    assert_eq!(outcome.values, vec![0, 2, 4, 6]);
    assert_eq!(pool.panicked_tasks(), 1);
    assert!(pool.total_tasks() >= 6);
}

#[test]
fn repeated_calls_are_ordered_deterministic_and_resources_are_released() {
    let pool = ThreadPool::new(3).unwrap();
    for round in 0..30usize {
        let outcome = pool
            .run_parallel(11, move |task| (round + task * 3) as u64)
            .unwrap();
        assert_eq!(
            outcome.values,
            (0..11)
                .map(|task| (round + task * 3) as u64)
                .collect::<Vec<_>>()
        );
        assert_eq!(outcome.trace.spans.len(), 11);
        assert!(outcome.trace.workers_used >= 1);
        assert!(outcome.trace.workers_used <= 3);
    }
    // Dropping the pool joins all workers; this is a deterministic cleanup check.
    let handle = std::thread::spawn(move || {
        drop(pool);
        true
    });
    assert!(handle.join().unwrap());
    // Zero-task calls do not enqueue or panic.
    let pool = ThreadPool::new(1).unwrap();
    let empty = pool.run_parallel::<_, usize>(0, |index| index).unwrap();
    assert!(empty.values.is_empty());
    assert!(ThreadPool::new(0).is_err());
    assert!(ThreadPool::new(257).is_err());
}
