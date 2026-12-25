// SPDX-License-Identifier: Apache-2.0
//! C ABI 5 (runtime 0.7.0) for Edge AI Runtime.
//!
//! P6 lifecycle hardening: every public handle is an opaque registered token
//! (never a dereferenceable raw pointer). The registry stores `Arc` values and
//! lookup is by token in a hash table; stale, double-freed, forged or
//! wrong-type handles are rejected without touching memory. Session free
//! closes the handle, waits for in-flight same-session calls, and resources are
//! released when the last in-flight `Arc` drops. ABI 4 libraries remain
//! available as legacy `.so.4`/DLL artifacts for old binaries.
//!
//! Panics never unwind across the ABI boundary. Errors are reported through
//! registered `EdgeError` handles or stable status/NULL returns.

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc)] // FFI safety contracts are documented in include/edge_runtime.h + module docs.

use edge_runtime::{
    DType, Error, ExecutionOptions, ExecutionResult, Model, Result, Runtime, Session, Shape,
    SimdMode, Tensor,
};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

const VERSION_C: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const BACKEND_CPU_C: &[u8] = b"cpu\0";
const BACKEND_CPU_DEVICE_C: &[u8] = b"cpu-sequential\0";
const ABI_VERSION: u32 = 5;
/// Tokens are never real pointers, are never dereferenced, and are never
/// reused. High base makes accidental collisions with real/small invalid
/// pointer values unlikely; 64-bit targets only (all supported platforms).
const HANDLE_BASE: usize = if usize::BITS == 64 {
    0x0000_2000_0000_0000
} else {
    0x2000_0000
};
const INVALID_ERROR_CODE: &[u8] = b"INVALID_HANDLE\0";
const INVALID_ERROR_MESSAGE: &[u8] = b"invalid, wrong-type, or freed error handle\0";
const ARCH_C: &[u8] = if cfg!(target_arch = "x86_64") {
    b"x86_64\0"
} else if cfg!(target_arch = "aarch64") {
    b"aarch64\0"
} else if cfg!(target_arch = "riscv64") {
    b"riscv64\0"
} else {
    b"unknown\0"
};

/// Opaque runtime object stored behind a registry handle (never dereferenced
/// from a raw caller pointer).
pub struct EdgeRuntime {
    runtime: Runtime,
}

/// Opaque validated model object stored behind a registry handle.
pub struct EdgeModel {
    model: Model,
}

struct SessionState {
    session: Option<Session>,
    pending: BTreeMap<String, Arc<Tensor>>,
}

/// Opaque reusable session plus pending named inputs. `state` is protected by
/// `call_gate`; the state mutex is a safe interior-mutability container.
pub struct EdgeSession {
    state: Mutex<SessionState>,
    call_gate: Arc<SessionGate>,
    closing: AtomicBool,
    /// Keep runtime/model alive for as long as any session handle/operation
    /// exists, independent of the caller's free order.
    _runtime: Arc<EdgeRuntime>,
    _model: Arc<EdgeModel>,
}

/// Non-blocking session ownership gate for ordinary calls. `free` uses the
/// blocking variant to wait for an in-flight same-session call.
pub(crate) struct SessionGate {
    busy: AtomicBool,
}

pub(crate) struct SessionGateGuard {
    gate: Arc<SessionGate>,
}

impl SessionGate {
    fn new() -> Self {
        Self {
            busy: AtomicBool::new(false),
        }
    }
    fn try_acquire(self: &Arc<Self>) -> Option<SessionGateGuard> {
        self.busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| SessionGateGuard {
                gate: Arc::clone(self),
            })
    }
    /// Used only by `edge_session_free`: waits for an in-flight call to finish.
    fn acquire_wait(self: &Arc<Self>) -> SessionGateGuard {
        loop {
            if let Some(guard) = self.try_acquire() {
                return guard;
            }
            std::thread::yield_now();
        }
    }
}

impl Drop for SessionGateGuard {
    fn drop(&mut self) {
        self.gate.busy.store(false, Ordering::Release);
    }
}

struct OutputMeta {
    name: CString,
    shape: Vec<u64>,
}

/// Opaque result containing independent output tensors and execution statistics.
pub struct EdgeResult {
    result: ExecutionResult,
    metadata: Vec<OutputMeta>,
}

/// Opaque error with a stable code and UTF-8 message.
pub struct EdgeError {
    code: CString,
    message: CString,
}

impl EdgeError {
    fn new(error: &Error) -> Self {
        Self {
            code: to_cstring(error.code()),
            message: to_cstring(&error.to_string()),
        }
    }
}

fn to_cstring(value: &str) -> CString {
    let bytes: Vec<u8> = value
        .as_bytes()
        .iter()
        .map(|&byte| if byte == 0 { b'?' } else { byte })
        .collect();
    CString::new(bytes).unwrap_or_default()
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

// ---------------------------------------------------------------------------
// P6 handle registry
// ---------------------------------------------------------------------------

struct HandleTable<T> {
    inner: RwLock<HashMap<usize, T>>,
}

impl<T> HandleTable<T> {
    fn new() -> Self {
        Self {
            inner: RwLock::new(HashMap::new()),
        }
    }
    fn insert(&self, id: usize, value: T) {
        write_lock(&self.inner).insert(id, value);
    }
    fn get(&self, id: usize) -> Option<T>
    where
        T: Clone,
    {
        read_lock(&self.inner).get(&id).cloned()
    }
    fn remove(&self, id: usize) -> Option<T> {
        write_lock(&self.inner).remove(&id)
    }
    fn len(&self) -> usize {
        read_lock(&self.inner).len()
    }
}

struct Registry {
    next: AtomicUsize,
    runtimes: HandleTable<Arc<EdgeRuntime>>,
    models: HandleTable<Arc<EdgeModel>>,
    sessions: HandleTable<Arc<EdgeSession>>,
    results: HandleTable<Arc<EdgeResult>>,
    errors: HandleTable<Arc<EdgeError>>,
}

static REGISTRY: OnceLock<Registry> = OnceLock::new();

fn registry() -> &'static Registry {
    REGISTRY.get_or_init(|| Registry {
        next: AtomicUsize::new(HANDLE_BASE),
        runtimes: HandleTable::new(),
        models: HandleTable::new(),
        sessions: HandleTable::new(),
        results: HandleTable::new(),
        errors: HandleTable::new(),
    })
}

fn next_handle_id() -> usize {
    let reg = registry();
    loop {
        let id = reg.next.fetch_add(1, Ordering::Relaxed);
        if id >= HANDLE_BASE && id != usize::MAX {
            return id;
        }
    }
}

fn read_lock<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn write_lock<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn lock_state<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn handle_id<T>(handle: *const T) -> Option<usize> {
    if handle.is_null() {
        None
    } else {
        Some(handle as usize)
    }
}

fn invalid_handle(kind: &str) -> Error {
    Error::InvalidArgument(format!("invalid, wrong-type, or freed {kind} handle"))
}

fn register_runtime(runtime: Runtime) -> *mut EdgeRuntime {
    let value = Arc::new(EdgeRuntime { runtime });
    let id = next_handle_id();
    registry().runtimes.insert(id, value);
    id as *mut EdgeRuntime
}

fn register_model(model: Model) -> *mut EdgeModel {
    let value = Arc::new(EdgeModel { model });
    let id = next_handle_id();
    registry().models.insert(id, value);
    id as *mut EdgeModel
}

fn register_session(
    session: Session,
    runtime: Arc<EdgeRuntime>,
    model: Arc<EdgeModel>,
) -> *mut EdgeSession {
    let value = Arc::new(EdgeSession {
        state: Mutex::new(SessionState {
            session: Some(session),
            pending: BTreeMap::new(),
        }),
        call_gate: Arc::new(SessionGate::new()),
        closing: AtomicBool::new(false),
        _runtime: runtime,
        _model: model,
    });
    let id = next_handle_id();
    registry().sessions.insert(id, value);
    id as *mut EdgeSession
}

fn register_result(result: ExecutionResult, metadata: Vec<OutputMeta>) -> *mut EdgeResult {
    let value = Arc::new(EdgeResult { result, metadata });
    let id = next_handle_id();
    registry().results.insert(id, value);
    id as *mut EdgeResult
}

fn register_error(error: &Error) -> *mut EdgeError {
    let value = Arc::new(EdgeError::new(error));
    let id = next_handle_id();
    registry().errors.insert(id, value);
    id as *mut EdgeError
}

fn lookup_runtime(handle: *const EdgeRuntime) -> Result<Arc<EdgeRuntime>> {
    let id = handle_id(handle)
        .ok_or_else(|| Error::InvalidArgument("runtime handle must not be null".into()))?;
    registry()
        .runtimes
        .get(id)
        .ok_or_else(|| invalid_handle("runtime"))
}

fn lookup_model(handle: *const EdgeModel) -> Result<Arc<EdgeModel>> {
    let id = handle_id(handle)
        .ok_or_else(|| Error::InvalidArgument("model handle must not be null".into()))?;
    registry()
        .models
        .get(id)
        .ok_or_else(|| invalid_handle("model"))
}

fn lookup_session(handle: *const EdgeSession) -> Result<Arc<EdgeSession>> {
    let id = handle_id(handle)
        .ok_or_else(|| Error::InvalidArgument("session handle must not be null".into()))?;
    let session = registry()
        .sessions
        .get(id)
        .ok_or_else(|| invalid_handle("session"))?;
    if session.closing.load(Ordering::Acquire) {
        return Err(Error::InvalidArgument(
            "session has been closed or freed".into(),
        ));
    }
    Ok(session)
}

fn lookup_result(handle: *const EdgeResult) -> Result<Arc<EdgeResult>> {
    let id = handle_id(handle)
        .ok_or_else(|| Error::InvalidArgument("result handle must not be null".into()))?;
    registry()
        .results
        .get(id)
        .ok_or_else(|| invalid_handle("result"))
}

fn lookup_error(handle: *const EdgeError) -> Option<Arc<EdgeError>> {
    handle_id(handle).and_then(|id| registry().errors.get(id))
}

fn acquire_session_gate(session: &EdgeSession) -> Result<SessionGateGuard> {
    session.call_gate.try_acquire().ok_or_else(|| {
        Error::Execution {
            node: "c-api".into(),
            message: "session is busy in another call; concurrent same-session calls are rejected (create one session per thread)".into(),
        }
    })
}

/// Number of live handles across all registry tables. Primarily for tests,
/// leak checks, and diagnostics; an ABI 5 additive export.
#[no_mangle]
pub extern "C" fn edge_live_handle_count() -> usize {
    let reg = registry();
    reg.runtimes.len()
        + reg.models.len()
        + reg.sessions.len()
        + reg.results.len()
        + reg.errors.len()
}

fn ffi_guard<T>(
    error_out: *mut *mut EdgeError,
    operation: impl FnOnce() -> Result<T>,
) -> std::result::Result<T, ()> {
    let write = |error: &Error| {
        if !error_out.is_null() {
            let handle = register_error(error);
            // SAFETY: `error_out` is null or a caller-provided writable slot.
            unsafe {
                *error_out = handle;
            }
        }
    };
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => {
            write(&error);
            Err(())
        }
        Err(payload) => {
            write(&Error::Internal(format!(
                "panic in C API: {}",
                panic_message(payload)
            )));
            Err(())
        }
    }
}

unsafe fn c_string<'a>(pointer: *const c_char, what: &str) -> Result<&'a str> {
    if pointer.is_null() {
        return Err(Error::InvalidArgument(format!(
            "{what} pointer must not be null"
        )));
    }
    // SAFETY: caller promises a NUL-terminated C string valid for the call.
    let c_string = unsafe { std::ffi::CStr::from_ptr(pointer) };
    c_string
        .to_str()
        .map_err(|_| Error::InvalidArgument(format!("{what} must be valid UTF-8")))
}

fn decode_input_tensor(dtype_code: u8, shape_dims: &[u64], data: &[u8]) -> Result<Tensor> {
    let dtype = DType::from_code(dtype_code)?;
    let mut dims = Vec::with_capacity(shape_dims.len());
    for &dim in shape_dims {
        dims.push(usize::try_from(dim).map_err(|_| {
            Error::InvalidShape(format!(
                "dimension {dim} does not fit this platform's usize"
            ))
        })?);
    }
    let shape = Shape::new(dims)?;
    let expected = shape
        .num_elements()
        .checked_mul(dtype.size())
        .ok_or_else(|| Error::InvalidShape("input byte size overflows".into()))?;
    if data.len() != expected {
        return Err(Error::InvalidArgument(format!(
            "input data has {} bytes, but shape {shape} and dtype {dtype} require {expected} bytes",
            data.len()
        )));
    }
    match dtype {
        DType::F32 => {
            let values: Vec<f32> = data
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            Tensor::from_f32(shape, &values)
        }
        DType::I32 => {
            let values: Vec<i32> = data
                .chunks_exact(4)
                .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            Tensor::from_i32(shape, &values)
        }
        DType::I64 => {
            let values: Vec<i64> = data
                .chunks_exact(8)
                .map(|chunk| {
                    i64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ])
                })
                .collect();
            Tensor::from_i64(shape, &values)
        }
        DType::U8 => Tensor::from_u8(shape, data),
    }
}

// ---------------------------------------------------------------------------
// Version and runtime lifecycle
// ---------------------------------------------------------------------------

/// Return the C API/runtime version as a static NUL-terminated string.
#[no_mangle]
pub extern "C" fn edge_runtime_version() -> *const c_char {
    VERSION_C.as_ptr().cast()
}

#[no_mangle]
pub extern "C" fn edge_runtime_backend_name() -> *const c_char {
    BACKEND_CPU_C.as_ptr().cast()
}

#[no_mangle]
pub extern "C" fn edge_runtime_device_name() -> *const c_char {
    BACKEND_CPU_DEVICE_C.as_ptr().cast()
}

/// Create a runtime and return its opaque registered handle.
#[no_mangle]
pub unsafe extern "C" fn edge_runtime_new(out_error: *mut *mut EdgeError) -> *mut EdgeRuntime {
    match ffi_guard(out_error, Runtime::with_defaults) {
        Ok(runtime) => register_runtime(runtime),
        Err(()) => ptr::null_mut(),
    }
}

/// Free a runtime handle. Null, stale, already-freed or wrong-type handles are
/// safe no-ops (no dereference). Sessions keep their own runtime Arc.
#[no_mangle]
pub unsafe extern "C" fn edge_runtime_free(runtime: *mut EdgeRuntime) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(id) = handle_id(runtime) {
            let _ = registry().runtimes.remove(id);
        }
    }));
}

/// Free an error handle. Unknown/null handles are safe no-ops.
#[no_mangle]
pub unsafe extern "C" fn edge_error_free(error: *mut EdgeError) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(id) = handle_id(error) {
            let _ = registry().errors.remove(id);
        }
    }));
}

/// Stable error category. Null returns null; stale/unknown non-null handles
/// return a static `INVALID_HANDLE` code (never dereferenced).
#[no_mangle]
pub unsafe extern "C" fn edge_error_code(error: *const EdgeError) -> *const c_char {
    if error.is_null() {
        return ptr::null();
    }
    match lookup_error(error) {
        Some(error) => error.code.as_ptr(),
        None => INVALID_ERROR_CODE.as_ptr().cast(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn edge_error_message(error: *const EdgeError) -> *const c_char {
    if error.is_null() {
        return ptr::null();
    }
    match lookup_error(error) {
        Some(error) => error.message.as_ptr(),
        None => INVALID_ERROR_MESSAGE.as_ptr().cast(),
    }
}

// ---------------------------------------------------------------------------
// Model loading and ownership
// ---------------------------------------------------------------------------

/// Load a supported ONNX model from a UTF-8 filesystem path.
#[no_mangle]
pub unsafe extern "C" fn edge_runtime_load_onnx_file(
    runtime: *const EdgeRuntime,
    path: *const c_char,
    out_error: *mut *mut EdgeError,
) -> *mut EdgeModel {
    match ffi_guard(out_error, || {
        let runtime = lookup_runtime(runtime)?;
        // SAFETY: caller contract: valid NUL-terminated UTF-8 path for the call.
        let path = unsafe { c_string(path, "model path") }?;
        let model = runtime.runtime.load_onnx_file(path)?;
        Ok(register_model(model))
    }) {
        Ok(model) => model,
        Err(()) => ptr::null_mut(),
    }
}

/// Load a supported ONNX model from a byte buffer.
#[no_mangle]
pub unsafe extern "C" fn edge_runtime_load_onnx_bytes(
    runtime: *const EdgeRuntime,
    data: *const u8,
    data_len: usize,
    out_error: *mut *mut EdgeError,
) -> *mut EdgeModel {
    match ffi_guard(out_error, || {
        let runtime = lookup_runtime(runtime)?;
        let bytes = if data_len == 0 {
            &[][..]
        } else {
            if data.is_null() {
                return Err(Error::InvalidArgument(
                    "model data pointer must not be null when length is nonzero".into(),
                ));
            }
            // SAFETY: caller promises `data_len` readable bytes for the call.
            unsafe { slice::from_raw_parts(data, data_len) }
        };
        let model = runtime.runtime.load_onnx_bytes(bytes)?;
        Ok(register_model(model))
    }) {
        Ok(model) => model,
        Err(()) => ptr::null_mut(),
    }
}

/// Free a model handle. Sessions hold their own model Arc. Safe no-op for
/// null/stale/unknown handles.
#[no_mangle]
pub unsafe extern "C" fn edge_model_free(model: *mut EdgeModel) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(id) = handle_id(model) {
            let _ = registry().models.remove(id);
        }
    }));
}

// ---------------------------------------------------------------------------
// Session and inputs
// ---------------------------------------------------------------------------

/// Create a reusable session with auto SIMD selection.
#[no_mangle]
pub unsafe extern "C" fn edge_session_new(
    runtime: *const EdgeRuntime,
    model: *const EdgeModel,
    threads: usize,
    workspace_limit_bytes: usize,
    out_error: *mut *mut EdgeError,
) -> *mut EdgeSession {
    unsafe { session_new_internal(runtime, model, threads, workspace_limit_bytes, 0, out_error) }
}

/// Create a reusable session selecting SIMD mode explicitly (0=Auto, 1=Scalar).
#[no_mangle]
pub unsafe extern "C" fn edge_session_new_ex(
    runtime: *const EdgeRuntime,
    model: *const EdgeModel,
    threads: usize,
    workspace_limit_bytes: usize,
    simd_mode: u32,
    out_error: *mut *mut EdgeError,
) -> *mut EdgeSession {
    unsafe {
        session_new_internal(
            runtime,
            model,
            threads,
            workspace_limit_bytes,
            simd_mode,
            out_error,
        )
    }
}

unsafe fn session_new_internal(
    runtime: *const EdgeRuntime,
    model: *const EdgeModel,
    threads: usize,
    workspace_limit_bytes: usize,
    simd_mode: u32,
    out_error: *mut *mut EdgeError,
) -> *mut EdgeSession {
    match ffi_guard(out_error, || {
        let runtime = lookup_runtime(runtime)?;
        let model = lookup_model(model)?;
        let options = ExecutionOptions {
            threads,
            workspace_limit_bytes: (workspace_limit_bytes != 0).then_some(workspace_limit_bytes),
            ..ExecutionOptions::default()
        };
        let mode = match simd_mode {
            0 => SimdMode::Auto,
            1 => SimdMode::Scalar,
            other => {
                return Err(Error::InvalidArgument(format!(
                    "simd_mode={other} is invalid (0=Auto, 1=Scalar)"
                )))
            }
        };
        let session = runtime
            .runtime
            .create_session_with_simd(&model.model, options, mode)?;
        Ok(register_session(session, runtime, model))
    }) {
        Ok(session) => session,
        Err(()) => ptr::null_mut(),
    }
}

/// Free/close a session. The handle is removed immediately; if an in-flight
/// call already owns the session Arc, this function waits for the session gate
/// (so free returns after that call completes), then releases resources when
/// the last Arc drops. Null/stale/double-free handles are safe no-ops.
#[no_mangle]
pub unsafe extern "C" fn edge_session_free(session: *mut EdgeSession) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Some(id) = handle_id(session) else {
            return;
        };
        let Some(arc) = registry().sessions.remove(id) else {
            return;
        };
        arc.closing.store(true, Ordering::Release);
        // Wait for an in-flight call (if any) before returning. New lookups fail
        // immediately because the registry entry is gone.
        let _gate = arc.call_gate.acquire_wait();
        drop(_gate);
        drop(arc);
    }));
}

/// Set or replace one pending named input from little-endian raw bytes.
#[no_mangle]
pub unsafe extern "C" fn edge_session_set_input(
    session: *mut EdgeSession,
    name: *const c_char,
    dtype_code: u8,
    shape: *const u64,
    rank: usize,
    data: *const u8,
    data_len: usize,
    out_error: *mut *mut EdgeError,
) -> i32 {
    let outcome = ffi_guard(out_error, || {
        let session = lookup_session(session)?;
        let _gate = acquire_session_gate(&session)?;
        // SAFETY: caller contract: NUL-terminated UTF-8 name for the call.
        let name = unsafe { c_string(name, "input name") }?;
        let shape_dims = if rank == 0 {
            &[][..]
        } else {
            if shape.is_null() {
                return Err(Error::InvalidArgument(
                    "shape pointer must not be null when rank is nonzero".into(),
                ));
            }
            // SAFETY: caller promises `rank` readable u64 dimensions for the call.
            unsafe { slice::from_raw_parts(shape, rank) }
        };
        let bytes = if data_len == 0 {
            &[][..]
        } else {
            if data.is_null() {
                return Err(Error::InvalidArgument(
                    "data pointer must not be null when data_len is nonzero".into(),
                ));
            }
            // SAFETY: caller promises `data_len` readable bytes for the call.
            unsafe { slice::from_raw_parts(data, data_len) }
        };
        let tensor = decode_input_tensor(dtype_code, shape_dims, bytes)?;
        let mut state = lock_state(&session.state);
        let Some(inner) = state.session.as_ref() else {
            return Err(Error::Internal("session has no execution plan".into()));
        };
        let spec = inner
            .input_specs()
            .iter()
            .find(|spec| spec.name == name)
            .ok_or_else(|| {
                Error::InvalidArgument(format!("input '{name}' is not declared by this model"))
            })?;
        if tensor.dtype() != spec.dtype {
            return Err(Error::UnsupportedDataType(format!(
                "input '{name}' expects {}, got {}",
                spec.dtype,
                tensor.dtype()
            )));
        }
        if tensor.shape() != &spec.shape {
            return Err(Error::InvalidShape(format!(
                "input '{name}' expects shape {}, got {}",
                spec.shape,
                tensor.shape()
            )));
        }
        state.pending.insert(name.to_string(), Arc::new(tensor));
        Ok(())
    });
    match outcome {
        Ok(()) => 0,
        Err(()) => -1,
    }
}

/// Remove all pending inputs. Null/stale/unknown handles are no-ops; busy or
/// closing sessions are also a no-op (void API has no error channel).
#[no_mangle]
pub unsafe extern "C" fn edge_session_clear_inputs(session: *mut EdgeSession) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Ok(session) = lookup_session(session) else {
            return;
        };
        let Ok(_gate) = acquire_session_gate(&session) else {
            return;
        };
        lock_state(&session.state).pending.clear();
    }));
}

/// Execute the session with all currently pending inputs.
///
/// Same-session concurrent calls are rejected with `EXECUTION_ERROR` and a
/// stable "session is busy..." message. A concurrent `edge_session_free` may
/// either close the handle before lookup (this call fails with an invalid
/// handle error) or wait for this call to finish; it never frees resources
/// still in use.
#[no_mangle]
pub unsafe extern "C" fn edge_session_run(
    session: *mut EdgeSession,
    out_error: *mut *mut EdgeError,
) -> *mut EdgeResult {
    match ffi_guard(out_error, || {
        let session = lookup_session(session)?;
        let _gate = acquire_session_gate(&session)?;
        let outcome = {
            let mut state = lock_state(&session.state);
            let SessionState { session, pending } = &mut *state;
            let Some(inner) = session.as_mut() else {
                return Err(Error::Internal("session has no execution plan".into()));
            };
            inner.run_named_shared(pending)?
        };
        let metadata = outcome
            .outputs()
            .keys()
            .map(|name| {
                let shape = outcome
                    .output(name)
                    .map(|tensor| {
                        tensor
                            .shape()
                            .dims()
                            .iter()
                            .map(|&dim| dim as u64)
                            .collect()
                    })
                    .unwrap_or_default();
                Ok(OutputMeta {
                    name: CString::new(name.as_bytes()).map_err(|_| {
                        Error::InvalidArgument(
                            "output name contains an embedded NUL and cannot cross the C API"
                                .into(),
                        )
                    })?,
                    shape,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(register_result(outcome, metadata))
    }) {
        Ok(result) => result,
        Err(()) => ptr::null_mut(),
    }
}

// ---------------------------------------------------------------------------
// Result access and statistics
// ---------------------------------------------------------------------------

/// Free a result handle. Null/stale/double-free handles are safe no-ops.
/// Output pointers already returned remain valid only until this free returns;
/// do not use them after free.
#[no_mangle]
pub unsafe extern "C" fn edge_result_free(result: *mut EdgeResult) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(id) = handle_id(result) {
            let _ = registry().results.remove(id);
        }
    }));
}

/// Number of outputs, or zero for null/stale/unknown result handles.
#[no_mangle]
pub unsafe extern "C" fn edge_result_output_count(result: *const EdgeResult) -> usize {
    let Some(id) = handle_id(result) else {
        return 0;
    };
    registry()
        .results
        .get(id)
        .map(|result| result.metadata.len())
        .unwrap_or(0)
}

/// Get a borrowed output name by deterministic index (ascending name order).
#[no_mangle]
pub unsafe extern "C" fn edge_result_output_name(
    result: *const EdgeResult,
    index: usize,
    out_name: *mut *const c_char,
    out_name_len: *mut usize,
    out_error: *mut *mut EdgeError,
) -> i32 {
    let outcome = ffi_guard(out_error, || {
        let result = lookup_result(result)?;
        if out_name.is_null() || out_name_len.is_null() {
            return Err(Error::InvalidArgument(
                "output name pointers must not be null".into(),
            ));
        }
        let metadata = result.metadata.get(index).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "output index {index} is out of range for {} outputs",
                result.metadata.len()
            ))
        })?;
        // SAFETY: caller promises writable out pointers.
        unsafe {
            *out_name = metadata.name.as_ptr();
            *out_name_len = metadata.name.as_bytes().len();
        }
        Ok(())
    });
    match outcome {
        Ok(()) => 0,
        Err(()) => -1,
    }
}

fn output_shape_ptr<'a>(result: &'a EdgeResult, name: &str) -> Option<&'a [u64]> {
    result
        .metadata
        .iter()
        .find(|metadata| metadata.name.as_bytes() == name.as_bytes())
        .map(|metadata| metadata.shape.as_slice())
}

macro_rules! output_typed_accessor {
    ($function:ident, $rust_type:ty, $dtype:expr, $borrow:ident) => {
        /// Borrow a typed output buffer and its shape metadata.
        ///
        /// Returned pointers remain valid until the result is freed. Stale or
        /// wrong-type handles return an error without dereferencing the token.
        #[no_mangle]
        pub unsafe extern "C" fn $function(
            result: *const EdgeResult,
            name: *const c_char,
            out_data: *mut *const $rust_type,
            out_shape: *mut *const u64,
            out_rank: *mut usize,
            out_len: *mut usize,
            out_error: *mut *mut EdgeError,
        ) -> i32 {
            let outcome = ffi_guard(out_error, || {
                let result = lookup_result(result)?;
                if out_data.is_null()
                    || out_shape.is_null()
                    || out_rank.is_null()
                    || out_len.is_null()
                {
                    return Err(Error::InvalidArgument(
                        "all output accessor pointers must not be null".into(),
                    ));
                }
                // SAFETY: caller contract: valid NUL-terminated UTF-8 name.
                let name = unsafe { c_string(name, "output name") }?;
                let tensor = result.result.output(name).ok_or_else(|| {
                    Error::InvalidArgument(format!("output '{name}' does not exist"))
                })?;
                if tensor.dtype() != $dtype {
                    return Err(Error::UnsupportedDataType(format!(
                        "output '{name}' is {}, not {}",
                        tensor.dtype(),
                        $dtype.name()
                    )));
                }
                let data = tensor.$borrow()?;
                let shape = output_shape_ptr(&result, name).ok_or_else(|| {
                    Error::Internal(format!("shape metadata missing for output '{name}'"))
                })?;
                // SAFETY: caller promises writable output pointer slots.
                unsafe {
                    *out_data = data.as_ptr();
                    *out_shape = shape.as_ptr();
                    *out_rank = shape.len();
                    *out_len = data.len();
                }
                Ok(())
            });
            match outcome {
                Ok(()) => 0,
                Err(()) => -1,
            }
        }
    };
}

output_typed_accessor!(edge_result_output_f32, f32, DType::F32, as_f32);
output_typed_accessor!(edge_result_output_i32, i32, DType::I32, as_i32);
output_typed_accessor!(edge_result_output_i64, i64, DType::I64, as_i64);
output_typed_accessor!(edge_result_output_u8, u8, DType::U8, as_u8);

fn with_stats<T>(
    result: *const EdgeResult,
    read: impl FnOnce(&edge_runtime::ExecutionStats) -> T,
) -> Option<T> {
    let id = handle_id(result)?;
    let result = registry().results.get(id)?;
    Some(read(result.result.stats()))
}

/// Total inference wall time in nanoseconds, or zero for invalid handles.
#[no_mangle]
pub unsafe extern "C" fn edge_result_elapsed_ns(result: *const EdgeResult) -> u64 {
    with_stats(result, |stats| stats.total_elapsed_ns).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn edge_result_kernel_elapsed_ns(result: *const EdgeResult) -> u64 {
    with_stats(result, |stats| stats.total_op_elapsed_ns).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn edge_result_nodes_executed(result: *const EdgeResult) -> usize {
    with_stats(result, |stats| stats.nodes_executed).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn edge_result_workspace_peak_bytes(result: *const EdgeResult) -> usize {
    with_stats(result, |stats| stats.workspace.peak_in_use_bytes).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn edge_result_workspace_allocations(result: *const EdgeResult) -> u64 {
    with_stats(result, |stats| stats.workspace.allocations).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn edge_result_workspace_reuses(result: *const EdgeResult) -> u64 {
    with_stats(result, |stats| stats.workspace.reuses).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn edge_result_output_copies(result: *const EdgeResult) -> usize {
    with_stats(result, |stats| stats.output_copies).unwrap_or(0)
}

/// ABI 5 generation implemented by this library (runtime 0.7.0).
#[no_mangle]
pub extern "C" fn edge_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn edge_runtime_arch() -> *const c_char {
    ARCH_C.as_ptr().cast()
}

/// 1 if feature detection + session mode selected a SIMD path; 0 scalar;
/// -1 for null/stale/wrong-type/busy/closing session handles.
#[no_mangle]
pub unsafe extern "C" fn edge_session_simd_active(session: *const EdgeSession) -> i32 {
    let Ok(session) = lookup_session(session) else {
        return -1;
    };
    let Ok(_gate) = acquire_session_gate(&session) else {
        return -1;
    };
    let state = lock_state(&session.state);
    match state.session.as_ref() {
        Some(inner) => i32::from(inner.simd_active()),
        None => -1,
    }
}

/// P3 C struct mirroring the categories of Rust `MemoryReport`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EdgeMemoryReport {
    pub model_constant_bytes: usize,
    pub input_bytes: usize,
    pub output_bytes: usize,
    pub workspace_peak_in_use_bytes: usize,
    pub workspace_reserved_bytes: usize,
    pub workspace_configured_limit_bytes: usize,
    pub worker_threads: usize,
    pub estimated_worker_stack_bytes: usize,
    pub observed_peak_with_worker_stacks_bytes: usize,
}

/// Fill a categorized memory report for a completed run.
#[no_mangle]
pub unsafe extern "C" fn edge_session_memory_report(
    session: *const EdgeSession,
    result: *const EdgeResult,
    out_report: *mut EdgeMemoryReport,
    out_error: *mut *mut EdgeError,
) -> i32 {
    let outcome = ffi_guard(out_error, || {
        if out_report.is_null() {
            return Err(Error::InvalidArgument("out_report must not be null".into()));
        }
        let session = lookup_session(session)?;
        let result = lookup_result(result)?;
        let _gate = acquire_session_gate(&session)?;
        let state = lock_state(&session.state);
        let inner = state
            .session
            .as_ref()
            .ok_or_else(|| Error::Internal("session has no execution plan".into()))?;
        let input_bytes = state.pending.values().map(|tensor| tensor.byte_len()).sum();
        let report = inner.memory_report_for_input_bytes(input_bytes, &result.result);
        // SAFETY: validated non-null writable pointer.
        unsafe {
            *out_report = EdgeMemoryReport {
                model_constant_bytes: report.model_constant_bytes,
                input_bytes: report.input_bytes,
                output_bytes: report.output_bytes,
                workspace_peak_in_use_bytes: report.workspace_peak_in_use_bytes,
                workspace_reserved_bytes: report.workspace_reserved_bytes,
                workspace_configured_limit_bytes: report.workspace_configured_limit_bytes,
                worker_threads: report.worker_threads,
                estimated_worker_stack_bytes: report.estimated_worker_stack_bytes,
                observed_peak_with_worker_stacks_bytes: report
                    .observed_peak_with_worker_stacks_bytes,
            };
        }
        Ok(())
    });
    match outcome {
        Ok(()) => 0,
        Err(()) => -1,
    }
}

#[cfg(test)]
#[allow(clippy::manual_dangling_ptr)]
mod tests {
    use super::*;

    #[test]
    fn registry_ids_are_unique_and_never_reused() {
        let first = next_handle_id();
        let second = next_handle_id();
        assert_ne!(first, second);
        assert!(first >= HANDLE_BASE);
        assert!(second >= HANDLE_BASE);
        // Freed tokens are never reissued even after registry removal.
        let table: HandleTable<usize> = HandleTable::new();
        table.insert(first, 7);
        assert_eq!(table.get(first), Some(7));
        assert_eq!(table.remove(first), Some(7));
        assert_eq!(table.remove(first), None);
        let third = next_handle_id();
        assert!(third > second);
        assert_ne!(third, first);
    }

    #[test]
    fn registry_rejects_unknown_and_wrong_type_handles_without_deref() {
        // Arbitrary small/high integer values are simply absent from the tables.
        assert!(lookup_runtime(0xdeadbeef as *const EdgeRuntime).is_err());
        assert!(lookup_session(0x1000 as *const EdgeSession).is_err());
        assert!(lookup_result(0x1 as *const EdgeResult).is_err());
        assert!(lookup_error(0x2 as *const EdgeError).is_none());
        assert!(!unsafe { edge_error_code(0x3 as *const EdgeError) }.is_null());
        // Register a runtime as runtime; passing its token to model lookup must fail.
        let runtime = register_runtime(Runtime::with_defaults().unwrap());
        assert!(lookup_runtime(runtime).is_ok());
        assert!(lookup_model(runtime.cast()).is_err());
        unsafe { edge_runtime_free(runtime) };
        assert!(lookup_runtime(runtime).is_err());
        unsafe { edge_runtime_free(runtime) }; // double free is a no-op
        assert!(lookup_runtime(runtime).is_err());
    }

    #[test]
    fn concurrent_registration_and_removal_are_safe() {
        let table: Arc<HandleTable<Arc<usize>>> = Arc::new(HandleTable::new());
        let mut threads = Vec::new();
        for _ in 0..4 {
            let table = Arc::clone(&table);
            threads.push(std::thread::spawn(move || {
                for index in 0..200 {
                    let id = next_handle_id();
                    table.insert(id, Arc::new(index));
                    assert!(table.get(id).is_some());
                    let _ = table.remove(id);
                    assert!(table.get(id).is_none());
                }
            }));
        }
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(table.len(), 0);
    }
}
