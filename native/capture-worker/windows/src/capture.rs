use crate::{
    display_color::DisplayColor,
    pixels,
    protocol::{Failure, Request, Target},
};
use serde_json::{json, Value};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    thread,
    time::{Duration, Instant},
};
use windows::{
    core::{factory, Interface},
    Foundation::{TimeSpan, TypedEventHandler},
    Graphics::{
        Capture::{
            Direct3D11CaptureFrame, Direct3D11CaptureFramePool, GraphicsCaptureItem,
            GraphicsCaptureSession,
        },
        DirectX::{Direct3D11::IDirect3DDevice, DirectXPixelFormat},
        SizeInt32,
    },
    Win32::{
        Foundation::{CloseHandle, E_NOINTERFACE, FILETIME, HANDLE, HMODULE, HWND, POINT, RECT},
        Graphics::{
            Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0},
            Direct3D11::*,
            Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS},
            Dxgi::{Common::*, IDXGIDevice},
            Gdi::{
                ClientToScreen, GetMonitorInfoW, MonitorFromPoint, MonitorFromWindow, HMONITOR,
                MONITORINFO, MONITOR_DEFAULTTONEAREST, MONITOR_DEFAULTTOPRIMARY,
            },
        },
        System::{
            Performance::{QueryPerformanceCounter, QueryPerformanceFrequency},
            Threading::{GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION},
            WinRT::{
                Direct3D11::{CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess},
                Graphics::Capture::IGraphicsCaptureItemInterop,
                RoInitialize, RoUninitialize, RO_INIT_MULTITHREADED,
            },
        },
        UI::{
            HiDpi::{
                GetDpiForWindow, SetProcessDpiAwarenessContext,
                DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
            },
            WindowsAndMessaging::{GetClientRect, GetWindowThreadProcessId, IsIconic, IsWindow},
        },
    },
};

impl From<windows::core::Error> for Failure {
    fn from(error: windows::core::Error) -> Self {
        Self::new(
            if device_loss_hresult(error.code().0 as u32) {
                "device_lost"
            } else {
                "native_error"
            },
            format!(
                "{} (HRESULT 0x{:08X})",
                error.message(),
                error.code().0 as u32
            ),
        )
    }
}
fn ensure_dpi_awareness() -> Result<(), Failure> {
    static DPI: std::sync::OnceLock<Result<(), Failure>> = std::sync::OnceLock::new();
    DPI.get_or_init(|| unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
            .map_err(Failure::from)
    })
    .clone()
}
fn device_loss_hresult(code: u32) -> bool {
    matches!(code, 0x887A0005 | 0x887A0006 | 0x887A0007 | 0x887A0020)
}
fn can_recover_device(error: &Failure, recovered: bool) -> bool {
    error.code == "device_lost" && !recovered
}
fn optional_frame<T>(result: windows::core::Result<T>) -> windows::core::Result<Option<T>> {
    match result {
        Ok(frame) => Ok(Some(frame)),
        // TryGetNextFrame returns null for an empty pool; windows-rs projects it as S_OK.
        Err(error) if error.code().0 == 0 => Ok(None),
        Err(error) => Err(error),
    }
}
fn clock() -> Result<f64, Failure> {
    unsafe {
        let (mut ticks, mut frequency) = (0, 0);
        QueryPerformanceCounter(&mut ticks)?;
        QueryPerformanceFrequency(&mut frequency)?;
        Ok(ticks as f64 / frequency as f64)
    }
}
#[derive(Clone)]
struct Frame {
    metadata: Value,
    pixels: Arc<Vec<u8>>,
    layout: LayoutKey,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum ReadbackMode {
    #[default]
    OnDemand,
    Continuous,
}

#[derive(Clone, Copy, Default)]
enum CaptureDemand {
    #[default]
    Idle,
    Waiting(Instant),
    Fulfilled,
}

#[derive(Default)]
struct State {
    latest: Option<Frame>,
    candidate_ready_at: Option<Instant>,
    demand: CaptureDemand,
    error: Option<Failure>,
}
impl State {
    fn candidate_ready(&self, now: Instant) -> bool {
        self.candidate_ready_at.is_some_and(|ready| ready <= now)
    }

    fn readback_ready(&self, now: Instant, mode: ReadbackMode) -> bool {
        self.candidate_ready(now)
            && (mode == ReadbackMode::Continuous
                || matches!(self.demand, CaptureDemand::Waiting(deadline) if now < deadline))
    }

    fn replace_live(
        &mut self,
        latest: Option<Frame>,
        error: Option<Failure>,
        closed: &AtomicBool,
        stop: &AtomicBool,
    ) -> Result<(), Failure> {
        // Call only while holding the state lock: terminal callbacks must never be cleared by publication.
        ensure_live(closed, stop)?;
        self.demand = match (self.demand, latest.is_some()) {
            (CaptureDemand::Waiting(deadline), true) if Instant::now() < deadline => {
                CaptureDemand::Fulfilled
            }
            (CaptureDemand::Fulfilled, false) => CaptureDemand::Idle,
            (demand, _) => demand,
        };
        self.latest = latest;
        self.candidate_ready_at = None;
        self.error = error;
        Ok(())
    }
}
fn ensure_live(closed: &AtomicBool, stop: &AtomicBool) -> Result<(), Failure> {
    if closed.load(Ordering::Acquire) {
        return Err(Failure::new("target_closed", "GraphicsCaptureItem closed"));
    }
    if stop.load(Ordering::Acquire) {
        return Err(Failure::new("closed", "Capture source stopped"));
    }
    Ok(())
}
type Shared = Arc<(Mutex<State>, Condvar)>;

#[derive(Default)]
pub struct Worker {
    session: Option<Source>,
    mode: ReadbackMode,
    pub must_exit: bool,
}
struct Source {
    id: String,
    target: Target,
    process_created: u64,
    shared: Shared,
    stop: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
    done: mpsc::Receiver<()>,
}
impl Worker {
    pub fn for_recording() -> Self {
        Self {
            mode: ReadbackMode::Continuous,
            ..Self::default()
        }
    }

    pub fn execute(&mut self, request: Request) -> Result<(Value, Arc<Vec<u8>>), Failure> {
        match request.op.as_str() {
            "open" => {
                if !self.close() {
                    return Err(Failure::new(
                        "shutdown_timeout",
                        "Previous capture source did not stop; worker must exit",
                    ));
                }
                let source = match Source::start(
                    request.session_id.clone(),
                    request.target.unwrap(),
                    request.max_fps.unwrap_or(10),
                    self.mode,
                ) {
                    Ok(source) => source,
                    Err(error) => {
                        self.must_exit = error.code == "startup_timeout";
                        return Err(error);
                    }
                };
                self.session = Some(source);
                Ok((
                    json!({"backend":"windows_graphics_capture","session_id":request.session_id,"clock_now":clock()?}),
                    Arc::new(Vec::new()),
                ))
            }
            "capture" => {
                let source = self
                    .session
                    .as_ref()
                    .filter(|source| source.id == request.session_id)
                    .ok_or_else(|| {
                        Failure::new("invalid_session", "Session is closed or does not match")
                    })?;
                let frame =
                    source.frame(Duration::from_millis(request.timeout_ms.unwrap_or(2000)))?;
                Ok((frame.metadata, frame.pixels))
            }
            "close" => {
                if self
                    .session
                    .as_ref()
                    .is_some_and(|source| source.id != request.session_id)
                {
                    return Err(Failure::new("invalid_session", "Session does not match"));
                }
                if !self.close() {
                    return Err(Failure::new(
                        "shutdown_timeout",
                        "Capture shutdown exceeded 2 seconds; worker must exit",
                    ));
                }
                Ok((json!({}), Arc::new(Vec::new())))
            }
            _ => unreachable!(),
        }
    }
    pub fn close(&mut self) -> bool {
        if let Some(source) = self.session.take() {
            source.stop.store(true, Ordering::Release);
            let mut state = source.shared.0.lock().unwrap();
            state.latest = None;
            state.candidate_ready_at = None;
            state.error = Some(Failure::new("closed", "Session was closed"));
            source.shared.1.notify_all();
            drop(state);
            if source.done.recv_timeout(Duration::from_secs(2)).is_err() {
                self.must_exit = true;
                return false;
            }
        }
        true
    }
}
impl Source {
    fn start(id: String, target: Target, fps: u32, mode: ReadbackMode) -> Result<Self, Failure> {
        let shared: Shared = Default::default();
        let stop = Arc::new(AtomicBool::new(false));
        let closed = Arc::new(AtomicBool::new(false));
        let thread_closed = closed.clone();
        let (ready_tx, ready_rx) = mpsc::channel();
        let (done_tx, done) = mpsc::channel();
        let (thread_shared, thread_stop, thread_id, thread_target) =
            (shared.clone(), stop.clone(), id.clone(), target.clone());
        thread::spawn(move || {
            let result = unsafe {
                run_source(
                    &thread_id,
                    thread_target,
                    Duration::from_secs_f64(1.0 / fps as f64),
                    mode,
                    &thread_shared,
                    &thread_stop,
                    thread_closed,
                    ready_tx,
                )
            };
            if let Err(error) = result {
                let mut state = thread_shared.0.lock().unwrap();
                state.latest = None;
                state.candidate_ready_at = None;
                state.error = Some(error);
                thread_shared.1.notify_all();
            }
            let _ = done_tx.send(());
        });
        match ready_rx.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok(process_created)) => Ok(Self {
                id,
                target,
                process_created,
                shared,
                stop,
                closed,
                done,
            }),
            Ok(Err(error)) => Err(error),
            Err(_) => {
                // A stuck GPU/COM call cannot safely be killed as a thread. Terminate this helper after reporting.
                stop.store(true, Ordering::Release);
                Err(Failure::new(
                    "startup_timeout",
                    "Native capture startup exceeded 10 seconds; restart helper",
                ))
            }
        }
    }
    fn frame(&self, timeout: Duration) -> Result<Frame, Failure> {
        self.wait_frame(timeout, |frame| unsafe {
            validate_cached(&self.target, self.process_created, frame)
        })
    }
    fn wait_frame(
        &self,
        timeout: Duration,
        validate: impl Fn(&mut Frame) -> Result<(), Failure>,
    ) -> Result<Frame, Failure> {
        let deadline = Instant::now() + timeout;
        let mut state = self.shared.0.lock().unwrap();
        let result = loop {
            if let Err(error) = ensure_live(&self.closed, &self.stop) {
                break Err(error);
            }
            if let Some(error) = &state.error {
                break Err(error.clone());
            }
            let now = Instant::now();
            let fulfilled = matches!(state.demand, CaptureDemand::Fulfilled);
            if now >= deadline && !fulfilled {
                break Err(Failure::new(
                    "capture_timeout",
                    "No valid native frame arrived before the deadline",
                ));
            }
            if fulfilled || !state.candidate_ready(now) {
                if let Some(frame) = &state.latest {
                    let mut frame = frame.clone();
                    // Validate cached static content at request time as well as on native frame arrival.
                    match validate(&mut frame) {
                        Ok(()) => break ensure_live(&self.closed, &self.stop).map(|()| frame),
                        Err(error) => {
                            state.latest = None;
                            if error.code != "layout_changed" {
                                break Err(error);
                            }
                            // The producer will publish the new layout; never return stale pixels.
                        }
                    }
                }
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            state.demand = CaptureDemand::Waiting(deadline);
            self.shared.1.notify_all();
            state = self.shared.1.wait_timeout(state, remaining).unwrap().0;
        };
        state.demand = CaptureDemand::Idle;
        result
    }
}

type Geometry = ([i32; 4], [i32; 4]);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LayoutKey {
    width: i32,
    height: i32,
    client: [i32; 4],
    monitor: usize,
    dpi: u32,
}

struct Layout {
    key: LayoutKey,
    surface: [i32; 4],
    client: [i32; 4],
}
impl Layout {
    fn new((surface, client): Geometry, monitor: usize, dpi: u32) -> Self {
        Self {
            key: LayoutKey {
                width: surface[2],
                height: surface[3],
                client: [
                    client[0] - surface[0],
                    client[1] - surface[1],
                    client[2],
                    client[3],
                ],
                monitor,
                dpi,
            },
            surface,
            client,
        }
    }

    fn validate_cached(&self, frame: &mut Frame) -> Result<(), Failure> {
        if self.key != frame.layout {
            return Err(Failure::new(
                "layout_changed",
                "Cached frame no longer matches target layout",
            ));
        }
        frame.metadata["desktop_bounds"] = json!(self.surface);
        Ok(())
    }
}

struct Candidate {
    source_time: f64,
    acquired_at: f64,
    content: [i32; 4],
}

// Return each WGC buffer before the next poll or CPU readback.
struct PoolFrame(Direct3D11CaptureFrame);
impl Drop for PoolFrame {
    fn drop(&mut self) {
        let _ = self.0.Close();
    }
}

struct Native {
    item: GraphicsCaptureItem,
    pool: Direct3D11CaptureFramePool,
    session: GraphicsCaptureSession,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    winrt_device: IDirect3DDevice,
    color: DisplayColor,
    size: SizeInt32,
    snapshot: Option<ID3D11Texture2D>,
    staging: Option<ID3D11Texture2D>,
    closed: Arc<AtomicBool>,
    closed_token: Option<i64>,
    target: Target,
    process: Option<HANDLE>,
    process_created: u64,
}
impl Drop for Native {
    fn drop(&mut self) {
        if let Some(token) = self.closed_token {
            let _ = self.item.RemoveClosed(token);
        }
        let _ = self.session.Close();
        let _ = self.pool.Close();
        if let Some(handle) = self.process {
            unsafe {
                let _ = CloseHandle(handle);
            }
        }
    }
}
struct Apartment;
impl Drop for Apartment {
    fn drop(&mut self) {
        unsafe {
            RoUninitialize();
        }
    }
}

unsafe fn run_source(
    id: &str,
    target: Target,
    frame_interval: Duration,
    mode: ReadbackMode,
    shared: &Shared,
    stop: &AtomicBool,
    closed: Arc<AtomicBool>,
    ready: mpsc::Sender<Result<u64, Failure>>,
) -> Result<(), Failure> {
    let initialized = RoInitialize(RO_INIT_MULTITHREADED).map_err(Failure::from);
    if let Err(error) = initialized {
        let _ = ready.send(Err(error.clone()));
        return Err(error);
    }
    let _apartment = Apartment;
    let (mut native, initial_layout, mut valid_after) = match Native::open(
        target.clone(),
        frame_interval,
        shared.clone(),
        closed.clone(),
    ) {
        Ok(started) => started,
        Err(error) => {
            let _ = ready.send(Err(error.clone()));
            return Err(error);
        }
    };
    let _ = ready.send(Ok(native.process_created));
    let (mut sequence, mut epoch) = (0u64, 1u64);
    let mut layout = Some(initial_layout.key);
    let mut next_color_check = Instant::now();
    let mut next_copy = Instant::now();
    let process_created = native.process_created;
    let mut recovered_device = false;
    loop {
        let outcome = (|| -> Result<(), Failure> {
            let mut candidate = None;
            while !stop.load(Ordering::Acquire) {
                ensure_live(&native.closed, stop)?;
                let current = match native.geometry() {
                    Ok(current) => current,
                    Err(error) if error.code == "minimized" => {
                        candidate = None;
                        layout = None;
                        let mut state = shared.0.lock().unwrap();
                        state.replace_live(None, Some(error), &native.closed, stop)?;
                        shared.1.notify_all();
                        drop(state);
                        thread::sleep(Duration::from_millis(10));
                        continue;
                    }
                    Err(error) => return Err(error),
                };
                if layout != Some(current.key) {
                    candidate = None;
                    next_color_check = Instant::now();
                    epoch += 1;
                    valid_after = clock()?;
                    shared
                        .0
                        .lock()
                        .unwrap()
                        .replace_live(None, None, &native.closed, stop)?;
                    layout = Some(current.key);
                }

                // Drain at most the pool capacity and copy only the newest queued frame.
                let mut arrived = None;
                for _ in 0..2 {
                    let Some(frame) = optional_frame(native.pool.TryGetNextFrame())? else {
                        break;
                    };
                    arrived = Some(PoolFrame(frame));
                }
                let size = match &arrived {
                    Some(frame) => frame.0.ContentSize()?,
                    None => native.size,
                };
                let prior_format = native.color.format();
                let now = Instant::now();
                let format = if now >= next_color_check {
                    next_color_check = now + Duration::from_secs(1);
                    native.color.refresh(target_monitor(&target))
                } else {
                    prior_format
                };
                if size != native.size || format != prior_format {
                    // Release every checked-out buffer and invalidate pixels before recreating the pool.
                    drop(arrived);
                    candidate = None;
                    pixels::dimensions(size.Width, size.Height)?;
                    shared
                        .0
                        .lock()
                        .unwrap()
                        .replace_live(None, None, &native.closed, stop)?;
                    epoch += 1;
                    valid_after = clock()?;
                    native.recreate_pool(format, size)?;
                    continue;
                }

                let Layout {
                    surface, client, ..
                } = current;
                if let Some(frame) = arrived {
                    let source_time = frame.0.SystemRelativeTime()?.Duration as f64 / 10_000_000.0;
                    if source_time >= valid_after
                        && surface[2] == size.Width
                        && surface[3] == size.Height
                    {
                        match pixels::client_rect(surface, client, size.Width, size.Height) {
                            Ok(content) => {
                                let acquired_at = clock()?;
                                let copied = native.snapshot(&frame.0);
                                drop(frame);
                                copied?;
                                candidate = Some(Candidate {
                                    source_time,
                                    acquired_at,
                                    content,
                                });
                                shared.0.lock().unwrap().candidate_ready_at = Some(next_copy);
                            }
                            Err(error) if error.code == "layout_changed" => (),
                            Err(error) => return Err(error),
                        }
                    }
                }

                let should_readback = candidate.is_some()
                    && shared
                        .0
                        .lock()
                        .unwrap()
                        .readback_ready(Instant::now(), mode);
                let frame = if should_readback {
                    ensure_live(&native.closed, stop)?;
                    let Candidate {
                        source_time,
                        acquired_at,
                        content,
                    } = candidate.take().unwrap();
                    let bytes = native.readback()?;
                    let surface = match native.geometry() {
                        Ok(after) if after.key == current.key => after.surface,
                        Ok(_) => {
                            layout = None;
                            shared.0.lock().unwrap().replace_live(
                                None,
                                None,
                                &native.closed,
                                stop,
                            )?;
                            continue;
                        }
                        Err(error) if error.code == "minimized" => {
                            layout = None;
                            shared.0.lock().unwrap().replace_live(
                                None,
                                Some(error),
                                &native.closed,
                                stop,
                            )?;
                            shared.1.notify_all();
                            continue;
                        }
                        Err(error) => return Err(error),
                    };
                    let (scope, window_id, pid) = match native.target {
                        Target::Window { window_id, pid } => {
                            ("selected_window", Some(window_id), Some(pid))
                        }
                        Target::Display { .. } => ("display", None, None),
                    };
                    let source_pixel_format =
                        if format == DirectXPixelFormat::B8G8R8A8UIntNormalized {
                            "BGRA8"
                        } else {
                            "RGBA16F"
                        };
                    let metadata = json!({"backend":"windows_graphics_capture","scope":scope,"session_id":id,"window_id":window_id,"pid":pid,"width":size.Width,"height":size.Height,"row_stride":size.Width*4,"pixel_format":"BGRA8","source_pixel_format":source_pixel_format,"content_rect":content,"desktop_bounds":surface,"frame_sequence":sequence + 1,"source_time":source_time,"acquired_at":acquired_at,"layout_epoch":epoch});
                    Some(Frame {
                        metadata,
                        pixels: Arc::new(bytes),
                        layout: current.key,
                    })
                } else {
                    None
                };
                native.check_device()?;
                if let Some(frame) = frame {
                    sequence += 1;
                    let mut state = shared.0.lock().unwrap();
                    state.replace_live(Some(frame), None, &native.closed, stop)?;
                    shared.1.notify_all();
                    next_copy = Instant::now() + frame_interval;
                }
                let state = shared.0.lock().unwrap();
                if !state.readback_ready(Instant::now(), mode) {
                    // Capture requests wake the producer between pool polls.
                    drop(
                        shared
                            .1
                            .wait_timeout(state, Duration::from_millis(5))
                            .unwrap(),
                    );
                }
            }
            Ok(())
        })();
        let Err(mut error) = outcome else {
            return Ok(());
        };
        if let Err(removed) = native.device.GetDeviceRemovedReason() {
            error = Failure::new(
                "device_lost",
                format!(
                    "{}; D3D11 removal: {} (HRESULT 0x{:08X})",
                    error.message,
                    removed.message(),
                    removed.code().0 as u32
                ),
            );
        }
        if !can_recover_device(&error, recovered_device) {
            return Err(error);
        }
        ensure_live(&closed, stop)?;
        // Clear pixels before replacing the GPU source; sequence/epoch remain session-owned.
        shared
            .0
            .lock()
            .unwrap()
            .replace_live(None, None, &closed, stop)?;
        native.geometry()?;
        recovered_device = true;
        drop(native);
        let new_layout;
        (native, new_layout, valid_after) = Native::open(
            target.clone(),
            frame_interval,
            shared.clone(),
            closed.clone(),
        )
        .map_err(|reopen| {
            Failure::new(
                reopen.code,
                format!("{}; recovery failed: {}", error.message, reopen.message),
            )
        })?;
        if native.process_created != process_created {
            return Err(Failure::new(
                "identity_changed",
                "Selected process changed during device recovery",
            ));
        }
        epoch += 1;
        layout = Some(new_layout.key);
        next_color_check = Instant::now();
        next_copy = Instant::now();
    }
}

impl Native {
    unsafe fn open(
        target: Target,
        frame_interval: Duration,
        shared: Shared,
        closed: Arc<AtomicBool>,
    ) -> Result<(Self, Layout, f64), Failure> {
        ensure_dpi_awareness()?;
        if !GraphicsCaptureSession::IsSupported()? {
            return Err(Failure::new(
                "unsupported_capture",
                "Windows Graphics Capture is unavailable",
            ));
        }
        let interop: IGraphicsCaptureItemInterop =
            factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()?;
        let item = match target {
            Target::Window { window_id, .. } => {
                let window = HWND(window_id as usize as *mut _);
                interop
                    .CreateForWindow::<GraphicsCaptureItem>(window)
                    .map_err(|error| window_error(window, error))?
            }
            Target::Display { display_id } => {
                interop.CreateForMonitor::<GraphicsCaptureItem>(monitor(display_id))?
            }
        };
        let size = item.Size()?;
        pixels::dimensions(size.Width, size.Height)?;
        let (mut device, mut context) = (None, None);
        D3D11CreateDevice(
            None,
            D3D_DRIVER_TYPE_HARDWARE,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&[D3D_FEATURE_LEVEL_11_0]),
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )?;
        let device =
            device.ok_or_else(|| Failure::new("native_error", "D3D11 device was not returned"))?;
        let context = context
            .ok_or_else(|| Failure::new("native_error", "D3D11 context was not returned"))?;
        let dxgi: IDXGIDevice = device.cast()?;
        let winrt_device: IDirect3DDevice = CreateDirect3D11DeviceFromDXGIDevice(&dxgi)?.cast()?;
        let color = DisplayColor::new(target_monitor(&target));
        let pool =
            Direct3D11CaptureFramePool::CreateFreeThreaded(&winrt_device, color.format(), 2, size)?;
        let session = pool.CreateCaptureSession(&item)?;
        session.SetIsCursorCaptureEnabled(false)?;
        let interval = TimeSpan {
            Duration: frame_interval.as_nanos().div_ceil(100) as i64,
        };
        if let Err(error) = session.SetMinUpdateInterval(interval) {
            // Older Windows builds lack this interface. The worker still caps CPU readback.
            if error.code() != E_NOINTERFACE {
                return Err(error.into());
            }
        }
        // Keep the OS default capture border; never request borderless capture access.
        let (process, process_created) = match target {
            Target::Window { pid, .. } => {
                let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid)?;
                match creation_time(handle) {
                    Ok(created) => (Some(handle), created),
                    Err(error) => {
                        let _ = CloseHandle(handle);
                        return Err(error);
                    }
                }
            }
            _ => (None, 0),
        };
        let mut native = Self {
            item,
            pool,
            session,
            device,
            context,
            winrt_device,
            color,
            size,
            snapshot: None,
            staging: None,
            closed,
            closed_token: None,
            target,
            process,
            process_created,
        };
        let callback_closed = native.closed.clone();
        native.closed_token = Some(native.item.Closed(&TypedEventHandler::new(move |_, _| {
            callback_closed.store(true, Ordering::Release);
            let mut state = shared.0.lock().unwrap();
            state.latest = None;
            state.candidate_ready_at = None;
            state.error = Some(Failure::new("target_closed", "GraphicsCaptureItem closed"));
            shared.1.notify_all();
            Ok(())
        }))?);
        let layout = native.geometry()?;
        // Take the initial layout fence before capture starts, so the first static WGC frame qualifies.
        let started_at = clock()?;
        native.session.StartCapture()?;
        Ok((native, layout, started_at))
    }
    unsafe fn geometry(&self) -> Result<Layout, Failure> {
        capture_layout(&self.target, self.process, self.process_created)
    }

    unsafe fn recreate_pool(
        &mut self,
        format: DirectXPixelFormat,
        size: SizeInt32,
    ) -> Result<(), Failure> {
        self.snapshot = None;
        self.staging = None;
        self.pool.Recreate(&self.winrt_device, format, 2, size)?;
        self.size = size;
        Ok(())
    }

    unsafe fn check_device(&self) -> Result<(), Failure> {
        self.device.GetDeviceRemovedReason().map_err(|error| {
            Failure::new(
                "device_lost",
                format!(
                    "D3D11 device removed: {} (HRESULT 0x{:08X}); session invalidated",
                    error.message(),
                    error.code().0 as u32
                ),
            )
        })
    }

    // Both owned textures use this descriptor and this device for the lifetime of the pool.
    fn texture_desc(&self, usage: D3D11_USAGE, cpu_access: u32) -> D3D11_TEXTURE2D_DESC {
        D3D11_TEXTURE2D_DESC {
            Width: self.size.Width as u32,
            Height: self.size.Height as u32,
            MipLevels: 1,
            ArraySize: 1,
            Format: if self.color.format() == DirectXPixelFormat::B8G8R8A8UIntNormalized {
                DXGI_FORMAT_B8G8R8A8_UNORM
            } else {
                DXGI_FORMAT_R16G16B16A16_FLOAT
            },
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: usage,
            CPUAccessFlags: cpu_access,
            ..Default::default()
        }
    }

    unsafe fn create_texture(
        &self,
        desc: &D3D11_TEXTURE2D_DESC,
    ) -> Result<ID3D11Texture2D, Failure> {
        let mut texture = None;
        self.device
            .CreateTexture2D(desc, None, Some(&mut texture))?;
        texture.ok_or_else(|| Failure::new("native_error", "D3D11 texture was not returned"))
    }

    unsafe fn snapshot(&mut self, frame: &Direct3D11CaptureFrame) -> Result<(), Failure> {
        let access: IDirect3DDxgiInterfaceAccess = frame.Surface()?.cast()?;
        let texture: ID3D11Texture2D = access.GetInterface()?;
        let mut source_desc = D3D11_TEXTURE2D_DESC::default();
        texture.GetDesc(&mut source_desc);
        let desc = self.texture_desc(D3D11_USAGE_DEFAULT, 0);
        if source_desc.Format != desc.Format
            || source_desc.Width < desc.Width
            || source_desc.Height < desc.Height
            || source_desc.SampleDesc.Count != desc.SampleDesc.Count
            || source_desc.SampleDesc.Quality != desc.SampleDesc.Quality
            || texture.GetDevice()? != self.device
        {
            return Err(Failure::new(
                "invalid_texture",
                "Unexpected native capture texture device, format or extent",
            ));
        }
        if self.snapshot.is_none() {
            self.snapshot = Some(self.create_texture(&desc)?);
        }
        let snapshot = self.snapshot.as_ref().unwrap();
        let area = D3D11_BOX {
            right: desc.Width,
            bottom: desc.Height,
            back: 1,
            ..Default::default()
        };
        self.context
            .CopySubresourceRegion(snapshot, 0, 0, 0, 0, &texture, 0, Some(&area));
        Ok(())
    }

    unsafe fn readback(&mut self) -> Result<Vec<u8>, Failure> {
        let desc = self.texture_desc(D3D11_USAGE_STAGING, D3D11_CPU_ACCESS_READ.0 as u32);
        if self.staging.is_none() {
            self.staging = Some(self.create_texture(&desc)?);
        }
        let staging = self.staging.as_ref().unwrap();
        let snapshot = self.snapshot.as_ref().unwrap();
        self.context.CopyResource(staging, snapshot);
        let bgra = desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM;
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        self.context
            .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
        let length = (mapped.RowPitch as usize).checked_mul(desc.Height as usize);
        let result = match length {
            Some(length)
                if !mapped.pData.is_null()
                    && mapped.RowPitch >= desc.Width * if bgra { 4 } else { 8 }
                    && length <= 1024 * 1024 * 1024 =>
            {
                let bytes = std::slice::from_raw_parts(mapped.pData as *const u8, length);
                let read = if bgra {
                    pixels::copy_bgra8
                } else {
                    pixels::convert_rgba16f
                };
                read(
                    bytes,
                    mapped.RowPitch as usize,
                    desc.Width as usize,
                    desc.Height as usize,
                )
            }
            _ => Err(Failure::new(
                "invalid_stride",
                "Mapped native RowPitch exceeds safe extent",
            )),
        };
        self.context.Unmap(staging, 0);
        result
    }
}
unsafe fn creation_time(process: HANDLE) -> Result<u64, Failure> {
    let (mut created, mut exit, mut kernel, mut user) = (
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
    );
    GetProcessTimes(process, &mut created, &mut exit, &mut kernel, &mut user)?;
    Ok(((created.dwHighDateTime as u64) << 32) | created.dwLowDateTime as u64)
}
pub fn selected_window_size(
    window_id: i64,
    pid: u32,
    expected_created: u64,
) -> Result<(u32, u32), Failure> {
    ensure_dpi_awareness()?;
    unsafe {
        let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid)?;
        let result = geometry(
            &Target::Window { window_id, pid },
            Some(process),
            expected_created,
        )
        .and_then(|(bounds, _)| {
            pixels::dimensions(bounds[2], bounds[3])?;
            Ok((bounds[2] as u32, bounds[3] as u32))
        });
        let _ = CloseHandle(process);
        result
    }
}
unsafe fn target_monitor(target: &Target) -> HMONITOR {
    match *target {
        Target::Window { window_id, .. } => {
            MonitorFromWindow(HWND(window_id as usize as *mut _), MONITOR_DEFAULTTONEAREST)
        }
        Target::Display { display_id } => monitor(display_id),
    }
}

unsafe fn monitor(id: i64) -> HMONITOR {
    if id == 0 {
        MonitorFromPoint(POINT::default(), MONITOR_DEFAULTTOPRIMARY)
    } else {
        HMONITOR(id as usize as *mut _)
    }
}

// Destruction may precede the WGC Closed callback or race a window query.
// A live, reused handle must still fail with the original identity error.
unsafe fn window_error(window: HWND, error: impl Into<Failure>) -> Failure {
    if IsWindow(Some(window)).as_bool() {
        error.into()
    } else {
        Failure::new("target_closed", "Selected window was destroyed")
    }
}

unsafe fn geometry(
    target: &Target,
    process: Option<HANDLE>,
    process_created: u64,
) -> Result<Geometry, Failure> {
    match *target {
        Target::Window { window_id, pid } => {
            let window = HWND(window_id as usize as *mut _);
            let mut current_pid = 0;
            if GetWindowThreadProcessId(window, Some(&mut current_pid)) == 0
                || current_pid != pid
                || creation_time(process.unwrap())? != process_created
            {
                return Err(window_error(
                    window,
                    Failure::new(
                        "identity_changed",
                        "Selected HWND/process identity no longer matches",
                    ),
                ));
            }
            if IsIconic(window).as_bool() {
                return Err(Failure::new(
                    "minimized",
                    "Selected window is minimized; cached pixels invalidated",
                ));
            }
            let mut surface = RECT::default();
            DwmGetWindowAttribute(
                window,
                DWMWA_EXTENDED_FRAME_BOUNDS,
                &mut surface as *mut _ as *mut _,
                std::mem::size_of::<RECT>() as u32,
            )
            .map_err(|error| window_error(window, error))?;
            let mut client = RECT::default();
            GetClientRect(window, &mut client).map_err(|error| window_error(window, error))?;
            let mut origin = POINT::default();
            ClientToScreen(window, &mut origin)
                .ok()
                .map_err(|error| window_error(window, error))?;
            Ok((
                [
                    surface.left,
                    surface.top,
                    surface.right - surface.left,
                    surface.bottom - surface.top,
                ],
                [
                    origin.x,
                    origin.y,
                    client.right - client.left,
                    client.bottom - client.top,
                ],
            ))
        }
        Target::Display { display_id } => {
            let mut info = MONITORINFO {
                cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            GetMonitorInfoW(monitor(display_id), &mut info).ok()?;
            let bounds = [
                info.rcMonitor.left,
                info.rcMonitor.top,
                info.rcMonitor.right - info.rcMonitor.left,
                info.rcMonitor.bottom - info.rcMonitor.top,
            ];
            Ok((bounds, bounds))
        }
    }
}

unsafe fn capture_layout(
    target: &Target,
    process: Option<HANDLE>,
    process_created: u64,
) -> Result<Layout, Failure> {
    let geometry = geometry(target, process, process_created)?;
    let monitor = target_monitor(target).0 as usize;
    let dpi = match *target {
        Target::Window { window_id, .. } => {
            let window = HWND(window_id as usize as *mut _);
            let dpi = GetDpiForWindow(window);
            if dpi == 0 {
                return Err(window_error(
                    window,
                    Failure::new("native_error", "Selected window DPI is unavailable"),
                ));
            }
            dpi
        }
        Target::Display { .. } => 0,
    };
    Ok(Layout::new(geometry, monitor, dpi))
}

unsafe fn validate_cached(
    target: &Target,
    process_created: u64,
    frame: &mut Frame,
) -> Result<(), Failure> {
    let process = match target {
        Target::Window { pid, .. } => {
            Some(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, *pid)?)
        }
        _ => None,
    };
    let result = capture_layout(target, process, process_created);
    if let Some(handle) = process {
        let _ = CloseHandle(handle);
    }
    result?.validate_cached(frame)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_and_capture_share_process_dpi_initialization() {
        ensure_dpi_awareness().unwrap();
        ensure_dpi_awareness().unwrap();
    }
    #[test]
    fn empty_frame_pool_is_not_a_capture_failure() {
        let empty = unsafe {
            <Direct3D11CaptureFrame as windows::core::Type<Direct3D11CaptureFrame>>::from_abi(
                std::ptr::null_mut(),
            )
        };
        assert_eq!(empty.as_ref().unwrap_err().code().0, 0);
        assert!(optional_frame(empty).unwrap().is_none());
        assert_eq!(optional_frame(Ok(42)).unwrap(), Some(42));
        for code in [0x80004003u32, 0x80070005, 0x887A0005] {
            let error = windows::core::Error::from_hresult(windows::core::HRESULT(code as i32));
            assert_eq!(
                optional_frame::<()>(Err(error)).unwrap_err().code().0 as u32,
                code
            );
        }
    }
    fn stopped_source() -> Source {
        let (done_tx, done) = mpsc::channel();
        done_tx.send(()).unwrap();
        Source {
            id: "12345678-1234-1234-1234-123456789abc".into(),
            target: Target::Display { display_id: 0 },
            process_created: 0,
            shared: Default::default(),
            stop: Arc::new(AtomicBool::new(false)),
            closed: Arc::new(AtomicBool::new(false)),
            done,
        }
    }
    #[test]
    fn destroyed_window_is_not_a_reused_handle() {
        use windows::core::w;
        use windows::Win32::System::Threading::GetCurrentProcess;
        use windows::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW,
        };
        ensure_dpi_awareness().unwrap();
        unsafe {
            let pid = std::process::id();
            let created = creation_time(GetCurrentProcess()).unwrap();
            let window = CreateWindowExW(
                WINDOW_EX_STYLE::default(),
                w!("STATIC"),
                w!("Capture test"),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                320,
                240,
                None,
                None,
                None,
                None,
            )
            .unwrap();
            let window_id = window.0 as i64;
            let changed = selected_window_size(window_id, pid, created ^ 1);
            DestroyWindow(window).unwrap();
            assert_eq!(changed.unwrap_err().code, "identity_changed");
            let closed = selected_window_size(window_id, pid, created);
            assert_eq!(closed.unwrap_err().code, "target_closed");
        }
    }

    #[test]
    fn same_monitor_translation_preserves_the_native_pixel_layout() {
        let original = Layout::new(([0, 0, 640, 480], [4, 20, 632, 456]), 1, 96);
        let moved_geometry = ([180, -240, 640, 480], [184, -220, 632, 456]);
        let moved = Layout::new(moved_geometry, 1, 96);
        let monitor_changed = Layout::new(moved_geometry, 2, 96);
        let dpi_changed = Layout::new(moved_geometry, 1, 120);
        let client_changed = Layout::new(([180, -240, 640, 480], [184, -219, 632, 455]), 1, 96);
        let resized = Layout::new(([180, -240, 650, 480], [184, -220, 642, 456]), 1, 96);
        assert_eq!(original.key, moved.key);
        assert_ne!(original.surface, moved.surface);
        assert_ne!(original.key, monitor_changed.key);
        assert_ne!(original.key, dpi_changed.key);
        assert_ne!(original.key, client_changed.key);
        assert_ne!(original.key, resized.key);
    }

    #[test]
    fn recording_reads_available_frames_at_the_cap_without_a_waiting_request() {
        let now = Instant::now();
        let ready_at = now + Duration::from_millis(100);
        let worker = Worker::for_recording();
        let state = State {
            candidate_ready_at: Some(ready_at),
            ..State::default()
        };
        assert!(!state.readback_ready(now, worker.mode));
        assert!(state.readback_ready(ready_at, worker.mode));
        assert!(!state.readback_ready(ready_at, Worker::default().mode));
    }

    #[test]
    fn static_frame_repeats_until_a_new_candidate_is_eligible() {
        let source = stopped_source();
        let now = Instant::now();
        let original = Frame {
            metadata: json!({"frame_sequence": 7, "source_time": 3.0, "acquired_at": 4.0}),
            pixels: Arc::new(vec![1, 2, 3, 255]),
            layout: LayoutKey::default(),
        };
        {
            let mut state = source.shared.0.lock().unwrap();
            state.latest = Some(original.clone());
            state.candidate_ready_at = Some(now + Duration::from_secs(10));
            assert!(!state.readback_ready(now, ReadbackMode::OnDemand));
        }
        let repeated = source
            .wait_frame(Duration::from_secs(1), |_| Ok(()))
            .unwrap();
        assert_eq!(repeated.metadata, original.metadata);
        assert!(Arc::ptr_eq(&repeated.pixels, &original.pixels));
        let state = source.shared.0.lock().unwrap();
        assert!(matches!(state.demand, CaptureDemand::Idle));
        assert!(!state.readback_ready(now + Duration::from_secs(11), ReadbackMode::OnDemand));
    }

    #[test]
    fn capture_requests_readback_instead_of_returning_the_previous_frame() {
        let source = stopped_source();
        let shared = source.shared.clone();
        let (stop, closed) = (source.stop.clone(), source.closed.clone());
        {
            let mut state = shared.0.lock().unwrap();
            state.latest = Some(Frame {
                metadata: json!({"frame_sequence": 1}),
                pixels: Arc::new(vec![1]),
                layout: LayoutKey::default(),
            });
            state.candidate_ready_at = Some(Instant::now());
        }
        let producer = thread::spawn(move || {
            let state = shared.0.lock().unwrap();
            let mut state = shared
                .1
                .wait_timeout_while(state, Duration::from_secs(2), |state| {
                    !state.readback_ready(Instant::now(), ReadbackMode::OnDemand)
                })
                .unwrap()
                .0;
            assert!(state.readback_ready(Instant::now(), ReadbackMode::OnDemand));
            state
                .replace_live(
                    Some(Frame {
                        metadata: json!({"frame_sequence": 2}),
                        pixels: Arc::new(vec![2]),
                        layout: LayoutKey::default(),
                    }),
                    None,
                    &closed,
                    &stop,
                )
                .unwrap();
            // Another frame can arrive before the reader wakes. It belongs to the next request.
            let now = Instant::now();
            state.candidate_ready_at = Some(now);
            assert!(!state.readback_ready(now, ReadbackMode::OnDemand));
            shared.1.notify_all();
        });
        let frame = source
            .wait_frame(Duration::from_secs(2), |_| Ok(()))
            .unwrap();
        producer.join().unwrap();
        assert_eq!(frame.metadata["frame_sequence"], 2);
        assert_eq!(*frame.pixels, vec![2]);
        let state = source.shared.0.lock().unwrap();
        assert!(matches!(state.demand, CaptureDemand::Idle));
        assert!(state.candidate_ready(Instant::now()));
    }

    #[test]
    fn expired_capture_request_does_not_consume_a_retained_candidate() {
        let source = stopped_source();
        let now = Instant::now();
        {
            let mut state = source.shared.0.lock().unwrap();
            state.candidate_ready_at = Some(now);
            state.demand = CaptureDemand::Waiting(now);
            assert!(!state.readback_ready(now, ReadbackMode::OnDemand));
        }
        let error = source
            .wait_frame(Duration::from_millis(1), |_| Ok(()))
            .err()
            .unwrap();
        assert_eq!(error.code, "capture_timeout");
        let state = source.shared.0.lock().unwrap();
        assert!(state.candidate_ready(Instant::now()));
        assert!(matches!(state.demand, CaptureDemand::Idle));
        assert!(!state.readback_ready(Instant::now(), ReadbackMode::OnDemand));
    }

    #[test]
    fn readback_finishing_after_deadline_cannot_fulfill_the_request() {
        let source = stopped_source();
        let deadline = Instant::now();
        let mut state = source.shared.0.lock().unwrap();
        state.demand = CaptureDemand::Waiting(deadline);
        state
            .replace_live(
                Some(Frame {
                    metadata: json!({"frame_sequence": 1}),
                    pixels: Arc::new(vec![1]),
                    layout: LayoutKey::default(),
                }),
                None,
                &source.closed,
                &source.stop,
            )
            .unwrap();
        assert!(matches!(state.demand, CaptureDemand::Waiting(value) if value == deadline));
    }

    #[test]
    fn resize_and_dpi_only_changes_wait_for_pixels_from_the_new_layout() {
        let geometry = ([20, 10, 640, 480], [24, 30, 632, 456]);
        let original = Layout::new(geometry, 1, 96);
        for current in [
            Layout::new(([20, 10, 800, 600], [24, 30, 792, 576]), 1, 96),
            // Same physical client and surface, different scale on this monitor.
            Layout::new(geometry, 1, 144),
        ] {
            let source = stopped_source();
            let shared = source.shared.clone();
            shared.0.lock().unwrap().latest = Some(Frame {
                metadata: json!({"layout_epoch": 1}),
                pixels: Arc::new(vec![1]),
                layout: original.key,
            });
            let layout = current.key;
            let producer = thread::spawn(move || {
                let state = shared.0.lock().unwrap();
                let mut state = shared
                    .1
                    .wait_timeout_while(state, Duration::from_secs(2), |s| s.latest.is_some())
                    .unwrap()
                    .0;
                assert!(state.latest.is_none());
                state.latest = Some(Frame {
                    metadata: json!({"layout_epoch": 2}),
                    pixels: Arc::new(vec![2]),
                    layout,
                });
                shared.1.notify_all();
            });
            let frame = source.wait_frame(Duration::from_secs(2), |frame| {
                current.validate_cached(frame)
            });
            producer.join().unwrap();
            let frame = frame.unwrap();
            assert_eq!(frame.metadata["layout_epoch"], 2);
            assert_eq!(frame.metadata["desktop_bounds"], json!(current.surface));
            assert_eq!(*frame.pixels, vec![2]);
        }
    }
    #[test]
    fn layout_wait_remains_bounded_and_identity_errors_remain_terminal() {
        for code in ["layout_changed", "identity_changed", "target_closed"] {
            let source = stopped_source();
            source.shared.0.lock().unwrap().latest = Some(Frame {
                metadata: json!({}),
                pixels: Arc::new(vec![1]),
                layout: LayoutKey::default(),
            });
            let error = source
                .wait_frame(Duration::from_millis(1), |_| {
                    Err(Failure::new(code, "invalid cached frame"))
                })
                .err()
                .unwrap();
            assert_eq!(
                error.code,
                if code == "layout_changed" {
                    "capture_timeout"
                } else {
                    code
                }
            );
            assert!(source.shared.0.lock().unwrap().latest.is_none());
        }
    }
    #[test]
    fn device_recovery_is_specific_and_bounded() {
        for code in [0x887A0005, 0x887A0006, 0x887A0007, 0x887A0020] {
            assert!(device_loss_hresult(code));
        }
        assert!(!device_loss_hresult(0x80004005));
        let removed = Failure::new("device_lost", "HRESULT details");
        assert!(can_recover_device(&removed, false));
        assert!(!can_recover_device(&removed, true));
        assert!(!can_recover_device(
            &Failure::new("target_closed", "closed"),
            false
        ));
    }
    #[test]
    fn close_invalidates_owned_pixels_before_source_shutdown() {
        let source = stopped_source();
        let shared = source.shared.clone();
        let stop = source.stop.clone();
        shared.0.lock().unwrap().latest = Some(Frame {
            metadata: json!({}),
            pixels: Arc::new(vec![1, 2, 3, 255]),
            layout: LayoutKey::default(),
        });
        let mut worker = Worker {
            session: Some(source),
            ..Worker::default()
        };
        assert!(worker.close());
        assert!(stop.load(Ordering::Acquire));
        let state = shared.0.lock().unwrap();
        assert!(state.latest.is_none());
        assert_eq!(state.error.as_ref().unwrap().code, "closed");
    }
    #[test]
    fn closed_signal_blocks_cached_pixels_before_callback_takes_lock() {
        let source = stopped_source();
        source.shared.0.lock().unwrap().latest = Some(Frame {
            metadata: json!({}),
            pixels: Arc::new(vec![1, 2, 3, 255]),
            layout: LayoutKey::default(),
        });
        source.closed.store(true, Ordering::Release);
        match source.frame(Duration::from_millis(1)) {
            Err(error) => assert_eq!(error.code, "target_closed"),
            _ => panic!("closed cached pixels returned"),
        }
    }
    #[test]
    fn terminal_state_cannot_be_replaced_by_layout_reset_or_publication() {
        for stopped in [false, true] {
            let closed = AtomicBool::new(!stopped);
            let stop = AtomicBool::new(stopped);
            let mut state = State {
                latest: None,
                error: Some(Failure::new("target_closed", "terminal")),
                ..State::default()
            };
            assert!(state.replace_live(None, None, &closed, &stop).is_err());
            assert!(state
                .replace_live(
                    Some(Frame {
                        metadata: json!({}),
                        pixels: Arc::new(vec![1, 2, 3, 255]),
                        layout: LayoutKey::default(),
                    }),
                    None,
                    &closed,
                    &stop
                )
                .is_err());
            assert!(state.latest.is_none());
            assert_eq!(state.error.unwrap().message, "terminal");
        }
    }
    #[test]
    fn capture_failure_cannot_return_cached_pixels() {
        let source = stopped_source();
        let mut state = source.shared.0.lock().unwrap();
        state.latest = Some(Frame {
            metadata: json!({}),
            pixels: Arc::new(vec![1, 2, 3, 255]),
            layout: LayoutKey::default(),
        });
        state.error = Some(Failure::new("device_lost", "removed"));
        drop(state);
        match source.frame(Duration::from_millis(1)) {
            Err(error) => assert_eq!(error.code, "device_lost"),
            _ => panic!("invalid cached pixels returned"),
        }
    }
    #[test]
    fn mismatched_session_cannot_close_an_owned_source() {
        let mut worker = Worker {
            session: Some(stopped_source()),
            ..Worker::default()
        };
        let request = Request::parse(br#"{"version":2,"id":1,"op":"close","session_id":"00000000-0000-0000-0000-000000000000"}"#).unwrap();
        assert_eq!(worker.execute(request).unwrap_err().code, "invalid_session");
        assert!(worker.session.is_some());
        worker.close();
    }
}
