use super::resident::ResidentBuffer;
use super::timing::CallbackTiming;
use super::{c_int, c_ulong, c_void, CallbackTimeInfo, PA_ABORT, PA_COMPLETE, PA_OUTPUT_UNDERFLOW};
use std::cell::UnsafeCell;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

// The main loop alone writes free slots; the callback alone reads occupied slots.
// Release/acquire indices transfer slot ownership without locks or allocation.
struct Ring {
    samples: Box<[UnsafeCell<f32>]>,
    channels: usize,
    capacity: u64,
    refill_target: u64,
    max_refill_wait: u64,
    refill_wait_left: AtomicU64,
    read: AtomicU64,
    write: AtomicU64,
}
unsafe impl Sync for Ring {}

impl Ring {
    fn new(capacity: u64, channels: usize, sample_rate: u32) -> Self {
        Self {
            samples: (0..capacity as usize * channels)
                .map(|_| UnsafeCell::new(0.0))
                .collect(),
            channels,
            capacity,
            refill_target: capacity.min(u64::from(sample_rate) / 4),
            max_refill_wait: u64::from(sample_rate) * 60 / 1000,
            refill_wait_left: AtomicU64::new(0),
            read: AtomicU64::new(0),
            write: AtomicU64::new(0),
        }
    }

    fn push(&self, pcm: &[f32]) -> usize {
        let write = self.write.load(Ordering::Relaxed);
        let read = self.read.load(Ordering::Acquire);
        let frames = (pcm.len() / self.channels).min((self.capacity - (write - read)) as usize);
        let start = (write % self.capacity) as usize * self.channels;
        let count = frames * self.channels;
        let first = count.min(self.samples.len() - start);
        unsafe {
            ptr::copy_nonoverlapping(
                pcm.as_ptr(),
                self.samples.as_ptr().add(start).cast_mut().cast::<f32>(),
                first,
            );
            ptr::copy_nonoverlapping(
                pcm.as_ptr().add(first),
                self.samples.as_ptr().cast_mut().cast::<f32>(),
                count - first,
            );
        }
        self.write.store(write + frames as u64, Ordering::Release);
        count
    }

    fn pop(&self, output: &mut [f32], ended: bool, starvations: &AtomicU64) -> usize {
        let read = self.read.load(Ordering::Relaxed);
        let write = self.write.load(Ordering::Acquire);
        let available = write - read;
        let requested = (output.len() / self.channels) as u64;
        let short = !ended && available < requested;
        if short {
            starvations.fetch_add(1, Ordering::Relaxed);
        }
        // After a gap, coalesce late chunks. Once any PCM returns, hold it for at
        // most 60 ms, or resume sooner with a quarter second buffered or final PCM.
        let wait = self.refill_wait_left.load(Ordering::Relaxed);
        if !ended && wait > 0 && available < self.refill_target {
            if available == 0 {
                return 0;
            }
            if wait >= requested {
                self.refill_wait_left
                    .store(wait - requested, Ordering::Relaxed);
                return 0;
            }
        }
        if short && write > 0 {
            self.refill_wait_left
                .store(self.max_refill_wait, Ordering::Relaxed);
        } else if wait > 0 {
            self.refill_wait_left.store(0, Ordering::Relaxed);
        }
        let frames = requested.min(available) as usize;
        let start = (read % self.capacity) as usize * self.channels;
        let count = frames * self.channels;
        let first = count.min(self.samples.len() - start);
        unsafe {
            ptr::copy_nonoverlapping(
                self.samples.as_ptr().add(start).cast::<f32>(),
                output.as_mut_ptr(),
                first,
            );
            ptr::copy_nonoverlapping(
                self.samples.as_ptr().cast::<f32>(),
                output.as_mut_ptr().add(first),
                count - first,
            );
        }
        self.read.store(read + frames as u64, Ordering::Release);
        count
    }

    fn empty(&self) -> bool {
        self.read.load(Ordering::Acquire) == self.write.load(Ordering::Acquire)
    }
}

pub(super) struct CallbackState {
    // Unlock before dropping either stable sample allocation, after native close.
    resident: Option<ResidentBuffer>,
    pub(super) timing: CallbackTiming,
    pub(super) drain_latency: Option<f64>,
    pub(super) drained: AtomicBool,
    tail_deadline: AtomicU64,
    tail_remaining: AtomicU64,
    previous_callback_frames: AtomicU64,
    previous_callback_time: AtomicU64,
    pcm: Vec<f32>,
    ring: Option<Ring>,
    pub(super) channels: usize,
    pub(super) position: AtomicU64,
    pub(super) total: AtomicU64,
    pub(super) cancelled: AtomicBool,
    pub(super) paused: AtomicBool,
    pub(super) pause_applied: AtomicBool,
    pub(super) callbacks: AtomicU64,
    pub(super) underflows: AtomicU64,
    pub(super) starvations: AtomicU64,
    pub(super) failed: AtomicBool,
    pub(super) first_written: AtomicU64,
    pub(super) first_current_time: AtomicU64,
    pub(super) first_dac_time: AtomicU64,
    pub(super) timeline_position: AtomicU64,
    pub(super) timeline_written: AtomicU64,
    pub(super) timeline_dac: AtomicU64,
    pub(super) eos: AtomicBool,
    pub(super) seek_position: AtomicU64,
    pub(super) seek_request: AtomicU64,
    pub(super) seek_applied: AtomicU64,
}

impl CallbackState {
    pub(super) fn new(pcm: Vec<f32>, channels: u8) -> Self {
        let total = (pcm.len() / usize::from(channels)) as u64;
        Self {
            resident: None,
            timing: CallbackTiming::default(),
            drain_latency: None,
            drained: AtomicBool::new(false),
            tail_deadline: AtomicU64::new(0),
            tail_remaining: AtomicU64::new(0),
            previous_callback_frames: AtomicU64::new(0),
            previous_callback_time: AtomicU64::new(0),
            pcm,
            ring: None,
            channels: usize::from(channels),
            position: AtomicU64::new(0),
            total: AtomicU64::new(total),
            cancelled: AtomicBool::new(false),
            paused: AtomicBool::new(false),
            pause_applied: AtomicBool::new(false),
            callbacks: AtomicU64::new(0),
            underflows: AtomicU64::new(0),
            starvations: AtomicU64::new(0),
            failed: AtomicBool::new(false),
            first_written: AtomicU64::new(u64::MAX),
            first_current_time: AtomicU64::new(0),
            first_dac_time: AtomicU64::new(0),
            timeline_position: AtomicU64::new(0),
            timeline_written: AtomicU64::new(0),
            timeline_dac: AtomicU64::new(0),
            eos: AtomicBool::new(false),
            seek_position: AtomicU64::new(0),
            seek_request: AtomicU64::new(0),
            seek_applied: AtomicU64::new(0),
        }
    }

    pub(super) fn stream(capacity: u64, channels: u8, sample_rate: u32) -> Self {
        let mut state = Self::new(Vec::new(), channels);
        state.ring = Some(Ring::new(capacity, usize::from(channels), sample_rate));
        state
    }

    pub(super) fn streaming(&self) -> bool {
        self.ring.is_some()
    }

    pub(super) fn pin_samples(&mut self) -> Result<(), String> {
        if self.resident.is_none() {
            let (address, bytes) = if let Some(ring) = &self.ring {
                (
                    ring.samples.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(&*ring.samples),
                )
            } else {
                (
                    self.pcm.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(&*self.pcm),
                )
            };
            // The Vec/Box never reallocates while callbacks own this state.
            self.resident = Some(unsafe { ResidentBuffer::lock(address, bytes)? });
        }
        Ok(())
    }

    pub(super) fn append(&self, pcm: &[f32]) -> usize {
        let copied = self.ring.as_ref().unwrap().push(pcm);
        self.total
            .fetch_add((copied / self.channels) as u64, Ordering::Relaxed);
        copied
    }

    pub(super) fn render(&self, output: &mut [f32], flags: c_ulong) -> c_int {
        self.callbacks.fetch_add(1, Ordering::Relaxed);
        if flags & PA_OUTPUT_UNDERFLOW != 0 {
            self.underflows.fetch_add(1, Ordering::Relaxed);
        }
        output.fill(0.0);
        if self.cancelled.load(Ordering::Acquire) {
            return PA_ABORT;
        }
        let request = self.seek_request.load(Ordering::Acquire);
        if request != self.seek_applied.load(Ordering::Relaxed) {
            let position = self.seek_position.load(Ordering::Relaxed);
            self.position.store(position, Ordering::Relaxed);
            self.timeline_position.store(position, Ordering::Relaxed);
            self.first_written.store(u64::MAX, Ordering::Relaxed);
            self.timeline_written.store(0, Ordering::Relaxed);
            self.tail_deadline.store(0, Ordering::Relaxed);
            self.tail_remaining.store(0, Ordering::Relaxed);
            self.seek_applied.store(request, Ordering::Release);
        }
        if self.paused.load(Ordering::Acquire) {
            self.pause_applied.store(true, Ordering::Release);
            return 0;
        }
        self.pause_applied.store(false, Ordering::Release);
        let position = self.position.load(Ordering::Relaxed);
        // Acquire EOS before reading ring indices so the final producer write is visible.
        let ended = self.eos.load(Ordering::Acquire);
        let count = if let Some(ring) = &self.ring {
            ring.pop(output, ended, &self.starvations)
        } else {
            let start = position as usize * self.channels;
            let count = output.len().min(self.pcm.len() - start);
            output[..count].copy_from_slice(&self.pcm[start..start + count]);
            count
        };
        self.position
            .store(position + (count / self.channels) as u64, Ordering::Release);
        if let Some(ring) = &self.ring {
            if ended && ring.empty() {
                return PA_COMPLETE;
            }
            0
        } else if position + (count / self.channels) as u64 == self.total.load(Ordering::Relaxed) {
            PA_COMPLETE
        } else {
            0
        }
    }

    fn drain_result(
        &self,
        result: c_int,
        written: u64,
        frame_count: u64,
        time: Option<&CallbackTimeInfo>,
    ) -> c_int {
        let Some(latency) = self.drain_latency else {
            return result;
        };
        let current = time
            .map(|time| time.current_time)
            .filter(|time| time.is_finite() && *time >= 0.0);
        let previous = f64::from_bits(
            self.previous_callback_time
                .swap(current.unwrap_or(0.0).to_bits(), Ordering::Relaxed),
        );
        let previous_frames = self
            .previous_callback_frames
            .swap(frame_count, Ordering::Relaxed);
        if written > 0 {
            let deadline = time
                .filter(|time| {
                    // DirectSound can report the callback time as the DAC time.
                    // Without a future timestamp, use the stream latency below.
                    time.output_buffer_dac_time.is_finite()
                        && current.is_some_and(|now| time.output_buffer_dac_time > now)
                })
                .map(|time| time.output_buffer_dac_time + written as f64 / self.timing.sample_rate)
                .unwrap_or(0.0);
            self.tail_deadline
                .store(deadline.to_bits(), Ordering::Relaxed);
            // If timing drops out later, honor the longer delay already reported by the host.
            let delay = latency.max(deadline - current.unwrap_or(0.0));
            self.tail_remaining.store(
                ((delay * self.timing.sample_rate).ceil() as u64).saturating_add(frame_count),
                Ordering::Relaxed,
            );
        } else {
            let remaining = self.tail_remaining.load(Ordering::Relaxed);
            self.tail_remaining
                .store(remaining.saturating_sub(previous_frames), Ordering::Relaxed);
        }
        if result != PA_COMPLETE {
            return result;
        }
        // Keep the output running until the last submitted PCM is due at the DAC.
        let deadline = f64::from_bits(self.tail_deadline.load(Ordering::Relaxed));
        let drained = if let Some(current) = current.filter(|now| *now > previous && deadline > 0.0)
        {
            current >= deadline
        } else {
            self.tail_remaining.load(Ordering::Relaxed) == 0
        };
        if written == 0 && drained {
            self.drained.store(true, Ordering::Release);
            PA_COMPLETE
        } else {
            0
        }
    }
}

pub(super) unsafe extern "C" fn audio_callback(
    _input: *const c_void,
    output: *mut c_void,
    frame_count: c_ulong,
    time: *const CallbackTimeInfo,
    flags: c_ulong,
    user: *mut c_void,
) -> c_int {
    let state = &*user.cast::<CallbackState>();
    let frame_count = frame_count as usize;
    let Some(samples) = frame_count.checked_mul(state.channels) else {
        state.failed.store(true, Ordering::Release);
        return PA_ABORT;
    };
    if output.is_null() || samples > isize::MAX as usize / std::mem::size_of::<f32>() {
        state.failed.store(true, Ordering::Release);
        return PA_ABORT;
    }
    let before = state.position.load(Ordering::Relaxed);
    state
        .timing
        .observe(time.as_ref(), frame_count as u64, before);
    let seek_before = state.seek_applied.load(Ordering::Relaxed);
    let result = state.render(
        std::slice::from_raw_parts_mut(output.cast::<f32>(), samples),
        flags,
    );
    let after = state.position.load(Ordering::Relaxed);
    let origin = if seek_before != state.seek_applied.load(Ordering::Relaxed) {
        state.timeline_position.load(Ordering::Relaxed)
    } else {
        before
    };
    let written = after.saturating_sub(origin);
    if written > 0 {
        if !time.is_null() {
            state.timeline_position.store(origin, Ordering::Relaxed);
            state
                .timeline_dac
                .store((*time).output_buffer_dac_time.to_bits(), Ordering::Relaxed);
            state.timeline_written.store(written, Ordering::Release);
        }
        if state.first_written.load(Ordering::Relaxed) == u64::MAX {
            if !time.is_null() {
                state
                    .first_current_time
                    .store((*time).current_time.to_bits(), Ordering::Relaxed);
                state
                    .first_dac_time
                    .store((*time).output_buffer_dac_time.to_bits(), Ordering::Relaxed);
            }
            state.first_written.store(written, Ordering::Release);
        }
    }
    state.drain_result(result, written, frame_count as u64, time.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coreaudio(pcm: Vec<f32>, latency: f64) -> CallbackState {
        let mut state = CallbackState::new(pcm, 1);
        state.timing.sample_rate = 1000.0;
        state.drain_latency = Some(latency);
        state
    }

    fn callback(state: &CallbackState, output: &mut [f32], clock: Option<(f64, f64)>) -> c_int {
        let time = clock.map(|(current_time, output_buffer_dac_time)| CallbackTimeInfo {
            input_buffer_adc_time: 0.0,
            current_time,
            output_buffer_dac_time,
        });
        unsafe {
            audio_callback(
                ptr::null(),
                output.as_mut_ptr().cast(),
                (output.len() / state.channels) as c_ulong,
                time.as_ref().map_or(ptr::null(), |time| time),
                0,
                (state as *const CallbackState).cast_mut().cast(),
            )
        }
    }

    #[test]
    fn coreaudio_preserves_partial_final_pcm_until_its_dac_deadline() {
        let state = coreaudio(vec![0.5; 6], 0.01);
        let mut output = [0.; 4];
        assert_eq!(callback(&state, &mut output, Some((1.0, 1.02))), 0);
        assert_eq!(output, [0.5; 4]);
        let mut output = [8.; 6];
        assert_eq!(callback(&state, &mut output, Some((1.004, 1.024))), 0);
        assert_eq!(output, [0.5, 0.5, 0., 0., 0., 0.]);
        assert_eq!(callback(&state, &mut output, Some((1.025, 1.045))), 0);
        assert_eq!(output, [0.; 6]);
        assert_eq!(
            callback(&state, &mut output, Some((1.027, 1.047))),
            PA_COMPLETE
        );
        assert_eq!(state.position.load(Ordering::Acquire), 6);
        assert_eq!(state.total.load(Ordering::Acquire), 6);
    }

    #[test]
    fn coreaudio_advancing_dac_clock_outlasts_exhausted_fallback() {
        let state = coreaudio(vec![0.5; 4], 0.002);
        let mut output = [0.; 4];
        assert_eq!(callback(&state, &mut output, Some((1.0, 1.1))), 0);
        for index in 1..29 {
            let current = 1.0 + index as f64 * 0.003;
            assert_eq!(
                callback(&state, &mut output, Some((current, current + 0.1))),
                0
            );
        }
        assert_eq!(state.tail_remaining.load(Ordering::Relaxed), 0);
        assert_eq!(
            callback(&state, &mut output, Some((1.105, 1.205))),
            PA_COMPLETE
        );
        assert_eq!(output, [0.; 4]);
    }

    #[test]
    fn coreaudio_missing_invalid_or_frozen_clocks_have_bounded_variable_frame_fallback() {
        for clock in [
            None,
            Some((f64::NAN, f64::INFINITY)),
            Some((0.0, 0.0)),
            Some((1.0, 1.001)),
        ] {
            let state = coreaudio(vec![0.5; 4], 0.006);
            assert_eq!(callback(&state, &mut [0.; 4], clock), 0);
            // This callback follows four frames, even though its own buffer is larger.
            let mut output = [8.; 20];
            assert_eq!(callback(&state, &mut output, clock), 0);
            assert_eq!(output, [0.; 20]);
            assert_eq!(callback(&state, &mut [0.; 1], clock), PA_COMPLETE);
            assert_eq!(state.position.load(Ordering::Acquire), 4);
        }
    }

    #[test]
    fn coreaudio_clock_dropout_keeps_the_last_known_output_delay() {
        let state = coreaudio(vec![0.5; 4], 0.002);
        let mut output = [0.; 4];
        assert_eq!(callback(&state, &mut output, Some((1.0, 1.08))), 0);
        for _ in 0..21 {
            assert_eq!(callback(&state, &mut output, None), 0);
        }
        assert_eq!(
            callback(&state, &mut output, Some((1.09, 1.17))),
            PA_COMPLETE
        );
    }

    #[test]
    fn coreaudio_seek_replaces_tail_deadline_and_cancel_aborts_drain() {
        let state = coreaudio(vec![0.5; 4], 0.001);
        let mut output = [0.; 4];
        assert_eq!(callback(&state, &mut output, Some((1.0, 1.1))), 0);
        state.seek_position.store(0, Ordering::Relaxed);
        state.seek_request.store(1, Ordering::Release);
        assert_eq!(callback(&state, &mut output, Some((1.01, 1.11))), 0);
        assert_eq!(output, [0.5; 4]);
        assert_eq!(callback(&state, &mut output, Some((1.105, 1.205))), 0);
        state.cancelled.store(true, Ordering::Release);
        assert_eq!(
            callback(&state, &mut output, Some((1.106, 1.206))),
            PA_ABORT
        );
        assert_eq!(output, [0.; 4]);
        assert_eq!(state.position.load(Ordering::Acquire), 4);

        let state = coreaudio(vec![0.5; 4], 0.1);
        assert_eq!(callback(&state, &mut output, None), 0);
        state.seek_position.store(4, Ordering::Relaxed);
        state.seek_request.store(1, Ordering::Release);
        assert_eq!(callback(&state, &mut output, None), PA_COMPLETE);
    }

    #[test]
    fn coreaudio_streaming_eos_uses_most_recent_pcm_even_when_it_arrives_late() {
        for eos_current in [1.01, 1.2] {
            let mut state = CallbackState::stream(4, 1, 1000);
            state.timing.sample_rate = 1000.0;
            state.drain_latency = Some(0.01);
            state.append(&[0.5; 4]);
            let mut output = [0.; 4];
            assert_eq!(callback(&state, &mut output, Some((1.0, 1.1))), 0);
            assert_eq!(output, [0.5; 4]);
            state.eos.store(true, Ordering::Release);
            let result = callback(&state, &mut output, Some((eos_current, eos_current + 0.1)));
            assert_eq!(result, if eos_current > 1.104 { PA_COMPLETE } else { 0 });
            assert_eq!(output, [0.; 4]);
            if result == 0 {
                assert_eq!(
                    callback(&state, &mut output, Some((1.105, 1.205))),
                    PA_COMPLETE
                );
            }
            assert_eq!(state.position.load(Ordering::Acquire), 4);
        }
    }

    #[test]
    fn callback_stop_retains_timing_without_consuming_audio() {
        let mut state = CallbackState::new(vec![0.5; 1440], 1);
        state.timing.sample_rate = 48000.0;
        let mut output = [0.0_f32; 480];
        let user = (&mut state as *mut CallbackState).cast();
        for (index, current) in [10.0, 10.01, 10.04].into_iter().enumerate() {
            if index == 2 {
                state.cancelled.store(true, Ordering::Release);
            }
            let time = CallbackTimeInfo {
                input_buffer_adc_time: 0.0,
                current_time: current,
                output_buffer_dac_time: current + 0.1,
            };
            let result = unsafe {
                audio_callback(ptr::null(), output.as_mut_ptr().cast(), 480, &time, 0, user)
            };
            assert_eq!(result, if index == 2 { PA_ABORT } else { 0 });
        }
        assert_eq!(state.position.load(Ordering::Acquire), 960);
        assert_eq!(output, [0.0; 480]);
        assert_eq!(state.underflows.load(Ordering::Relaxed), 0);
        let mut event = serde_json::json!({});
        state.timing.add_to(&mut event);
        assert_eq!(event["callback_timing"]["discontinuity_count"], 1);
        assert_eq!(event["callback_timing"]["max_offset_position_frames"], 960);
        assert_eq!(event["timing_output_frames"], 1440);
    }

    #[test]
    fn null_time_info_keeps_first_audio_and_timing_unknown() {
        let mut state = CallbackState::new(vec![0.5; 480], 1);
        state.timing.sample_rate = 48000.0;
        let mut output = [0.0_f32; 480];
        let user = (&mut state as *mut CallbackState).cast();
        let result = unsafe {
            audio_callback(
                ptr::null(),
                output.as_mut_ptr().cast(),
                480,
                ptr::null(),
                0,
                user,
            )
        };
        assert_eq!(result, PA_COMPLETE);
        assert_eq!(output, [0.5; 480]);
        assert_eq!(state.first_written.load(Ordering::Acquire), 480);
        let mut event = serde_json::json!({});
        state.timing.add_to(&mut event);
        assert_eq!(event["callback_timing"]["unavailable_count"], 1);
        assert_eq!(event["dac_timing"]["observation_count"], 0);
    }

    #[test]
    fn ring_preserves_stereo_order_across_wrap_and_full_backpressure() {
        let state = CallbackState::stream(3, 2, 48_000);
        assert_eq!(state.append(&[1., 2., 3., 4., 5., 6., 7., 8.]), 6);
        assert_eq!(state.append(&[9., 10.]), 0);
        let mut out = [0.; 4];
        assert_eq!(state.render(&mut out, 0), 0);
        assert_eq!(out, [1., 2., 3., 4.]);
        assert_eq!(state.append(&[7., 8., 9., 10.]), 4);
        assert_eq!(state.render(&mut out, 0), 0);
        assert_eq!(out, [5., 6., 7., 8.]);
        state.eos.store(true, Ordering::Release);
        assert_eq!(state.render(&mut out, 0), PA_COMPLETE);
        assert_eq!(out, [9., 10., 0., 0.]);
        assert_eq!(state.starvations.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn late_chunks_recover_without_fragmenting_speech_or_delaying_healthy_start() {
        // Ten-millisecond callbacks. Four chunks arrive late before the producer catches up.
        for delayed in [false, true] {
            let state = CallbackState::stream(48_000, 1, 24_000);
            let arrivals = if delayed {
                [0, 10, 20, 30, 40, 41, 42, 43]
            } else {
                [0, 8, 16, 24, 32, 40, 48, 56]
            };
            let mut samples = Vec::new();
            let mut gaps = 0;
            let mut silent_frames = 0;
            let mut in_gap = false;
            let mut completed = false;
            for tick in 0..100 {
                if let Some(chunk) = arrivals.iter().position(|&arrival| arrival == tick) {
                    let pcm: Vec<_> = (chunk * 1920 + 1..=(chunk + 1) * 1920)
                        .map(|sample| sample as f32)
                        .collect();
                    assert_eq!(state.append(&pcm), pcm.len());
                    if chunk + 1 == arrivals.len() {
                        state.eos.store(true, Ordering::Release);
                    }
                }
                let mut output = [0.; 240];
                let status = state.render(&mut output, 0);
                if tick == 0 {
                    assert_eq!(output[0], 1.);
                }
                for sample in output {
                    if sample == 0. {
                        silent_frames += 1;
                        if !in_gap {
                            gaps += 1;
                        }
                        in_gap = true;
                    } else {
                        samples.push(sample as usize);
                        in_gap = false;
                    }
                }
                if status == PA_COMPLETE {
                    completed = true;
                    break;
                }
            }
            assert!(completed);
            assert_eq!(samples, (1..=arrivals.len() * 1920).collect::<Vec<_>>());
            assert_eq!(gaps, usize::from(delayed));
            assert_eq!(silent_frames, if delayed { 1920 } else { 0 });
            assert_eq!(state.underflows.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn refill_releases_on_reserve_or_eos_and_respects_pause_and_cancel() {
        let state = CallbackState::stream(500, 2, 1000);
        let mut output = [0.; 20];
        state.append(&[1.; 20]);
        state.render(&mut output, 0);
        state.render(&mut output, 0);
        assert_eq!(output, [0.; 20]);
        state.append(&[2.; 40]);
        state.render(&mut output, 0);
        assert_eq!(output, [0.; 20]);
        state.append(&[2.; 460]);
        state.render(&mut output, 0);
        assert_eq!(output, [2.; 20]);
        assert_eq!(state.starvations.load(Ordering::Relaxed), 1);

        for cancel in [false, true] {
            let state = CallbackState::stream(500, 2, 1000);
            state.append(&[1.; 12]);
            state.render(&mut output, 0);
            assert_eq!(state.position.load(Ordering::Relaxed), 6);
            state.append(&[2.; 6]);
            state.paused.store(true, Ordering::Release);
            for _ in 0..10 {
                state.render(&mut output, 0);
            }
            assert_eq!(state.position.load(Ordering::Relaxed), 6);
            state.paused.store(false, Ordering::Release);
            state.render(&mut output, 0);
            assert_eq!(output, [0.; 20]);
            state.eos.store(true, Ordering::Release);
            state.cancelled.store(cancel, Ordering::Release);
            let status = state.render(&mut output, 0);
            if cancel {
                assert_eq!(status, PA_ABORT);
                assert_eq!(state.position.load(Ordering::Relaxed), 6);
                assert_eq!(output, [0.; 20]);
            } else {
                assert_eq!(status, PA_COMPLETE);
                assert_eq!(state.position.load(Ordering::Relaxed), 9);
                assert_eq!(output[..6], [2.; 6]);
                assert_eq!(output[6..], [0.; 14]);
            }
        }
    }

    #[test]
    fn starvation_eos_and_cancel_are_distinct() {
        let state = CallbackState::stream(4, 1, 24_000);
        let mut out = [8.; 4];
        assert_eq!(state.render(&mut out, PA_OUTPUT_UNDERFLOW), 0);
        assert_eq!(out, [0.; 4]);
        assert_eq!(state.starvations.load(Ordering::Relaxed), 1);
        assert_eq!(state.underflows.load(Ordering::Relaxed), 1);
        state.eos.store(true, Ordering::Release);
        assert_eq!(state.render(&mut out, 0), PA_COMPLETE);
        assert_eq!(state.starvations.load(Ordering::Relaxed), 1);
        state.cancelled.store(true, Ordering::Release);
        assert_eq!(state.render(&mut out, 0), PA_ABORT);
    }

    #[test]
    fn seek_applies_even_while_paused_without_consuming_audio() {
        let mut state = CallbackState::new(vec![1., 2., 3., 4.], 1);
        let address = state.pcm.as_ptr();
        state.pin_samples().unwrap();
        state.pin_samples().unwrap();
        assert!(state.resident.is_some());
        assert_eq!(state.pcm.as_ptr(), address);
        state.paused.store(true, Ordering::Release);
        state.seek_position.store(2, Ordering::Relaxed);
        state.seek_request.store(1, Ordering::Release);
        assert_eq!(state.render(&mut [8.; 2], 0), 0);
        assert_eq!(state.seek_applied.load(Ordering::Acquire), 1);
        assert_eq!(state.position.load(Ordering::Acquire), 2);
        state.paused.store(false, Ordering::Release);
        let mut out = [0.; 2];
        assert_eq!(state.render(&mut out, 0), PA_COMPLETE);
        assert_eq!(out, [3., 4.]);
    }
    #[test]
    fn concurrent_producer_drains_all_frames_once_and_in_order() {
        let mut state = CallbackState::stream(23, 2, 48_000);
        state.pin_samples().unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for frame in 0..100_000_u32 {
                    let pcm = [frame as f32, -(frame as f32)];
                    while state.append(&pcm) == 0 {
                        std::thread::yield_now();
                    }
                }
                state.eos.store(true, Ordering::Release);
            });
            let mut seen = 0;
            loop {
                let before = state.position.load(Ordering::Relaxed);
                let mut output = [0.; 14];
                let result = state.render(&mut output, 0);
                let count = state.position.load(Ordering::Relaxed) - before;
                for frame in output[..count as usize * 2].as_chunks::<2>().0 {
                    assert_eq!(*frame, [seen as f32, -(seen as f32)]);
                    seen += 1;
                }
                if result == PA_COMPLETE {
                    break;
                }
                std::thread::yield_now();
            }
            assert_eq!(seen, 100_000);
            assert_eq!(state.total.load(Ordering::Acquire), 100_000);
        });
    }

    #[test]
    fn paused_stream_preserves_ring_and_cancel_does_not_consume_late_data() {
        let mut state = CallbackState::stream(2, 1, 24_000);
        let address = state.ring.as_ref().unwrap().samples.as_ptr();
        state.pin_samples().unwrap();
        state.pin_samples().unwrap();
        assert!(state.resident.is_some());
        assert_eq!(state.ring.as_ref().unwrap().samples.as_ptr(), address);
        assert_eq!(state.append(&[1., 2.]), 2);
        state.paused.store(true, Ordering::Release);
        let mut out = [3.; 2];
        assert_eq!(state.render(&mut out, 0), 0);
        assert_eq!(out, [0.; 2]);
        assert_eq!(state.append(&[3.]), 0);
        assert_eq!(state.starvations.load(Ordering::Relaxed), 0);
        state.cancelled.store(true, Ordering::Release);
        assert_eq!(state.render(&mut out, 0), PA_ABORT);
        assert_eq!(state.position.load(Ordering::Relaxed), 0);
    }
}
