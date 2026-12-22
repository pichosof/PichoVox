//! Private ABI used by the local worker. All handles stay on the calling
//! thread, with one owner and no concurrent or reentrant calls.
use crate::{
    nemo::{Recognizer, Vocabulary},
    session::Session,
};
use std::{
    cell::RefCell,
    ffi::{CStr, CString, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
    rc::Rc,
    slice,
};

thread_local! { static ERROR: RefCell<CString> = RefCell::default(); }

fn guard<T>(failure: T, f: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| Err("Rust core failure".into())) {
        Ok(value) => value,
        Err(error) => {
            ERROR.with(|buf| *buf.borrow_mut() = CString::new(error).unwrap_or_default());
            failure
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pv_error() -> *const c_char {
    ERROR.with(|buf| buf.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pv_create(
    path: *const c_char,
    gpu: i32,
    context: i32,
) -> *mut Rc<Recognizer> {
    guard(std::ptr::null_mut(), || {
        if path.is_null() || !matches!(gpu, -1 | 0) || !matches!(context, 0 | 1 | 3 | 6 | 13) {
            return Err("Invalid NeMo configuration".into());
        }
        let r = Recognizer::new(unsafe { CStr::from_ptr(path) }, gpu, context)?;
        Ok(Box::into_raw(Box::new(r)))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pv_destroy(handle: *mut Rc<Recognizer>) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pv_open(
    handle: *const Rc<Recognizer>,
    pt: u32,
    profile: u32,
) -> *mut Session {
    unsafe { pv_open_named(handle, pt, profile, std::ptr::null()) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pv_open_named(
    handle: *const Rc<Recognizer>,
    pt: u32,
    profile: u32,
    names: *const c_char,
) -> *mut Session {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { handle.as_ref() }.ok_or("Missing recognizer")?;
        if profile > 3 || pt > 1 {
            return Err("Invalid stream parameters".into());
        }
        let mut session = Session::new(model.clone(), pt == 1, profile);
        if !names.is_null() {
            let values = unsafe { CStr::from_ptr(names) }
                .to_str()
                .map_err(|_| "Invalid name encoding")?;
            let mut phrases = Vec::new();
            for name in values.lines() {
                if name.trim().is_empty() || name.len() > 128 || phrases.len() >= 32 {
                    return Err("Invalid recognition vocabulary".into());
                }
                phrases.push(CString::new(name).map_err(|_| "Invalid recognition name")?);
            }
            if !phrases.is_empty() {
                session.vocabulary = Some(Vocabulary::new(phrases));
            }
        }
        Ok(Box::into_raw(Box::new(session)))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pv_close(handle: *mut Session) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

// op=0: frames of 512 mono f32 samples and one Silero probability per frame.
// op=1: finish the tail. op=2: discard all audio and hypotheses on mute.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pv_process(
    handle: *mut Session,
    op: u32,
    pcm: *const f32,
    vad: *const f32,
    frames: usize,
    at: f64,
    queue: f64,
) -> i32 {
    guard(-1, || {
        let s = unsafe { handle.as_mut() }.ok_or("Missing stream")?;
        if !at.is_finite() || !(0.0..=8000.0).contains(&queue) {
            return Err("Invalid audio clock or queue".into());
        }
        match op {
            0 if (1..=8).contains(&frames) && !pcm.is_null() && !vad.is_null() => {
                let audio = unsafe { slice::from_raw_parts(pcm, frames * 512) };
                let probabilities = unsafe { slice::from_raw_parts(vad, frames) };
                s.push(audio, probabilities, at, queue)?;
            }
            1 => s.flush(at, queue)?,
            2 => s.reset(),
            _ => return Err("Invalid audio operation".into()),
        }
        Ok(0)
    })
}

#[repr(C)]
pub struct Event {
    text: *const u8,
    len: usize,
    start: f64,
    end: f64,
    at: f64,
    work: f64,
    scale: f64,
    reason: u32,
    review: u32,
}

// Text remains valid only up to the next take, reset or close.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pv_take(handle: *mut Session, out: *mut Event) -> i32 {
    guard(-1, || {
        let s = unsafe { handle.as_mut() }.ok_or("Missing stream")?;
        let event = unsafe { out.as_mut() }.ok_or("Missing event pointer")?;
        s.last = s.ready.pop_front();
        let Some(c) = &s.last else { return Ok(0) };
        *event = Event {
            text: c.text.as_ptr(),
            len: c.text.len(),
            start: c.start,
            end: c.end,
            at: c.at,
            work: c.asr_ms,
            scale: c.scale,
            reason: c.reason as u32,
            review: crate::policy::needs_review(&c.text) as u32,
        };
        Ok(1)
    })
}
