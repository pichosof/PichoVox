//! The NeMo-Speech.cpp 0.3.1 ASR C ABI. No C++ object crosses this boundary.
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr::{null, null_mut};
use std::rc::Rc;

type Handle = *mut c_void;
type Status = i32;

#[repr(C)]
struct Backend {
    size: usize,
    gpu: i32,
}
#[repr(C)]
struct Model {
    size: usize,
    path: *const c_char,
    name: *const c_char,
}
#[repr(C)]
struct Streaming {
    size: usize,
    chunk: f32,
    left: f32,
    right: f32,
    context: i32,
}
// The SDK accepts a size-prefixed subset and defaults all absent subsystem configs.
#[repr(C)]
struct Config {
    size: usize,
    backend: *const Backend,
    model: *const Model,
    streaming: *const Streaming,
}
#[repr(C)]
struct SpeechContext {
    size: usize,
    phrases: *const *const c_char,
    phrase_count: usize,
    boost: f32,
}

// Keep both levels of pointers alive across every SDK stream of this session.
pub struct Vocabulary {
    _names: Vec<CString>,
    _pointers: Vec<*const c_char>,
    context: SpeechContext,
}

impl Vocabulary {
    pub fn new(names: Vec<CString>) -> Self {
        let pointers: Vec<_> = names.iter().map(|name| name.as_ptr()).collect();
        let context = SpeechContext {
            size: size_of::<SpeechContext>(),
            phrases: pointers.as_ptr(),
            phrase_count: pointers.len(),
            boost: 3.0,
        };
        Self {
            _names: names,
            _pointers: pointers,
            context,
        }
    }
}

#[repr(C)]
struct Options {
    size: usize,
    request_id: *const c_char,
    language: *const c_char,
    interim: bool,
    word_times: bool,
    punctuation: bool,
    verbatim: bool,
    profanity: bool,
    stop_ms: i32,
    contexts: *const SpeechContext,
    count: usize,
    alternatives: i32,
    diarization: bool,
    max_speakers: i32,
}

#[link(name = "nemo_speech_asr_c", kind = "raw-dylib")]
unsafe extern "C" {
    fn nemo_speech_asr_create(config: *const Config, out: *mut Handle) -> Status;
    fn nemo_speech_asr_destroy(recognizer: Handle);
    fn nemo_speech_asr_streaming_recognize(
        recognizer: Handle,
        options: *const Options,
        out: *mut Handle,
    ) -> Status;
    fn nemo_speech_asr_stream_push_f32(
        stream: Handle,
        pcm: *const f32,
        n: usize,
        rate: i32,
    ) -> Status;
    fn nemo_speech_asr_stream_finish(stream: Handle) -> Status;
    fn nemo_speech_asr_stream_next(stream: Handle, out: *mut Handle) -> Status;
    fn nemo_speech_asr_stream_close(stream: Handle);
    fn nemo_speech_asr_result_is_final(result: Handle) -> bool;
    fn nemo_speech_asr_result_alternative_count(result: Handle) -> usize;
    fn nemo_speech_asr_result_transcript(result: Handle, alt: usize) -> *const c_char;
    fn nemo_speech_asr_result_destroy(result: Handle);
    fn nemo_speech_asr_last_error() -> *const c_char;
}

fn check(status: Status) -> Result<(), String> {
    if status == 0 {
        return Ok(());
    }
    // The diagnostic is thread-local and valid until the next SDK call.
    let ptr = unsafe { nemo_speech_asr_last_error() };
    let detail = if ptr.is_null() {
        "ASR error".into()
    } else {
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy()
    };
    Err(format!("NeMo {status}: {detail}"))
}

pub struct Recognizer(Handle);
pub struct Stream {
    raw: Handle,
    // One copy of the weights for both directions. Handles stay on the IPC thread.
    _owner: Rc<Recognizer>,
}
struct Output(Handle);

pub struct Hypothesis {
    pub text: String,
    pub is_final: bool,
}

impl Recognizer {
    pub fn new(path: &CStr, gpu: i32, context: i32) -> Result<Rc<Self>, String> {
        let backend = Backend {
            size: size_of::<Backend>(),
            gpu,
        };
        let model = Model {
            size: size_of::<Model>(),
            path: path.as_ptr(),
            name: null(),
        };
        let streaming = Streaming {
            size: size_of::<Streaming>(),
            chunk: 0.16,
            left: 1.92,
            right: 1.92,
            context,
        };
        let config = Config {
            size: size_of::<Config>(),
            backend: &backend,
            model: &model,
            streaming: &streaming,
        };
        let mut raw = null_mut();
        // The library copies the config and path during create.
        check(unsafe { nemo_speech_asr_create(&config, &mut raw) })?;
        if raw.is_null() {
            return Err("Missing NeMo recognizer".into());
        }
        Ok(Rc::new(Self(raw)))
    }

    pub fn open(
        self: &Rc<Self>,
        portuguese: bool,
        vocabulary: Option<&Vocabulary>,
    ) -> Result<Stream, String> {
        let language = if portuguese { c"pt-BR" } else { c"en-US" };
        let options = Options {
            size: size_of::<Options>(),
            request_id: null(),
            language: language.as_ptr(),
            interim: true,
            word_times: false,
            punctuation: true,
            verbatim: false,
            profanity: false,
            stop_ms: 0,
            contexts: vocabulary.map_or(null(), |v| &v.context),
            count: usize::from(vocabulary.is_some()),
            alternatives: 1,
            diarization: false,
            max_speakers: 0,
        };
        let mut raw = null_mut();
        check(unsafe { nemo_speech_asr_streaming_recognize(self.0, &options, &mut raw) })?;
        if raw.is_null() {
            return Err("Missing NeMo stream".into());
        }
        Ok(Stream {
            raw,
            _owner: self.clone(),
        })
    }
}

impl Stream {
    pub fn push(&mut self, pcm: &[f32]) -> Result<(), String> {
        check(unsafe { nemo_speech_asr_stream_push_f32(self.raw, pcm.as_ptr(), pcm.len(), 16000) })
    }

    pub fn finish(&mut self) -> Result<(), String> {
        check(unsafe { nemo_speech_asr_stream_finish(self.raw) })
    }

    pub fn next(&mut self) -> Result<Option<Hypothesis>, String> {
        let mut ptr = null_mut();
        check(unsafe { nemo_speech_asr_stream_next(self.raw, &mut ptr) })?;
        if ptr.is_null() {
            return Ok(None);
        }
        let output = Output(ptr);
        // Copy borrowed text before freeing the SDK result.
        unsafe {
            let is_final = nemo_speech_asr_result_is_final(output.0);
            let mut text = String::new();
            if nemo_speech_asr_result_alternative_count(ptr) > 0 {
                let s = nemo_speech_asr_result_transcript(ptr, 0);
                if !s.is_null() {
                    text = CStr::from_ptr(s)
                        .to_str()
                        .map_err(|_| "Invalid UTF-8 from NeMo")?
                        .trim()
                        .into();
                }
            }
            Ok(Some(Hypothesis { text, is_final }))
        }
    }
}

impl Drop for Recognizer {
    fn drop(&mut self) {
        unsafe { nemo_speech_asr_destroy(self.0) }
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { nemo_speech_asr_stream_close(self.raw) }
    }
}
impl Drop for Output {
    fn drop(&mut self) {
        unsafe { nemo_speech_asr_result_destroy(self.0) }
    }
}
