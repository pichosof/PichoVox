//! Scripted SDK boundary for exercising the real session without linking CUDA.
use std::collections::VecDeque;
use std::rc::Rc;

pub struct Recognizer;
pub struct Vocabulary;
pub struct Stream(VecDeque<Hypothesis>);
pub struct Hypothesis {
    pub text: String,
    pub is_final: bool,
}

impl Recognizer {
    pub fn open(self: &Rc<Self>, _: bool, _: Option<&Vocabulary>) -> Result<Stream, String> {
        Ok(Stream(VecDeque::new()))
    }
}

impl Stream {
    pub fn emit(&mut self, text: &str, is_final: bool) {
        self.0.push_back(Hypothesis {
            text: text.into(),
            is_final,
        });
    }

    pub fn push(&mut self, _: &[f32]) -> Result<(), String> {
        Ok(())
    }

    pub fn finish(&mut self) -> Result<(), String> {
        Ok(())
    }

    pub fn next(&mut self) -> Result<Option<Hypothesis>, String> {
        Ok(self.0.pop_front())
    }
}
