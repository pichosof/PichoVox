use crate::nemo::{Recognizer, Stream, Vocabulary};
use crate::policy::{Prefix, Revision, endpoint, voice_scale};
use std::{collections::VecDeque, rc::Rc, time::Instant};

const FRAME: usize = 512; // 32 ms at 16 kHz
const PREROLL: usize = 6;

#[derive(Clone, Copy)]
#[repr(u32)]
pub enum Reason {
    Clause,
    Pause,
    Flush,
    Limit,
    Draft,
    Discard,
    Realigned,
    Skipped,
}

pub struct Commit {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub at: f64,
    pub asr_ms: f64,
    pub reason: Reason,
    pub scale: f64,
}

struct Utterance {
    stream: Stream,
    prefix: Prefix,
    frames: usize,
    voiced: usize,
    silence: usize,
    start: f64,
    end: f64,
    work_ms: f64,
    latest: String,
    changed_at: f64,
    recent_pause: Option<(usize, f64, f64)>,
    unresolved_at: Option<usize>,
    // Interim SDK results have no word offsets. Track when words first appear.
    seen_at: Vec<f64>,
}

pub struct Session {
    recognizer: Rc<Recognizer>,
    portuguese: bool,
    profile: u32,
    speculative: bool,
    preroll: VecDeque<[f32; FRAME]>,
    current: Option<Utterance>,
    pub vocabulary: Option<Vocabulary>,
    pub ready: VecDeque<Commit>,
    pub last: Option<Commit>,
}

impl Session {
    pub fn new(recognizer: Rc<Recognizer>, portuguese: bool, profile: u32) -> Self {
        Self {
            recognizer,
            portuguese,
            // Speculation adds provisional events to the Balanced endpoints.
            profile: if profile == 3 { 1 } else { profile },
            speculative: profile == 3,
            preroll: VecDeque::with_capacity(PREROLL),
            current: None,
            vocabulary: None,
            ready: VecDeque::new(),
            last: None,
        }
    }

    pub fn reset(&mut self) {
        self.preroll.clear();
        self.current = None;
        self.ready.clear();
        self.last = None;
    }

    pub fn push(
        &mut self,
        audio: &[f32],
        probabilities: &[f32],
        start: f64,
        queue: f64,
    ) -> Result<(), String> {
        for (index, (frame, &prob)) in audio
            .as_chunks::<FRAME>()
            .0
            .iter()
            .zip(probabilities)
            .enumerate()
        {
            let at = start + index as f64 * 32.;
            let voiced = prob >= if self.current.is_none() { 0.5 } else { 0.35 };
            if self.current.is_none() && !voiced {
                if self.preroll.len() == PREROLL {
                    self.preroll.pop_front();
                }
                self.preroll.push_back(*frame);
                continue;
            }
            let clock = Instant::now();
            if self.current.is_none() {
                let mut stream = self
                    .recognizer
                    .open(self.portuguese, self.vocabulary.as_ref())?;
                for past in self.preroll.drain(..) {
                    stream.push(&past)?;
                }
                self.current = Some(Utterance {
                    stream,
                    prefix: Prefix::default(),
                    frames: 0,
                    voiced: 0,
                    silence: 0,
                    start: at,
                    end: at,
                    work_ms: 0.,
                    latest: String::new(),
                    changed_at: at,
                    recent_pause: None,
                    unresolved_at: None,
                    seen_at: vec![],
                });
            }
            let u = self.current.as_mut().unwrap();
            u.frames += 1;
            if voiced {
                if u.voiced == 0 {
                    u.start = at;
                } else if u.silence >= [4, 5, 12][self.profile as usize] {
                    u.recent_pause = Some((u.prefix.mark_pause(), u.end, at));
                }
                u.voiced += 1;
                u.silence = 0;
                u.end = at + 32.;
            } else {
                u.silence += 1;
            }
            u.stream.push(frame)?;
            // Rotate at a natural gap before the hard limit. Allow a short
            // correction window if the decoder lost the committed boundary.
            let unresolved = u.unresolved_at.map(|frame| u.frames - frame);
            let reason = if endpoint(u.frames, u.silence, unresolved) {
                if u.silence > 0 {
                    Some(Reason::Pause)
                } else {
                    Some(Reason::Limit)
                }
            } else {
                None
            };
            self.decode(at + 32., queue, reason, clock)?;
        }
        Ok(())
    }

    pub fn flush(&mut self, at: f64, queue: f64) -> Result<(), String> {
        self.preroll.clear();
        if self.current.is_some() {
            self.decode(at, queue, Some(Reason::Flush), Instant::now())?;
        }
        Ok(())
    }

    fn decode(
        &mut self,
        now: f64,
        queue: f64,
        finish: Option<Reason>,
        mut clock: Instant,
    ) -> Result<(), String> {
        let u = self.current.as_mut().unwrap();
        if finish.is_some() {
            u.stream.finish()?;
        }
        let mut done = false;
        let mut final_handled = false;
        while let Some(h) = u.stream.next()? {
            done = h.is_final;
            // A final result can append a short word (notably a negation)
            // after the soft pause already reset the voiced frame count.
            if !h.text.is_empty() && (u.voiced >= 4 || (done && u.prefix.has_sent())) {
                let changed = h.text != u.latest;
                if changed {
                    u.latest.clone_from(&h.text);
                    u.changed_at = now;
                }
                let count = h.text.split_whitespace().count();
                let part = u.prefix.update(&h.text, done, self.profile);
                let notice = match u.prefix.revision {
                    Revision::Unchanged => None,
                    Revision::Realigned { old, new } => {
                        u.recent_pause = None;
                        // Keep times of the open tail even when earlier
                        // words were inserted or removed by the decoder.
                        u.seen_at.splice(..old, std::iter::repeat_n(now, new));
                        Some(Reason::Realigned)
                    }
                    Revision::Unresolved => {
                        u.recent_pause = None;
                        u.unresolved_at.get_or_insert(u.frames);
                        final_handled = done;
                        done.then_some(Reason::Skipped)
                    }
                };
                if u.prefix.revision != Revision::Unresolved {
                    u.unresolved_at = None;
                    u.seen_at.resize(count, now);
                }
                if let Some(reason) = notice {
                    self.ready.push_back(Commit {
                        text: String::new(),
                        start: u.start,
                        end: u.end.max(u.start),
                        at: now,
                        asr_ms: 0.,
                        reason,
                        scale: voice_scale(self.profile, queue),
                    });
                }
                if let Some(part) = part {
                    final_handled = done;
                    let gap = u
                        .recent_pause
                        .filter(|&(i, _, _)| !done && i == part.consumed);
                    let end = if done {
                        u.end
                    } else if let Some((_, end, _)) = gap {
                        end
                    } else {
                        // Estimated boundary: the following word has started by this update.
                        u.seen_at[part.consumed].min(u.end)
                    }
                    .max(u.start);
                    if self.ready.len() >= 8 {
                        return Err("Recognition output queue full".into());
                    }
                    self.ready.push_back(Commit {
                        text: part.text,
                        start: u.start,
                        end,
                        at: now.max(end),
                        asr_ms: u.work_ms + clock.elapsed().as_secs_f64() * 1000.,
                        reason: if done {
                            finish.unwrap_or(Reason::Pause)
                        } else {
                            Reason::Clause
                        },
                        scale: voice_scale(self.profile, queue),
                    });
                    u.start = gap.map_or(end, |(_, _, resumed)| resumed);
                    u.recent_pause = None;
                    u.work_ms = 0.;
                    clock = Instant::now();
                } else if self.speculative && changed && !done && finish.is_none() {
                    if self.ready.len() >= 8 {
                        return Err("Recognition output queue full".into());
                    }
                    self.ready.push_back(Commit {
                        text: u.prefix.draft(&h.text),
                        start: u.start,
                        end: u.end.max(u.start),
                        at: now,
                        asr_ms: u.work_ms + clock.elapsed().as_secs_f64() * 1000.,
                        reason: Reason::Draft,
                        scale: voice_scale(self.profile, queue),
                    });
                }
            }
            if done {
                break;
            }
        }
        u.work_ms += clock.elapsed().as_secs_f64() * 1000.;
        // The SDK may not emit any results during silence. Seal an unchanged
        // hypothesis after a pause without discarding the recognizer cache.
        if !done
            && finish.is_none()
            && u.voiced >= 4
            && u.silence >= [9, 10, 16][self.profile as usize]
            // Short utterances are especially vulnerable to a trailing
            // negation arriving from the decoder after a soft endpoint.
            && (u.prefix.pending_words() >= 3 || u.silence >= 18)
            && now - u.changed_at >= 224.
            && !u.latest.is_empty()
            && u.prefix.can_pause()
            && let Some(part) = u.prefix.update(&u.latest, true, self.profile)
        {
            if self.ready.len() >= 8 {
                return Err("Recognition output queue full".into());
            }
            self.ready.push_back(Commit {
                text: part.text,
                start: u.start,
                end: u.end.max(u.start),
                at: now,
                asr_ms: u.work_ms,
                reason: Reason::Pause,
                scale: voice_scale(self.profile, queue),
            });
            u.recent_pause = None;
            u.voiced = 0;
            u.start = u.end;
            u.latest.clear();
            u.work_ms = 0.;
        }
        if finish.is_some() && !done {
            return Err("NeMo failed to finalize audio".into());
        }
        if done {
            // A final result can be empty or retract the entire open tail.
            // In that case there is no normal commit to revoke its preview.
            if self.speculative && !final_handled {
                self.ready.push_back(Commit {
                    text: String::new(),
                    start: u.start,
                    end: u.end.max(u.start),
                    at: now,
                    asr_ms: 0.,
                    reason: Reason::Discard,
                    scale: voice_scale(self.profile, queue),
                });
            }
            self.current = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice(s: &mut Session, at: f64) {
        s.push(&[0.; FRAME * 4], &[1.; 4], at, 0.).unwrap();
    }

    fn emit(s: &mut Session, text: &str, is_final: bool) {
        s.current.as_mut().unwrap().stream.emit(text, is_final);
    }

    fn after_clause(profile: u32) -> Session {
        let mut s = Session::new(Rc::new(Recognizer), false, profile);
        voice(&mut s, 0.);
        for at in [128., 256.] {
            emit(&mut s, "We checked the files and started", false);
            voice(&mut s, at);
        }
        if profile == 3 {
            assert!(matches!(s.ready.pop_front().unwrap().reason, Reason::Draft));
        }
        let first = s.ready.pop_front().unwrap();
        assert!(matches!(first.reason, Reason::Clause));
        assert_eq!(first.text, "We checked the files");
        assert!(first.asr_ms >= 0. && (0.72..=0.78).contains(&first.scale));
        s
    }

    #[test]
    fn revised_final_emits_only_the_tail_and_continues_on_the_same_session() {
        for profile in [1, 3] {
            let mut s = after_clause(profile);
            emit(&mut s, "We also checked the files and started again.", true);
            s.flush(400., 0.).unwrap();
            assert!(matches!(
                s.ready.pop_front().unwrap().reason,
                Reason::Realigned
            ));
            assert_eq!(s.ready.pop_front().unwrap().text, "and started again.");
            assert!(s.ready.is_empty() && s.current.is_none());
            voice(&mut s, 450.);
            emit(&mut s, "This is another sentence.", true);
            s.flush(600., 0.).unwrap();
            assert_eq!(
                s.ready.pop_front().unwrap().text,
                "This is another sentence."
            );
            s.reset();
            assert!(s.last.is_none() && s.ready.is_empty());
        }
    }

    #[test]
    fn changed_interim_realigns_word_times_before_the_next_clause() {
        let mut s = after_clause(3);
        let revised = "We also checked the files and started work but stopped";
        emit(&mut s, revised, false);
        voice(&mut s, 384.);
        assert!(matches!(
            s.ready.pop_front().unwrap().reason,
            Reason::Realigned
        ));
        assert_eq!(
            s.ready.pop_front().unwrap().text,
            "and started work but stopped"
        );
        emit(&mut s, revised, false);
        voice(&mut s, 512.);
        let part = s.ready.pop_front().unwrap();
        assert_eq!(part.text, "and started work");
        assert!(part.start <= part.end && part.end <= part.at);
        emit(&mut s, revised, true);
        s.flush(700., 0.).unwrap();
        assert_eq!(s.ready.pop_front().unwrap().text, "but stopped");
    }

    #[test]
    fn ambiguous_final_revokes_preview_then_recognition_resumes() {
        let mut s = after_clause(3);
        emit(&mut s, "Completely different", false);
        voice(&mut s, 384.);
        let draft = s.ready.pop_front().unwrap();
        assert!(matches!(draft.reason, Reason::Draft) && draft.text.is_empty());
        emit(&mut s, "Completely different", true);
        s.flush(550., 0.).unwrap();
        assert!(matches!(
            s.ready.pop_front().unwrap().reason,
            Reason::Skipped
        ));
        assert!(s.ready.is_empty() && s.current.is_none());
        voice(&mut s, 650.);
        emit(&mut s, "Following sentence", true);
        s.flush(800., 0.).unwrap();
        assert_eq!(s.ready.pop_front().unwrap().text, "Following sentence");
    }

    #[test]
    fn late_word_survives_a_soft_pause_and_real_sdk_failures_still_propagate() {
        let mut s = Session::new(Rc::new(Recognizer), true, 1);
        voice(&mut s, 0.);
        emit(&mut s, "Ela já confirmou Pedro", false);
        voice(&mut s, 128.);
        for i in 0..10 {
            s.push(&[0.; FRAME], &[0.], 256. + 32. * i as f64, 0.)
                .unwrap();
        }
        assert_eq!(s.ready.pop_front().unwrap().text, "Ela já confirmou Pedro");
        emit(&mut s, "Ela já confirmou. Pedro, não.", true);
        s.flush(600., 0.).unwrap();
        assert_eq!(s.ready.pop_front().unwrap().text, "não.");
        voice(&mut s, 700.);
        assert_eq!(
            s.flush(900., 0.).unwrap_err(),
            "NeMo failed to finalize audio"
        );
    }
}
