/// Nemotron's interim RNNT hypothesis is cumulative, but its last word can
/// still be a subword. Remember only complete, confirmed source words.
#[derive(Default)]
pub struct Prefix {
    previous: Vec<String>,
    sent: usize,
    pause_at: Option<usize>,
    pub revision: Revision,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Revision {
    #[default]
    Unchanged,
    Realigned {
        old: usize,
        new: usize,
    },
    Unresolved,
}

/// The decoder can rewrite an earlier word or split a token. Locate the
/// existing boundary by words on either side, never just by the old count.
fn align_boundary(old: &[String], sent: usize, new: &[String], common: usize) -> Option<usize> {
    let mut best = 1;
    let mut boundary = None;
    // Only accept a unique match with at least two words of evidence.
    // Keep work bounded even on long, repetitive transcripts.
    // An earlier repetition inside the unchanged prefix cannot be the
    // boundary. Otherwise a shortened final could replay old speech.
    for pos in common.max(sent.saturating_sub(8))..=new.len().min(sent + 8) {
        let left = old[..sent]
            .iter()
            .rev()
            .zip(new[..pos].iter().rev())
            .take(6)
            .take_while(|(a, b)| !a.is_empty() && a == b)
            .count();
        let right = old[sent..]
            .iter()
            .zip(&new[pos..])
            .take(6)
            .take_while(|(a, b)| !a.is_empty() && a == b)
            .count();
        let score = left + right;
        if score > best {
            best = score;
            boundary = Some(pos);
        } else if score == best {
            boundary = None;
        }
    }
    boundary
}

fn key(word: &str) -> String {
    word.trim_end_matches(['.', ',', '!', '?', ';', ':'])
        .to_lowercase()
}

fn number(word: &str) -> bool {
    const NUMBERS: &str = "zero um uma dois duas três quatro cinco seis sete oito nove dez onze doze
        treze catorze quatorze quinze dezesseis dezessete dezoito dezenove vinte trinta quarenta
        cinquenta sessenta setenta oitenta noventa cem cento mil milhão milhões one two three four
        five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen
        eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million";
    word.chars().any(|c| c.is_ascii_digit()) || NUMBERS.split_ascii_whitespace().any(|n| n == word)
}

fn can_end(word: &str) -> bool {
    const INCOMPLETE: &str = "o a os as às à e de do da das dos em na no nas nos ao aos com se
        para pra pro pros que ou não nunca sem mas por pelo pela pelos pelas num numa onde quem cujo cuja quando enquanto embora
        porque como ainda porém estava estavam estivesse fosse seu sua seus suas
        the an of for to on at in and or is are not never without don't with that
        but where who whose when while because if although his her their mr dr sra sr";
    !word.is_empty()
        && !number(word)
        && !word.ends_with("n't")
        && !INCOMPLETE.split_ascii_whitespace().any(|w| w == word)
}

/// Check critical phrases even when a number has vanished from the first pass.
pub fn needs_review(text: &str) -> bool {
    const CUES: &str = "não nunca nem sem hoje amanhã ontem hora horas às prazo valor quantidade
        preço data not never no without today tomorrow yesterday time deadline amount price date";
    text.split_whitespace().any(|word| {
        let w = key(word);
        number(&w) || w.ends_with("n't") || CUES.split_ascii_whitespace().any(|cue| cue == w)
    })
}

pub struct Part {
    pub text: String,
    pub consumed: usize,
}

impl Prefix {
    /// Return only the open source unit. A draft never advances the ASR commit.
    /// An empty draft revokes a pending preview after a revision.
    pub fn draft(&self, text: &str) -> String {
        let mut words = text.split_whitespace();
        for expected in &self.previous[..self.sent] {
            if !words.next().is_some_and(|word| key(word) == *expected) {
                return String::new();
            }
        }
        words.collect::<Vec<_>>().join(" ")
    }

    pub fn mark_pause(&mut self) -> usize {
        self.pause_at = Some(self.previous.len());
        self.previous.len()
    }

    pub fn can_pause(&self) -> bool {
        self.revision != Revision::Unresolved
            && self.previous.len() > self.sent
            && self.previous.last().is_some_and(|w| can_end(w))
    }

    pub fn pending_words(&self) -> usize {
        self.previous.len() - self.sent
    }

    pub fn has_sent(&self) -> bool {
        self.sent > 0
    }

    pub fn update(&mut self, text: &str, final_result: bool, profile: u32) -> Option<Part> {
        let words: Vec<_> = text.split_whitespace().collect();
        let keys: Vec<_> = words.iter().map(|w| key(w)).collect();
        self.revision = Revision::Unchanged;
        let mut common = self
            .previous
            .iter()
            .zip(&keys)
            .take_while(|(a, b)| a == b)
            .count();
        if common < self.sent {
            self.pause_at = None;
            let Some(new) = align_boundary(&self.previous, self.sent, &keys, common) else {
                // Preserve the last trusted alignment for another interim
                // hypothesis. The session can retire an ambiguous final tail.
                self.revision = Revision::Unresolved;
                return None;
            };
            self.revision = Revision::Realigned {
                old: self.sent,
                new,
            };
            common = new
                + self.previous[self.sent..]
                    .iter()
                    .zip(&keys[new..])
                    .take_while(|(a, b)| a == b)
                    .count();
            self.sent = new;
        }
        self.previous = keys;
        let start = self.sent;
        let end = if final_result {
            words.len()
        } else {
            let stable = common.min(words.len().saturating_sub(1));
            let (min, max) = [(3, 8), (3, 10), (7, 16)][profile as usize];
            let mut cut = start;
            for i in start + 1..=stable {
                let left = &self.previous[i - 1];
                let right = &self.previous[i];
                if !can_end(left) {
                    continue;
                }
                let punct = words[i - 1].ends_with(['.', '!', '?', ';']);
                let clause = words[i - 1].ends_with(',')
                    || matches!(
                        right.as_str(),
                        "e" | "mas"
                            | "porque"
                            | "então"
                            | "quando"
                            | "and"
                            | "but"
                            | "because"
                            | "then"
                            | "when"
                            | "before"
                            | "while"
                    );
                // A one-letter prefix like "e" could still become "empresa".
                let confirmed_pause = self.pause_at == Some(i) && i - start >= min;
                // A coordinator after a short article phrase often links
                // adjectives ("uma pequena e ...", "a small and ...").
                let linked = matches!(right.as_str(), "e" | "and")
                    && i >= start + 2
                    && matches!(
                        self.previous[i - 2].as_str(),
                        "um" | "uma" | "num" | "numa" | "a" | "an"
                    );
                if punct
                    || (!linked
                        && (confirmed_pause || (i - start >= min && clause && i + 1 < words.len())))
                {
                    cut = i;
                    break;
                }
            }
            if cut == start && stable.saturating_sub(start) >= max {
                // Avoid backing up half a sentence when the budget lands on a
                // number or time. Wait for the next natural stopping point.
                let upper = stable;
                cut = (upper.saturating_sub(2).max(start + min)..=upper)
                    .rev()
                    .find(|&i| can_end(&self.previous[i - 1]) && !number(&self.previous[i]))
                    .unwrap_or(start);
            }
            cut
        };
        if end <= start {
            return None;
        }
        self.sent = end;
        self.pause_at = None;
        Some(Part {
            text: words[start..end].join(" "),
            consumed: end,
        })
    }
}

pub fn voice_scale(profile: u32, queued_ms: f64) -> f64 {
    let base = [0.76_f64, 0.78, 0.95][profile as usize];
    // Modest acceleration while previous translated speech is still playing.
    base - (queued_ms / 24000.0).min(0.06)
}

/// Frame counts at 32 ms. Prefer 320 ms after 10 s, then 160 ms after
/// 16 s. An uninterrupted signal still has a finite 24 s context.
pub fn endpoint(frames: usize, silence: usize, unresolved: Option<usize>) -> bool {
    silence >= 30
        || (frames >= 313 && silence >= 10)
        || (frames >= 500 && silence >= 5)
        || frames >= 750
        || unresolved.is_some_and(|age| silence >= 6 || age >= 32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafts_are_revisable_and_exclude_closed_clauses() {
        let mut p = Prefix::default();
        let text = "We checked the files and started";
        p.update(text, false, 1);
        assert_eq!(p.draft(text), text);
        let first = p.update(text, false, 1).unwrap();
        assert_eq!(first.text, "We checked the files");
        assert_eq!(p.draft(text), "and started");
        assert_eq!(p.draft("We changed the files and started"), "");
        let revised = "We checked the files and stopped.";
        assert_eq!(p.draft(revised), "and stopped.");
        assert_eq!(p.update(revised, true, 1).unwrap().text, "and stopped.");
        assert!(p.draft(revised).is_empty());
    }

    #[test]
    fn review_cues_and_keep_time_with_its_sentence() {
        assert!(needs_review("Não mande os dados."));
        assert!(needs_review("We need 17 samples."));
        assert!(!needs_review("We discussed the next steps."));
        let mut p = Prefix::default();
        let s = "The next meeting starts tomorrow at nine thirty in the morning";
        p.update(s, false, 1);
        assert!(p.update(s, false, 1).is_none());
        assert_eq!(p.update(s, true, 1).unwrap().text, s);
    }
    #[test]
    fn a_pause_inside_a_name_needs_the_following_word() {
        let mut p = Prefix::default();
        for s in [
            "Confirm the meeting with Maria",
            "Confirm the meeting with Maria",
        ] {
            assert!(p.update(s, false, 1).is_none());
        }
        p.mark_pause();
        assert!(
            p.update("Confirm the meeting with Mariana", false, 1)
                .is_none()
        );
        let part = p
            .update("Confirm the meeting with Mariana and", false, 1)
            .unwrap();
        assert_eq!(part.text, "Confirm the meeting with Mariana");
    }

    #[test]
    fn wait_for_a_complete_connector_then_emit_only_the_tail() {
        let mut p = Prefix::default();
        for s in ["Vamos rever os relatórios e", "Vamos rever os relatórios e"] {
            assert!(p.update(s, false, 1).is_none());
        }
        let first = p
            .update("Vamos rever os relatórios e con", false, 1)
            .unwrap();
        assert_eq!(
            (first.text.as_str(), first.consumed),
            ("Vamos rever os relatórios", 4)
        );
        let full = "Vamos rever os relatórios, e confirmar os horários.";
        assert!(p.update(full, false, 1).is_none());
        assert_eq!(
            p.update(full, true, 1).unwrap().text,
            "e confirmar os horários."
        );
        assert!(p.update(full, true, 1).is_none());
    }

    #[test]
    fn protect_clock_times_and_negation() {
        let mut p = Prefix::default();
        let s = "A reunião começa às nove e trinta";
        for _ in 0..3 {
            assert!(p.update(s, false, 1).is_none());
        }
        assert!(!p.can_pause());
        assert!(
            p.update("A reunião começa às nove e trinta da manhã", false, 1)
                .is_none()
        );
        assert!(p.can_pause());
        assert_eq!(p.update(s, true, 1).unwrap().text, s);
        assert!(!can_end("not") && !can_end("não") && !can_end("23"));
    }

    #[test]
    fn a_changed_partial_is_never_replayed() {
        let mut p = Prefix::default();
        let partial = "Check the scheduled times and call";
        p.update(partial, false, 1);
        assert!(p.update(partial, false, 1).is_some());
        let recovered = p
            .update("Change the scheduled times and call", true, 1)
            .unwrap();
        assert_eq!(recovered.text, "and call");
        assert_eq!(p.revision, Revision::Realigned { old: 4, new: 4 });
        assert!(
            p.update("Change the scheduled times and call", true, 1)
                .is_none()
        );
    }

    #[test]
    fn insertion_and_deletion_before_boundary_preserve_only_the_pending_tail() {
        for (text, offset) in [
            ("We finally checked the files and started again", 5),
            ("Checked the files and started again", 3),
            ("We checked the folders and started again", 4),
        ] {
            let mut p = Prefix::default();
            let original = "We checked the files and started";
            assert!(p.update(original, false, 1).is_none());
            assert_eq!(
                p.update(original, false, 1).unwrap().text,
                "We checked the files"
            );
            assert!(p.update(text, false, 1).is_none());
            assert_eq!(
                p.revision,
                Revision::Realigned {
                    old: 4,
                    new: offset
                }
            );
            assert_eq!(p.draft(text), "and started again");
            assert_eq!(p.update(text, true, 1).unwrap().text, "and started again");
        }
    }

    #[test]
    fn uncertain_interim_never_replays_spoken_words_or_poison_next_result() {
        let mut p = Prefix::default();
        p.update("Já analisamos os dados", true, 1).unwrap();
        let interim = "Já analisamos os dados e precisamos conferir";
        p.update(interim, false, 1);
        assert!(p.can_pause());
        assert!(p.update("Outro texto", false, 1).is_none());
        assert_eq!(p.revision, Revision::Unresolved);
        assert!(!p.can_pause());
        assert!(p.draft("Outro texto").is_empty());
        assert_eq!(
            p.update(interim, true, 1).unwrap().text,
            "e precisamos conferir"
        );
    }

    #[test]
    fn ambiguous_or_shortened_final_is_not_a_stream_error() {
        for revised in [
            "Nothing matches",
            "Check",
            "new the times and call the times and call",
        ] {
            let mut p = Prefix::default();
            let original = "Check the times and call";
            p.update(original, false, 1);
            p.update(original, false, 1).unwrap();
            assert!(p.update(revised, true, 1).is_none());
            assert_eq!(p.revision, Revision::Unresolved);
        }
    }

    #[test]
    fn truncated_final_does_not_rewind_to_an_earlier_repeated_phrase() {
        let mut p = Prefix::default();
        p.update("We confirmed our plans and we confirmed", true, 1)
            .unwrap();
        assert!(p.update("We confirmed our plans", true, 1).is_none());
        assert_eq!(p.revision, Revision::Unresolved);
    }

    #[test]
    fn final_revision_without_new_text_has_no_audio() {
        let mut p = Prefix::default();
        p.update("Ana já confirmou a nova data", true, 1).unwrap();
        assert!(
            p.update("Anna já confirmou a nova data.", true, 1)
                .is_none()
        );
        assert!(matches!(p.revision, Revision::Realigned { .. }));
        let next = p
            .update(
                "Anna já confirmou a nova data. Vamos reservar a sala.",
                true,
                1,
            )
            .unwrap();
        assert_eq!(next.text, "Vamos reservar a sala.");
    }

    #[test]
    fn long_unpunctuated_speech_has_ordered_bounded_commits() {
        let words: Vec<_> = (0..90)
            .map(|i| format!("word{}", (b'a' + i % 26) as char))
            .collect();
        let mut p = Prefix::default();
        let mut got = Vec::new();
        for n in 1..=words.len() {
            if let Some(part) = p.update(&words[..n].join(" "), false, 1) {
                got.push(part.text);
            }
        }
        assert!(got.len() > 5);
        got.push(p.update(&words.join(" "), true, 1).unwrap().text);
        assert_eq!(got.join(" "), words.join(" "));
    }

    #[test]
    fn final_after_soft_pause_can_add_a_negation() {
        let mut p = Prefix::default();
        assert!(!p.has_sent());
        let partial = "Ela já confirmou Pedro";
        assert_eq!(p.update(partial, true, 1).unwrap().text, partial);
        assert!(p.has_sent());
        assert_eq!(
            p.update("Ela já confirmou. Pedro, não.", true, 1)
                .unwrap()
                .text,
            "não."
        );
    }

    #[test]
    fn leave_incomplete_phrases_for_the_following_hypothesis() {
        let mut p = Prefix::default();
        p.update("Precisamos saber de onde", false, 1);
        assert!(!p.can_pause());
        p.mark_pause();
        assert!(
            p.update("Precisamos saber de onde partir", false, 1)
                .is_none()
        );
        assert_eq!(
            p.update("Precisamos saber de onde partir.", true, 1)
                .unwrap()
                .text,
            "Precisamos saber de onde partir."
        );
        let mut p = Prefix::default();
        let text = "Preparamos uma proposta de melhoria interna";
        p.update(text, false, 1);
        assert!(p.update(text, false, 1).is_none());
        assert_eq!(p.pending_words(), 6);
    }

    #[test]
    fn renew_context_at_a_pause_and_bound_uncertain_audio() {
        assert!(!endpoint(100, 10, None));
        assert!(endpoint(350, 10, None));
        assert!(endpoint(520, 5, None));
        assert!(!endpoint(625, 0, None));
        assert!(endpoint(750, 0, None));
        assert!(!endpoint(100, 0, Some(4)));
        assert!(endpoint(100, 6, Some(4)));
        assert!(endpoint(100, 0, Some(32)));
    }

    #[test]
    fn playback_speed_is_bounded() {
        assert_eq!(voice_scale(1, 0.), 0.78);
        assert_eq!(voice_scale(1, 8000.), 0.72);
    }
}
