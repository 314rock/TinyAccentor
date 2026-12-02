//! Stage 0: Non-destructive Ukrainian UTF-8 normalizer, tokenizer, manual-stress guard,
//! hyphen/compound handler, and dual P-Run (`Supertonic 3` + `HolosTTS`) output emitter.

pub const ACUTE: char = '\u{0301}';
pub const GRAVE: char = '\u{0300}';
pub const SPACING_ACUTE: char = '\u{00B4}';

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StressFormat {
    /// Default: `за́мок` (`U+0301` immediately after stressed vowel; Supertonic 3 & HolosTTS).
    AcuteAfterVowel,
    /// `за+мок` (`+` after stressed vowel; UNLP 2025 / manual syntax).
    PlusAfterVowel,
    /// `з+амок` (`+` before stressed vowel; Piper / ESPnet conventions).
    PlusBeforeVowel,
    /// `зˈамок` (`ˈ` before stressed vowel).
    IpaBeforeVowel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HomographFallback {
    FrequencyPrior,
    Abstain,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub format: StressFormat,
    /// Default `false`: preserves natural TTS prosody for both Supertonic 3 and HolosTTS.
    pub mark_monosyllables: bool,
    /// Normalize typographic apostrophes (`’`, `ʼ`, `` ` ``, `‘`) to ASCII `'`.
    /// Recommended `true` for P-Run `HolosTTS` (`ipa_uk.rs`) and `Supertonic 3`.
    pub normalize_apostrophes: bool,
    /// Emit secondary stress (`U+0300`) on first stressed component of hyphenated compounds
    /// when `format == AcuteAfterVowel` (supported natively by `HolosTTS` `ipa_uk.rs`).
    pub compound_secondary_stress: bool,
    /// Minimum confidence (`p_top1 - p_top2`) required to commit a contextual homograph choice.
    pub min_homograph_confidence: f32,
    pub homograph_fallback: HomographFallback,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            format: StressFormat::AcuteAfterVowel,
            mark_monosyllables: false,
            normalize_apostrophes: false,
            compound_secondary_stress: false,
            min_homograph_confidence: 0.0,
            homograph_fallback: HomographFallback::FrequencyPrior,
        }
    }
}

impl Options {
    /// Preset tuned for both `P-Run` TTS architectures (`Supertonic 3` and `HolosTTS`).
    pub fn p_run_tts() -> Self {
        Self {
            format: StressFormat::AcuteAfterVowel,
            mark_monosyllables: false,
            normalize_apostrophes: true,
            compound_secondary_stress: false,
            ..Self::default()
        }
    }

    /// Preset tuned specifically for `P-Run` `HolosTTS` (enables compound `U+0300` secondary stress).
    pub fn p_run_holos() -> Self {
        Self {
            compound_secondary_stress: true,
            ..Self::p_run_tts()
        }
    }
}

#[inline]
pub fn is_uk_vowel(c: char) -> bool {
    matches!(
        c,
        'а' | 'е'
            | 'є'
            | 'и'
            | 'і'
            | 'ї'
            | 'о'
            | 'у'
            | 'ю'
            | 'я'
            | 'А'
            | 'Е'
            | 'Є'
            | 'И'
            | 'І'
            | 'Ї'
            | 'О'
            | 'У'
            | 'Ю'
            | 'Я'
    )
}

#[inline]
pub fn is_uk_letter(c: char) -> bool {
    matches!(
        c,
        'а'..='я'
            | 'А'..='Я'
            | 'є'
            | 'Є'
            | 'і'
            | 'І'
            | 'ї'
            | 'Ї'
            | 'ґ'
            | 'Ґ'
    )
}

#[inline]
pub fn is_apostrophe(c: char) -> bool {
    matches!(c, '\'' | '’' | 'ʼ' | '`' | '‘')
}

#[inline]
pub fn is_stress_mark(c: char) -> bool {
    matches!(c, ACUTE | GRAVE | SPACING_ACUTE | '+')
}

#[inline]
pub fn is_hyphen(c: char) -> bool {
    matches!(c, '-' | '\u{2010}' | '\u{2011}')
}

/// Unstressed Ukrainian hyphen particles/prefixes that should not receive primary stress
/// when splitting unknown hyphenated compounds.
pub fn is_unstressed_hyphen_affix(lower: &str) -> bool {
    matches!(
        lower,
        "по" | "будь"
            | "небудь"
            | "казна"
            | "хтозна"
            | "бозна"
            | "аби"
            | "де"
            | "но"
            | "то"
            | "бо"
            | "от"
            | "таки"
            | "пів"
            | "напів"
            | "екс"
            | "віце"
            | "міні"
            | "максі"
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpanKind {
    Word,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenSpan {
    pub byte_start: usize,
    pub byte_end: usize,
    pub kind: SpanKind,
    /// Original characters with stress marks removed (preserving case and apostrophes).
    pub clean_raw: String,
    /// Lowercased, apostrophe-normalized (`'`) lookup form without stress marks.
    pub norm: String,
    /// Total number of Ukrainian vowels in this token.
    pub vowel_count: usize,
    /// 0-based vowel indices that carried user-supplied manual stress (`U+0301`, `U+00B4`, or `+`).
    pub manual_stresses: Vec<u8>,
    /// True if token carried any manual stress (absolute priority: NEVER overwritten!).
    pub locked: bool,
}

/// Parse a raw word slice (possibly containing manual `U+0301`, `U+0300`, `U+00B4`, or `+`
/// either before or after a vowel) into clean text, normalized lookup key, vowel count, and
/// exact 0-based manual stressed vowel indices.
pub fn parse_word_slice(raw: &str) -> (String, String, usize, Vec<u8>) {
    let chars: Vec<char> = raw.chars().collect();
    let mut clean_raw = String::with_capacity(raw.len());
    let mut norm = String::with_capacity(raw.len());
    let mut manual_stresses: Vec<u8> = Vec::new();
    let mut vowel_count: usize = 0;

    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == ACUTE || ch == SPACING_ACUTE {
            if vowel_count > 0 {
                let idx = (vowel_count - 1) as u8;
                if !manual_stresses.contains(&idx) {
                    manual_stresses.push(idx);
                }
            }
            i += 1;
            continue;
        }
        if ch == GRAVE {
            // Preserve secondary-stress lock awareness without merging into primary list unless alone
            i += 1;
            continue;
        }
        if ch == '+' {
            let prev_is_vowel = clean_raw.chars().last().is_some_and(is_uk_vowel);
            let next_is_vowel = i + 1 < chars.len() && is_uk_vowel(chars[i + 1]);
            if prev_is_vowel {
                let idx = (vowel_count - 1) as u8;
                if !manual_stresses.contains(&idx) {
                    manual_stresses.push(idx);
                }
                i += 1;
                continue;
            } else if next_is_vowel {
                // `+` placed BEFORE the stressed vowel (Piper/ESPnet/user manual syntax)
                let v = chars[i + 1];
                clean_raw.push(v);
                for lc in v.to_lowercase() {
                    norm.push(lc);
                }
                let idx = vowel_count as u8;
                vowel_count += 1;
                if !manual_stresses.contains(&idx) {
                    manual_stresses.push(idx);
                }
                i += 2;
                continue;
            } else {
                // Stray '+' not adjacent to a vowel: keep verbatim
                clean_raw.push('+');
                norm.push('+');
                i += 1;
                continue;
            }
        }

        clean_raw.push(ch);
        if is_uk_vowel(ch) {
            vowel_count += 1;
        }
        if is_apostrophe(ch) {
            norm.push('\'');
        } else if is_hyphen(ch) {
            norm.push('-');
        } else {
            for lc in ch.to_lowercase() {
                norm.push(lc);
            }
        }
        i += 1;
    }

    (clean_raw, norm, vowel_count, manual_stresses)
}

/// Non-destructively tokenize UTF-8 Ukrainian text into contiguous `TokenSpan`s.
/// Concatenating `&text[s.byte_start..s.byte_end]` over all spans equals `text` byte-for-byte.
pub fn tokenize_spans(text: &str) -> Vec<TokenSpan> {
    let mut spans = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut i = 0;

    let is_word_start = |idx: usize| -> bool {
        let ch = chars[idx].1;
        if is_uk_letter(ch) {
            return true;
        }
        // Leading '+' immediately before a Ukrainian vowel (`+замок` -> invalid? no, `+озеро` -> valid!)
        if ch == '+' && idx + 1 < n && is_uk_vowel(chars[idx + 1].1) {
            return true;
        }
        false
    };

    while i < n {
        if is_word_start(i) {
            let start_idx = i;
            let byte_start = chars[i].0;
            i += 1;
            while i < n {
                let ch = chars[i].1;
                if is_uk_letter(ch) || ch == ACUTE || ch == GRAVE || ch == SPACING_ACUTE {
                    i += 1;
                } else if ch == '+' {
                    let prev_is_v = is_uk_vowel(chars[i - 1].1);
                    let next_is_v = i + 1 < n && is_uk_vowel(chars[i + 1].1);
                    if prev_is_v || next_is_v {
                        i += 1;
                    } else {
                        break;
                    }
                } else if is_apostrophe(ch) || is_hyphen(ch) {
                    // Only glue apostrophe/hyphen if followed by a Ukrainian letter or `+`+vowel
                    if i + 1 < n && (is_uk_letter(chars[i + 1].1) || (chars[i + 1].1 == '+' && i + 2 < n && is_uk_vowel(chars[i + 2].1))) {
                        i += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            let byte_end = if i < n { chars[i].0 } else { text.len() };
            let slice = &text[byte_start..byte_end];
            let (clean_raw, norm, vowel_count, manual_stresses) = parse_word_slice(slice);
            let locked = !manual_stresses.is_empty() || slice.contains(GRAVE);
            let _ = start_idx;
            spans.push(TokenSpan {
                byte_start,
                byte_end,
                kind: SpanKind::Word,
                clean_raw,
                norm,
                vowel_count,
                manual_stresses,
                locked,
            });
        } else {
            let byte_start = chars[i].0;
            i += 1;
            while i < n && !is_word_start(i) {
                i += 1;
            }
            let byte_end = if i < n { chars[i].0 } else { text.len() };
            let slice = &text[byte_start..byte_end];
            spans.push(TokenSpan {
                byte_start,
                byte_end,
                kind: SpanKind::Other,
                clean_raw: slice.to_string(),
                norm: String::new(),
                vowel_count: 0,
                manual_stresses: Vec::new(),
                locked: false,
            });
        }
    }

    spans
}

/// Emit a single word with primary stress on `primary_vowels` (0-based vowel indices) and
/// optional secondary stress on `secondary_vowels` (emitted as `U+0300` when `AcuteAfterVowel`).
pub fn render_word(
    clean_raw: &str,
    primary_vowels: &[u8],
    secondary_vowels: &[u8],
    opts: &Options,
) -> String {
    let mut out = String::with_capacity(clean_raw.len() + primary_vowels.len() * 2 + 4);
    let mut v_idx: usize = 0;

    for ch in clean_raw.chars() {
        let emitted_ch = if opts.normalize_apostrophes && is_apostrophe(ch) {
            '\''
        } else {
            ch
        };
        if is_uk_vowel(ch) {
            let idx = v_idx as u8;
            let is_primary = primary_vowels.contains(&idx);
            let is_secondary = !is_primary
                && opts.compound_secondary_stress
                && secondary_vowels.contains(&idx);
            match opts.format {
                StressFormat::AcuteAfterVowel => {
                    out.push(emitted_ch);
                    if is_primary {
                        out.push(ACUTE);
                    } else if is_secondary {
                        out.push(GRAVE);
                    }
                }
                StressFormat::PlusAfterVowel => {
                    out.push(emitted_ch);
                    if is_primary {
                        out.push('+');
                    }
                }
                StressFormat::PlusBeforeVowel => {
                    if is_primary {
                        out.push('+');
                    }
                    out.push(emitted_ch);
                }
                StressFormat::IpaBeforeVowel => {
                    if is_primary {
                        out.push('ˈ');
                    } else if is_secondary {
                        out.push('ˌ');
                    }
                    out.push(emitted_ch);
                }
            }
            v_idx += 1;
        } else {
            out.push(emitted_ch);
        }
    }

    out
}

/// Strip all Ukrainian stress marks (`U+0301`, `U+0300`, `U+00B4`, `ˈ`, `ˌ`) from text.
pub fn strip_stress_marks(text: &str) -> String {
    text.chars()
        .filter(|&c| !matches!(c, ACUTE | GRAVE | SPACING_ACUTE | 'ˈ' | 'ˌ'))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_preserves_exact_bytes_and_manual_stress_lock() {
        let samples = [
            "Привіт, світе! Як справи?",
            "Старий за́мок стоїть на горі — а не замо+к і не з+амок.",
            "Кам’яне́ць-Подільський, пів-Києва, будь-який, Д'Артаньян, обʼєкт!",
            "   Багато   пробілів\nі\tтабів... 2026 р., 100% (OK) — «цитата»!  ",
            "+Озеро глибоке, а о+сінь тепла.",
            "їжак, єнот, ґанок, м’ясо, п'ять, сьомий, 1+1=2.",
        ];
        for text in samples {
            let spans = tokenize_spans(text);
            let rebuilt: String = spans
                .iter()
                .map(|s| &text[s.byte_start..s.byte_end])
                .collect();
            assert_eq!(rebuilt, text, "span partition must be byte-exact");
        }
    }

    #[test]
    fn manual_stress_all_syntaxes_parsed_and_locked() {
        let spans = tokenize_spans("за́мок замо+к з+амок +озеро 1+1");
        let words: Vec<&TokenSpan> = spans.iter().filter(|s| s.kind == SpanKind::Word).collect();
        assert_eq!(words.len(), 4);
        assert_eq!(words[0].norm, "замок");
        assert_eq!(words[0].manual_stresses, vec![0]);
        assert!(words[0].locked);

        assert_eq!(words[1].norm, "замок");
        assert_eq!(words[1].manual_stresses, vec![1]);
        assert!(words[1].locked);

        assert_eq!(words[2].norm, "замок");
        assert_eq!(words[2].manual_stresses, vec![0]);
        assert!(words[2].locked);

        assert_eq!(words[3].norm, "озеро");
        assert_eq!(words[3].manual_stresses, vec![0]);
        assert!(words[3].locked);
    }

    #[test]
    fn apostrophe_canonicalization_for_prun_holos() {
        let spans = tokenize_spans("м’ясо обʼєкт п'ять");
        let opts = Options::p_run_tts();
        let out: String = spans
            .iter()
            .map(|s| {
                if s.kind == SpanKind::Word {
                    let v = if s.norm == "об'єкт" { 1 } else { 0 };
                    render_word(&s.clean_raw, &[v], &[], &opts)
                } else {
                    s.clean_raw.clone()
                }
            })
            .collect();
        assert_eq!(out, "м'я́со об'є́кт п'я́ть");
        assert!(!out.contains('’'));
        assert!(!out.contains('ʼ'));
    }

    #[test]
    fn property_tests_1000_random_sentences_invariants() {
        // Deterministic xorshift64 PRNG — zero external dependencies
        let mut state: u64 = 0x5EED_3140_CAFE_BABEu64;
        let mut next = || -> usize {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as usize
        };
        let vocab = [
            "замок", "Україна", "п'ять", "м’ясо", "обʼєкт", "темно-синій", "будь-який",
            "її", "він", "у", "на", "Київ", "Д'Артаньян", "123", "Hello", "2+2",
            "за́мок", "замо+к", "з+амок", "помилка", "голови", "руки", "вікна",
        ];
        let seps = [" ", ", ", ". ", "! ", "? ", " — ", "\n", " (", ") ", " «", "» ", ": "];
        let opts_plain = Options::default();
        let opts_prun = Options::p_run_tts();

        for _ in 0..1000 {
            let len = 1 + (next() % 18);
            let mut s = String::new();
            for j in 0..len {
                if j > 0 {
                    s.push_str(seps[next() % seps.len()]);
                }
                s.push_str(vocab[next() % vocab.len()]);
            }

            // Deterministic mock accentuator using Stage 0 spans
            let accentuate_mock = |input: &str, opts: &Options| -> String {
                let spans = tokenize_spans(input);
                let mut out = String::with_capacity(input.len() + 32);
                for sp in &spans {
                    if sp.kind == SpanKind::Other {
                        out.push_str(&sp.clean_raw);
                    } else if sp.locked {
                        out.push_str(&render_word(&sp.clean_raw, &sp.manual_stresses, &[], opts));
                    } else if sp.vowel_count <= 1 && !opts.mark_monosyllables {
                        out.push_str(&render_word(&sp.clean_raw, &[], &[], opts));
                    } else {
                        let pick = (sp.vowel_count - 1) as u8;
                        out.push_str(&render_word(&sp.clean_raw, &[pick], &[], opts));
                    }
                }
                out
            };

            // Invariant 1: round-trip when input has no '+' manual marks
            let out1 = accentuate_mock(&s, &opts_plain);
            if !s.contains('+') {
                assert_eq!(strip_stress_marks(&out1), strip_stress_marks(&s));
            }
            // Invariant 2: strict idempotency accentuate(accentuate(s)) == accentuate(s)
            let out2 = accentuate_mock(&out1, &opts_plain);
            assert_eq!(out2, out1, "idempotency failed on: {s}");

            // Invariant 3: P-Run TTS preset never leaves typographic apostrophes inside words
            let out_tts = accentuate_mock(&s, &opts_prun);
            for sp in tokenize_spans(&out_tts) {
                if sp.kind == SpanKind::Word {
                    assert!(!sp.clean_raw.contains('’') && !sp.clean_raw.contains('ʼ'));
                }
            }
            // Invariant 4: P-Run TTS preset is also idempotent
            assert_eq!(accentuate_mock(&out_tts, &opts_prun), out_tts);
        }
    }
}
