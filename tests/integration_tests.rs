use std::fs;
use tinyaccent::{Accentuator, DecisionSource, Options, StressFormat};

fn load_extended() -> Accentuator {
    let bytes = fs::read("models/tinyaccent-extended-v5.tacc")
        .expect("models/tinyaccent-extended-v5.tacc must exist");
    Accentuator::from_bytes(&bytes).expect("failed to parse extended v5 bundle")
}

fn load_standard() -> Accentuator {
    let bytes = fs::read("models/tinyaccent-standard-v5.tacc")
        .expect("models/tinyaccent-standard-v5.tacc must exist");
    Accentuator::from_bytes(&bytes).expect("failed to parse standard v5 bundle")
}

#[test]
fn loads_both_shipped_models() {
    let extended = load_extended();
    let std_m = load_standard();
    assert!(extended.has_context());
    assert!(std_m.has_context());
}

#[test]
fn disambiguates_ukrainian_heteronyms_in_context() {
    let opts = Options {
        format: StressFormat::PlusAfterVowel,
        ..Options::default()
    };

    for acc in [load_extended(), load_standard()] {
        // ві+кна (nom.pl.) vs вікна+ (gen.sg.)
        let windows_pl = acc.accentuate("Усі вікна будинку виходять на південь.", &opts);
        let window_gen = acc.accentuate("Він підійшов до відчиненого вікна.", &opts);
        assert!(windows_pl.contains("ві+кна"), "got: {windows_pl}");
        assert!(window_gen.contains("вікна+"), "got: {window_gen}");

        // го+ри (nom.pl.) vs гори+ (gen.sg.)
        let mountains_pl = acc.accentuate("Високі гори вкриті білим снігом.", &opts);
        let mountain_gen = acc.accentuate("З вершини гори видно все місто.", &opts);
        assert!(mountains_pl.contains("го+ри"), "got: {mountains_pl}");
        assert!(mountain_gen.contains("гори+"), "got: {mountain_gen}");

        // за+мок (castle) vs замо+к (lock)
        let castle = acc.accentuate("На високій скелі стоїть старовинний замок.", &opts);
        let door_lock = acc.accentuate("Він повісив на ворота новий замок.", &opts);
        assert!(castle.contains("за+мок"), "got: {castle}");
        assert!(door_lock.contains("замо+к"), "got: {door_lock}");

        // те+пла (adj. fem.) vs тепла+ (noun gen.sg.)
        let warm_adj = acc.accentuate("Ця вода дуже тепла влітку.", &opts);
        let warmth_gen = acc.accentuate("Нам не вистачає душевного тепла.", &opts);
        assert!(warm_adj.contains("те+пла"), "got: {warm_adj}");
        assert!(warmth_gen.contains("тепла+"), "got: {warmth_gen}");

        // слова+ (nom.pl.) vs сло+ва (gen.sg.)
        let words_pl = acc.accentuate("У нього були теплі слова подяки.", &opts);
        let word_gen = acc.accentuate("Не вір жодному слову цього слова.", &opts);
        assert!(words_pl.contains("слова+"), "got: {words_pl}");
        assert!(word_gen.contains("сло+ва"), "got: {word_gen}");
    }
}

#[test]
fn preserves_manual_stress_locks_and_formats() {
    let acc = load_extended();

    // Pre-stressed token must remain locked regardless of context
    let analysis = acc.analyze("Старий замо\u{0301}к стоїть на горі.", &Options::default());
    let locked = analysis
        .tokens
        .iter()
        .find(|t| t.norm == "замок")
        .expect("token замок missing");
    assert_eq!(locked.source, DecisionSource::ManualLocked);
    assert_eq!(locked.primary_vowels, vec![1]);

    // Check all four output stress formats on a known word
    let sample = "Україна";
    let f_acute = acc.accentuate(sample, &Options { format: StressFormat::AcuteAfterVowel, ..Options::default() });
    let f_pa = acc.accentuate(sample, &Options { format: StressFormat::PlusAfterVowel, ..Options::default() });
    let f_pb = acc.accentuate(sample, &Options { format: StressFormat::PlusBeforeVowel, ..Options::default() });
    let f_ipa = acc.accentuate(sample, &Options { format: StressFormat::IpaBeforeVowel, ..Options::default() });

    assert_eq!(f_acute, "Украї\u{0301}на");
    assert_eq!(f_pa, "Украї+на");
    assert_eq!(f_pb, "Укра+їна");
    assert_eq!(f_ipa, "Украˈїна");
}

#[test]
fn handles_punctuation_monosyllables_and_apostrophes() {
    let acc = load_extended();
    let opts = Options {
        normalize_apostrophes: true,
        ..Options::default()
    };
    let out = acc.accentuate("У сім’ї та на звʼязку — усе добре!", &opts);
    assert!(!out.contains('’') && !out.contains('ʼ'));
    // Monosyllables "У", "та", "на" remain unmarked by default
    assert!(out.starts_with("У "));
}
