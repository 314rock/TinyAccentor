//! Basic library usage example for `tinyaccent`.
//!
//! Run with:
//!   cargo run --release --example basic

use std::fs;
use tinyaccent::{Accentuator, Options, StressFormat};

fn main() {
    let model_bytes = fs::read("models/tinyaccent-extended-v5.tacc")
        .expect("run from repository root so models/tinyaccent-extended-v5.tacc is found");
    let acc = Accentuator::from_bytes(&model_bytes).expect("failed to load .tacc bundle");
    drop(model_bytes);

    let sentences = [
        "Високі гори вкриті білим снігом.",
        "З вершини гори видно все місто.",
        "Усі вікна будинку виходять на південь.",
        "Він підійшов до відчиненого вікна.",
        "Ця вода дуже тепла влітку.",
        "Нам не вистачає душевного тепла.",
        "На високій скелі стоїть старовинний замок.",
        "Він повісив на ворота новий замок.",
    ];

    let opts = Options::default();
    println!("=== Acute after vowel (default, U+0301) ===");
    for s in &sentences {
        println!("  {}", acc.accentuate(s, &opts));
    }

    let plus_opts = Options {
        format: StressFormat::PlusAfterVowel,
        ..Options::default()
    };
    println!("\n=== Plus after vowel (+) ===");
    println!("  {}", acc.accentuate(sentences[0], &plus_opts));
}
