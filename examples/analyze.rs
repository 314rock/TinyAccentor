//! Detailed token-level inspection example for `tinyaccent`.
//!
//! Run with:
//!   cargo run --release --example analyze

use std::fs;
use tinyaccent::{Accentuator, Options};

fn main() {
    let model_bytes = fs::read("models/tinyaccent-extended-v4.tacc")
        .expect("run from repository root");
    let acc = Accentuator::from_bytes(&model_bytes).expect("failed to load .tacc bundle");
    drop(model_bytes);

    let text = "Високі гори вкриті білим снігом, а з вершини гори видно все місто.";
    let analysis = acc.analyze(text, &Options::default());

    println!("Output: {}\n", analysis.text);
    for tok in &analysis.tokens {
        println!(
            "{:16} -> {:18} | source={:<18?} | vowels={:?} | hom_mask=0x{:04x} | conf={:.3}",
            tok.clean_raw,
            tok.output,
            tok.source,
            tok.primary_vowels,
            tok.homograph_mask,
            tok.confidence
        );
    }
}
