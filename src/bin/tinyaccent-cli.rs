//! Command-line interface for `tinyaccent` — offline Ukrainian contextual stress marking.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use tinyaccent::{Accentuator, Options, StressFormat};

const DEFAULT_MODEL: &str = "models/tinyaccent-extended-v4.tacc";

fn print_help() {
    println!(
        "tinyaccent-cli {} — Offline Ukrainian contextual stress engine (pure safe Rust)

USAGE:
    tinyaccent-cli [OPTIONS] [TEXT...]
    echo \"Високі гори вкриті білим снігом.\" | tinyaccent-cli [OPTIONS]

OPTIONS:
    -m, --model <PATH>          Path to .tacc / .tacc2 model bundle
                                (default: {DEFAULT_MODEL})
    -f, --format <FMT>          Stress mark format:
                                  acute       го́ри  (U+0301 after vowel, default)
                                  plus-after  го+ри (+ after vowel)
                                  plus-before г+ори (+ before vowel)
                                  ipa         гˈори (ˈ before vowel)
    -i, --input <FILE>          Read UTF-8 lines from input file
    -o, --output <FILE>         Write stressed UTF-8 lines to output file
    -a, --analyze               Print per-token decision source and confidence
        --mark-monosyllables    Also mark single-vowel words
        --normalize-apostrophes Normalize typographic apostrophes to ASCII '
        --compound-secondary    Emit U+0300 secondary stress on hyphenated compounds
    -V, --version               Print version information
    -h, --help                  Print this help message",
        env!("CARGO_PKG_VERSION")
    );
}

fn parse_format(s: &str) -> Result<StressFormat, String> {
    match s {
        "acute" => Ok(StressFormat::AcuteAfterVowel),
        "plus-after" | "plus_after" => Ok(StressFormat::PlusAfterVowel),
        "plus-before" | "plus_before" => Ok(StressFormat::PlusBeforeVowel),
        "ipa" => Ok(StressFormat::IpaBeforeVowel),
        other => Err(format!(
            "unknown format '{other}' (expected: acute, plus-after, plus-before, ipa)"
        )),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut model_path = PathBuf::from(DEFAULT_MODEL);
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut analyze = false;
    let mut opts = Options::default();
    let mut inline_parts: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return;
            }
            "-V" | "--version" => {
                println!("tinyaccent-cli {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "-m" | "--model" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --model requires a path");
                    std::process::exit(2);
                }
                model_path = PathBuf::from(&args[i]);
            }
            "-f" | "--format" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --format requires a value");
                    std::process::exit(2);
                }
                match parse_format(&args[i]) {
                    Ok(fmt) => opts.format = fmt,
                    Err(e) => {
                        eprintln!("error: {e}");
                        std::process::exit(2);
                    }
                }
            }
            "-i" | "--input" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --input requires a file path");
                    std::process::exit(2);
                }
                input_path = Some(PathBuf::from(&args[i]));
            }
            "-o" | "--output" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --output requires a file path");
                    std::process::exit(2);
                }
                output_path = Some(PathBuf::from(&args[i]));
            }
            "-a" | "--analyze" => analyze = true,
            "--mark-monosyllables" => opts.mark_monosyllables = true,
            "--normalize-apostrophes" => opts.normalize_apostrophes = true,
            "--compound-secondary" => opts.compound_secondary_stress = true,
            "--" => {
                inline_parts.extend(args[i + 1..].iter().cloned());
                break;
            }
            flag if flag.starts_with('-') => {
                eprintln!("error: unknown option '{flag}' (run with --help)");
                std::process::exit(2);
            }
            text => inline_parts.push(text.to_string()),
        }
        i += 1;
    }

    let model_bytes = fs::read(&model_path).unwrap_or_else(|e| {
        eprintln!(
            "error: failed to read model '{}': {e}\nPass --model <path/to/model.tacc>.",
            model_path.display()
        );
        std::process::exit(1);
    });
    let acc = Accentuator::from_bytes(&model_bytes).unwrap_or_else(|e| {
        eprintln!("error: failed to load model '{}': {e}", model_path.display());
        std::process::exit(1);
    });
    drop(model_bytes);

    let process_line = |line: &str, out: &mut dyn Write| -> io::Result<()> {
        if analyze {
            let res = acc.analyze(line, &opts);
            writeln!(out, "{}", res.text)?;
            for tok in &res.tokens {
                writeln!(
                    out,
                    "  {:20} -> {:22} | {:?} | vowels={:?} | mask=0x{:04x} | conf={:.3}",
                    tok.clean_raw,
                    tok.output,
                    tok.source,
                    tok.primary_vowels,
                    tok.homograph_mask,
                    tok.confidence
                )?;
            }
        } else {
            writeln!(out, "{}", acc.accentuate(line, &opts))?;
        }
        Ok(())
    };

    let mut out_writer: Box<dyn Write> = match output_path {
        Some(ref p) => Box::new(BufWriter::new(fs::File::create(p).unwrap_or_else(|e| {
            eprintln!("error: failed to create '{}': {e}", p.display());
            std::process::exit(1);
        }))),
        None => Box::new(BufWriter::new(io::stdout().lock())),
    };

    if let Some(ref inp) = input_path {
        let content = fs::read_to_string(inp).unwrap_or_else(|e| {
            eprintln!("error: failed to read '{}': {e}", inp.display());
            std::process::exit(1);
        });
        for line in content.lines() {
            process_line(line, &mut *out_writer).expect("write error");
        }
    } else if !inline_parts.is_empty() {
        let joined = inline_parts.join(" ");
        process_line(&joined, &mut *out_writer).expect("write error");
    } else {
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let line = line.expect("stdin read error");
            process_line(&line, &mut *out_writer).expect("write error");
        }
    }
    out_writer.flush().expect("flush error");
}
