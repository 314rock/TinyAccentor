//! CLI parity verifier & latency benchmark binary for pure-Rust `tinyaccent` (Stage 0+1+2 and Stage 0+1+2+3).
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::time::Instant;
use tinyaccent::{Accentuator, Options};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage:\n  tinyaccent-bench parity <model.tacc2> <parity_5000.jsonl>\n  tinyaccent-bench parity3 <model.tacc> <stage3_parity_500.jsonl>\n  tinyaccent-bench run <model.tacc|tacc2> <input_plain.txt> <output_stressed.txt>"
        );
        std::process::exit(2);
    }
    let cmd = &args[1];
    let model_bytes = fs::read(&args[2]).expect("failed to read model");
    let acc = Accentuator::from_bytes(&model_bytes).expect("failed to load model");
    drop(model_bytes);

    match cmd.as_str() {
        "parity" => {
            let f = fs::File::open(&args[3]).expect("failed to open parity file");
            let reader = BufReader::new(f);
            let mut total = 0usize;
            let mut cnn_match = 0usize;
            let mut final_match = 0usize;
            let mut max_prob_diff = 0.0f32;
            let t0 = Instant::now();
            for line in reader.lines() {
                let line = line.unwrap();
                if line.trim().is_empty() {
                    continue;
                }
                let word = extract_str(&line, "\"word\": \"");
                let py_cnn_v = extract_u8(&line, "\"cnn_int8_vowel\": ");
                let py_prob = extract_f32(&line, "\"cnn_int8_prob\": ");
                let py_final_v = extract_u8(&line, "\"final_unambig_vowel\": ");

                let pred = acc.bundle().cnn.predict(&word).expect("CNN returned None");
                if pred.vowel_idx == py_cnn_v {
                    cnn_match += 1;
                }
                let diff = (pred.top1_prob - py_prob).abs();
                if diff > max_prob_diff {
                    max_prob_diff = diff;
                }
                let final_v = acc.bundle().exceptions.get(&word).unwrap_or(pred.vowel_idx);
                if final_v == py_final_v {
                    final_match += 1;
                }
                total += 1;
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "PARITY: total={total} cnn_int8_match={cnn_match}/{total} ({:.4}%) final_unambig_match={final_match}/{total} ({:.4}%) max_prob_diff={max_prob_diff:.6} avg_us_per_word={:.1}",
                100.0 * cnn_match as f64 / total as f64,
                100.0 * final_match as f64 / total as f64,
                elapsed_ms * 1000.0 / total as f64
            );
            assert_eq!(cnn_match, total, "Python <-> Rust INT8 CNN parity mismatch!");
            assert_eq!(final_match, total, "Final unambiguous dictionary accuracy < 100%!");
        }
        "parity3" => {
            let ctx = acc.bundle().context.as_ref().expect("model has no Stage 3 context");
            let f = fs::File::open(&args[3]).expect("failed to open parity3 file");
            let reader = BufReader::new(f);
            let mut sents = 0usize;
            let mut total_toks = 0usize;
            let mut exact_toks = 0usize;
            let mut max_logit_diff = 0.0f32;
            let t0 = Instant::now();
            for line in reader.lines() {
                let line = line.unwrap();
                if line.trim().is_empty() {
                    continue;
                }
                let tokens = parse_str_array(&line, "\"tokens\": [");
                let scores = ctx.score_tokens(&tokens, &acc.bundle().homographs);
                let targets = parse_targets(&line);
                for (ti, py_v, py_logits) in targets {
                    let rs_l = &scores[ti];
                    assert_eq!(rs_l.len(), py_logits.len(), "vowel count mismatch at sent {sents} tok {ti}");
                    let mut rs_v = 0usize;
                    let mut best = f32::NEG_INFINITY;
                    for (vi, &v) in rs_l.iter().enumerate() {
                        if v > best {
                            best = v;
                            rs_v = vi;
                        }
                        let d = (v - py_logits[vi]).abs();
                        if d > max_logit_diff {
                            max_logit_diff = d;
                        }
                    }
                    if rs_v == py_v {
                        exact_toks += 1;
                    }
                    total_toks += 1;
                }
                sents += 1;
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "PARITY3: sents={sents} tokens={total_toks} exact_match={exact_toks}/{total_toks} ({:.4}%) max_logit_diff={max_logit_diff:.5} avg_ms_per_sent={:.3}",
                100.0 * exact_toks as f64 / total_toks.max(1) as f64,
                ms / sents.max(1) as f64
            );
            assert_eq!(exact_toks, total_toks, "Python <-> Rust Stage 3 parity mismatch!");
        }
        "run" => {
            let lines: Vec<String> = fs::read_to_string(&args[3])
                .expect("failed to read input")
                .lines()
                .map(str::to_string)
                .collect();
            let opts = Options::default();
            for s in lines.iter().take(5) {
                let _ = acc.accentuate(s, &opts);
            }
            let mut lats = Vec::with_capacity(lines.len());
            let mut out_f = BufWriter::new(fs::File::create(&args[4]).expect("create output"));
            for s in &lines {
                let t0 = Instant::now();
                let res = acc.accentuate(s, &opts);
                lats.push(t0.elapsed().as_secs_f64() * 1000.0);
                writeln!(out_f, "{res}").unwrap();
            }
            lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let n = lats.len();
            let mean: f64 = lats.iter().sum::<f64>() / n as f64;
            println!(
                "RUN: n={n} mean={mean:.3}ms p50={:.3}ms p95={:.3}ms p99={:.3}ms",
                lats[n / 2],
                lats[(0.95 * (n - 1) as f64) as usize],
                lats[(0.99 * (n - 1) as f64) as usize]
            );
        }
        other => panic!("unknown command {other}"),
    }
}

fn extract_str(line: &str, key: &str) -> String {
    let i = line.find(key).unwrap() + key.len();
    let rest = &line[i..];
    let j = rest.find('"').unwrap();
    rest[..j].to_string()
}

fn extract_u8(line: &str, key: &str) -> u8 {
    let i = line.find(key).unwrap() + key.len();
    let rest = &line[i..];
    let j = rest.find([',', '}']).unwrap();
    rest[..j].trim().parse().unwrap()
}

fn extract_f32(line: &str, key: &str) -> f32 {
    let i = line.find(key).unwrap() + key.len();
    let rest = &line[i..];
    let j = rest.find([',', '}']).unwrap();
    rest[..j].trim().parse().unwrap()
}

fn parse_str_array(line: &str, key: &str) -> Vec<String> {
    let start = line.find(key).unwrap() + key.len();
    let bytes = line.as_bytes();
    let mut i = start;
    let mut out = Vec::new();
    while i < bytes.len() {
        while i < bytes.len() && matches!(bytes[i], b' ' | b',') {
            i += 1;
        }
        if bytes[i] == b']' {
            break;
        }
        assert_eq!(bytes[i], b'"');
        i += 1;
        let mut buf = Vec::new();
        while i < bytes.len() {
            if bytes[i] == b'"' {
                i += 1;
                break;
            }
            if bytes[i] == b'\\' {
                i += 1;
                buf.push(bytes[i]);
                i += 1;
            } else {
                buf.push(bytes[i]);
                i += 1;
            }
        }
        out.push(String::from_utf8(buf).unwrap());
    }
    out
}

fn parse_targets(line: &str) -> Vec<(usize, usize, Vec<f32>)> {
    let key = "\"targets\": [";
    let start = line.find(key).unwrap() + key.len();
    let rest = &line[start..];
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = rest[pos..].find("{\"t\": ") {
        let s = pos + rel;
        let end = rest[s..].find('}').unwrap() + s;
        let chunk = &rest[s..=end];
        let t = extract_u8(chunk, "\"t\": ") as usize;
        let v = extract_u8(chunk, "\"v\": ") as usize;
        let ls = chunk.find("\"logits\": [").unwrap() + "\"logits\": [".len();
        let le = chunk[ls..].find(']').unwrap() + ls;
        let logits: Vec<f32> = chunk[ls..le]
            .split(',')
            .filter(|x| !x.trim().is_empty())
            .map(|x| x.trim().parse().unwrap())
            .collect();
        out.push((t, v, logits));
        pos = end + 1;
    }
    out
}
