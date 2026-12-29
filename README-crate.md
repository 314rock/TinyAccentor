# tinyAccent

Offline Ukrainian lexical stress prediction in Rust. The engine preserves punctuation,
case and manual stress marks. Enable the optional `simd` feature for accelerated inference.

The portable build forbids unsafe code; the optional SIMD kernels use unsafe intrinsics.

## Rust library

The registry commands below apply once 0.6.1 is published. For a local checkout, use `cargo add --path /path/to/TinyAccentor`.

```sh
cargo add tinyaccent@0.6.1
```

Download [Extended v5](https://huggingface.co/314rock/TinyAccentor/resolve/main/tinyaccent-extended-v5.tacc)
or [Standard v5](https://huggingface.co/314rock/TinyAccentor/resolve/main/tinyaccent-standard-v5.tacc)
into a local `models/` directory. Load the file once and reuse the engine.

```rust
use tinyaccent::{Accentuator, Options};

fn main() -> Result<(), String> {
    let weights = std::fs::read("models/tinyaccent-extended-v5.tacc").map_err(|e| e.to_string())?;
    let engine = Accentuator::from_bytes(&weights)?;
    drop(weights);
    println!("{}", engine.accentuate("З вершини гори видно все місто.", &Options::default()));
    Ok(())
}
```

## Command line

```sh
cargo install tinyaccent --version 0.6.1 --locked --bin tinyaccent-cli
tinyaccent-cli -m models/tinyaccent-extended-v5.tacc "З вершини гори видно все місто."
```

The engine uses the Apache-2.0 license. Model provenance and SHA-256 checksums
are documented in the [release notes](https://github.com/314rock/TinyAccentor/releases/tag/v0.6.0).
