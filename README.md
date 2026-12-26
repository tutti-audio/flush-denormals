# flush-denormals

[![crates.io](https://img.shields.io/crates/v/flush-denormals.svg)](https://crates.io/crates/flush-denormals)
[![docs.rs](https://docs.rs/flush-denormals/badge.svg)](https://docs.rs/flush-denormals)
[![CI](https://github.com/tutti-audio/flush-denormals/actions/workflows/ci.yml/badge.svg)](https://github.com/tutti-audio/flush-denormals/actions/workflows/ci.yml)
[![license](https://img.shields.io/crates/l/flush-denormals.svg)](#license)
[![rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://github.com/tutti-audio/flush-denormals/blob/main/Cargo.toml)

Stop very small numbers from slowing your audio code down.

A sound that fades away, such as the echo of a note in a reverb, can suddenly cost far more CPU just as it gets too quiet to hear. The program then misses its deadline and the sound crackles.

The cause is *denormal* (or *subnormal*) numbers: floating-point numbers so close to zero (below about `1.2e-38` for an `f32`) that they are stored in a special form. Some processors take tens of cycles per operation on them.

`with_no_denormals(f)` sets the processor to use zero instead, runs `f`, and puts the setting back when `f` returns or panics.

- Calls can be nested, and the code inside cannot leave the setting changed.
- It costs one register read and two writes, with no allocation and no system call. `no_std`.
- x86_64 (FTZ and DAZ in MXCSR) and aarch64 (FZ in FPCR). On any other architecture, wasm32 included, the closure just runs.

## Example

```toml
[dependencies]
flush-denormals = "0.1"
```

```rust
use flush_denormals::with_no_denormals;

fn audio_callback(buffer: &mut [f32]) {
    with_no_denormals(|| {
        for sample in buffer.iter_mut() {
            *sample *= 0.5;
        }
    });
}

fn main() {
    let mut buffer = [1.0; 4];
    audio_callback(&mut buffer);
    assert_eq!(buffer, [0.5; 4]);
}
```

Needs Rust 1.100 or later. The [documentation](https://docs.rs/flush-denormals) says more.

## Soundness

Running Rust code with these flags set is undefined behavior by the letter of the rules. LLVM's LangRef says that results "assume the round-to-nearest rounding mode, and subnormals are assumed to be preserved", and that running in an environment where this does not hold "typically leads to undefined behavior". The docs of `_mm_setcsr` call changing the denormals-are-zero, rounding or exception-mask bits "immediate Undefined Behavior". This crate does exactly that, for the duration of the closure.

The function is safe by choice, not by proof. What makes the choice defensible, and what you must hold to:

- **The deviation reaches only float values.** With the flags set, an operation on or producing a subnormal returns zero, and the optimizer, which assumes subnormals are preserved, may fold the same expression to the unflushed value. Either way the result is one float near zero instead of another.
- **Never make memory safety depend on an exact float result inside the closure.** Bound or clamp a float-to-index cast before it indexes, and let no `unsafe` code index with an integer derived from a float that may be near the subnormal range. Do not rely on a bit-exact result near zero: it can differ between optimisation levels and targets.
- **The mode cannot outlive the call.** `f` is a closure, so there is no guard to `mem::forget` or drop out of order; the restore is a private `!Send` value that runs on the same thread on return and on unwind. Code in `f` that writes MXCSR or FPCR itself is undone on exit.

The rustdoc `# Soundness` section on `with_no_denormals` has the full quotes.

## Compared with `no_denormals` 0.3.0

- The API is safe (`with_no_denormals`), where `no_denormals` is an `unsafe fn`. The soundness position above is the price: the safety of the call rests on the caller's discipline about float values, not on a guarantee from Rust.
- On an architecture other than x86_64 and aarch64 (wasm32 included) it is a no-op, where `no_denormals` is a `compile_error!`.
- It uses `asm!` rather than the deprecated `_mm_*csr` intrinsics.
- It does not set aarch64's FZ16 (half-precision), and it does not support 32-bit x86.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
