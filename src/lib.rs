//! Stops very small numbers from slowing your audio code down.
//!
//! A sound that fades away, such as the echo of a note in a reverb, can suddenly cost far more CPU
//! just as it gets too quiet to hear. The program then misses its deadline and the sound crackles.
//!
//! The cause is *denormal* numbers (also called *subnormal*). They are the floating-point numbers
//! closer to zero than the smallest *normal* one, about `1.2e-38` for an `f32`
//! ([`f32::MIN_POSITIVE`]). They are stored in a special form, and some processors take tens of
//! cycles per operation on them. A value that is multiplied by less than one again and again, as an
//! echo is, ends up among them.
//!
//! [`with_no_denormals`] runs your code with the processor set to use zero instead. This is called
//! *flushing to zero*. Afterwards it puts the setting back.
//!
//! # Examples
//!
//! Wrap the work of an audio callback:
//!
//! ```
//! use flush_denormals::with_no_denormals;
//!
//! fn audio_callback(buffer: &mut [f32]) {
//!     with_no_denormals(|| {
//!         for sample in buffer.iter_mut() {
//!             *sample *= 0.5;
//!         }
//!     });
//! }
//! # audio_callback(&mut [1.0; 4]);
//! ```
//!
//! Half of the smallest normal number is a denormal. Inside the call it becomes zero:
//!
//! ```
//! use std::hint::black_box; // keeps the compiler from working the result out in advance
//! use flush_denormals::with_no_denormals;
//!
//! let tiny = black_box(f32::MIN_POSITIVE);
//! assert!((tiny / 2.0).is_subnormal());
//!
//! let flushed = with_no_denormals(|| black_box(black_box(tiny) / 2.0));
//! # #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
//! assert_eq!(flushed, 0.0); // on x86_64 and aarch64
//! ```
//!
//! # Platform-specific behavior
//!
//! * x86_64: sets the FTZ (flush to zero) and DAZ (denormals are zero) bits of the MXCSR register.
//! * aarch64: sets the FZ bit of the FPCR register. FZ16, for half precision, is not set.
//! * Every other architecture, wasm32 and 32-bit x86 included: the closure just runs.
//!
//! The crate is `no_std`.
//!
//! # Soundness
//!
//! Rust compiles float code on the assumption that denormals are kept, and this crate breaks that
//! assumption for the length of the call. Read [the rules you take on](with_no_denormals#soundness)
//! before you use it.
//!
//! # Safety
//!
//! The function is a safe `fn`. Inside it, the `unsafe` is the `asm!` that reads and writes the
//! processor's floating-point control register (MXCSR or FPCR) of the calling thread. It has no
//! safe spelling.

#![cfg_attr(not(test), no_std)]

use core::marker::PhantomData;

#[cfg_attr(target_arch = "x86_64", path = "x86_64.rs")]
#[cfg_attr(target_arch = "aarch64", path = "aarch64.rs")]
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    path = "other.rs"
)]
mod arch;

/// Runs `f` with denormals flushed to zero, and returns its result.
///
/// The processor's previous setting is put back when `f` returns, and also when it panics.
///
/// Calls can be nested: the inner call saves the outer one's setting and restores it. The call is
/// `#[inline]`. It costs one read and two writes of a processor register, with no allocation and no
/// system call.
///
/// The setting cannot outlive the call. `f` has no way to reach the value that restores it, so it
/// cannot be forgotten, dropped out of order or moved to another thread. If `f` writes MXCSR or
/// FPCR itself, that is undone on exit.
///
/// # Platform-specific behavior
///
/// On x86_64 it sets FTZ and DAZ in MXCSR, and on aarch64 FZ in FPCR. On any other architecture it
/// just calls `f`.
///
/// # Soundness
///
/// This function steps outside the floating-point environment Rust compiles
/// for. The rule:
///
/// - LLVM's LangRef, *Floating-Point Environment*: "Results assume the
///   round-to-nearest rounding mode, and subnormals are assumed to be
///   preserved. Running LLVM code in an environment where these assumptions
///   are not met typically leads to undefined behavior."
/// - `core::arch::x86_64::_mm_setcsr`, deprecated since 1.75: "modifying the
///   masking flags, rounding mode, or denormals-are-zero mode flags leads to
///   **immediate Undefined Behavior**: Rust assumes that these are always in
///   their default state and will optimize accordingly." Its sanctioned
///   alternative is to do the float work inside one `asm!` block and restore
///   MXCSR before that block ends. The Reference's inline-assembly rules say
///   nothing about MXCSR's control bits or FPCR either way (`preserves_flags`
///   covers only status and exception flags), so the rule is the two above.
///
/// `f` is ordinary Rust code that runs with FTZ/DAZ (or FZ) set, which is
/// what those texts call undefined behavior. The closure form does not change
/// that. It fixes one thing: the mode can no longer outlive the call, because
/// the restore is not something `f` or a caller can forget, skip or reorder.
/// The function is a safe `fn` by choice, not by proof: the deviation is
/// confined to float values, and the caller upholds the rest:
///
/// - **The deviation reaches only float values.** The mode changes what an
///   operation returns when an operand or result is subnormal (it becomes
///   ±0), and LLVM, assuming IEEE subnormals, may fold or rewrite such an
///   expression to the unflushed value. Either way the outcome is a float
///   that differs from another float near zero.
/// - **Nothing inside the call may make memory safety depend on an exact
///   float result.** A float-to-index cast must be clamped or bounded before
///   it indexes, and no `unsafe` code may index with an integer derived from
///   a float that may be near the subnormal range.
///
/// So do not rely on a bit-exact float result inside the closure: a value
/// near the subnormal range can differ between a folded and a computed
/// expression, between optimisation levels, and between targets. The call
/// only adds its bits to the thread's register, so it assumes the other
/// control bits (rounding mode, exception masks) are at their defaults,
/// which Rust requires anyway.
///
/// # Examples
///
/// The closure can return a value. Here it halves a buffer and returns the sum:
///
/// ```
/// use flush_denormals::with_no_denormals;
///
/// let mut buffer = [1.0_f32; 4];
/// let sum = with_no_denormals(|| {
///     for s in buffer.iter_mut() {
///         *s *= 0.5;
///     }
///     buffer.iter().sum::<f32>()
/// });
/// assert_eq!(sum, 2.0);
/// ```
#[inline]
pub fn with_no_denormals<R>(f: impl FnOnce() -> R) -> R {
    let _restore = Restore::set();
    f()
}

/// The FPU mode saved by [`Restore::set`], written back on drop. Private, so
/// `f` cannot reach it to forget or reorder it.
struct Restore {
    /// The register the architecture's module saved on entry.
    saved: arch::Saved,
    /// `!Send` and `!Sync`: the saved register belongs to the thread that
    /// built it, and dropping it on another would write it there.
    _thread: PhantomData<*const ()>,
}

impl Restore {
    /// Sets flush-to-zero and captures the previous FPU mode for the drop.
    #[inline]
    fn set() -> Self {
        Self {
            saved: arch::set(),
            _thread: PhantomData,
        }
    }
}

impl Drop for Restore {
    #[inline]
    fn drop(&mut self) {
        // `Restore` is `!Send`, so this runs on the thread `set` read from.
        arch::restore(&self.saved);
    }
}

#[cfg(test)]
mod tests;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
