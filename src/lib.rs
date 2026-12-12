#![doc = include_str!("../README.md")]
//!
//! # Safety
//!
//! The `unsafe` is the FPU control register's `asm!`, which has no safe spelling: it
//! saves, sets and restores MXCSR or FPCR on the calling thread, one module per
//! architecture. The function stays a safe `fn`; its `# Soundness` section says what
//! it does and does not guarantee.
#![cfg_attr(not(test), no_std)]

use core::marker::PhantomData;

#[cfg_attr(target_arch = "x86_64", path = "x86_64.rs")]
#[cfg_attr(target_arch = "aarch64", path = "aarch64.rs")]
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    path = "other.rs"
)]
mod arch;

/// Runs `f` with denormals flushed to zero and returns its result. The FPU
/// mode in force before the call is restored when `f` returns and when it
/// unwinds.
///
/// On x86_64 it sets FTZ and DAZ in MXCSR; on aarch64, FZ in FPCR. Calls
/// nest: the inner call saves the outer's mode and restores it. On any other
/// architecture it just calls `f`. It is `#[inline]` and costs two register
/// reads and two writes, with no allocation and no syscall.
///
/// The mode is restored by a scope-bound value `f` cannot reach, so it cannot
/// be forgotten, dropped out of order, or moved to another thread. Code in
/// `f` that itself writes MXCSR or FPCR is undone on exit.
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
