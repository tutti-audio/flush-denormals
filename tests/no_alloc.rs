//! The allocation gate: the binary installs `AllocDisabler`, so an allocation inside an
//! `assert_no_alloc` closure aborts.

use assert_no_alloc::AllocDisabler;
use flush_denormals::with_no_denormals;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

/// `with_no_denormals` neither allocates nor frees, and returns its
/// closure's value.
#[test]
fn with_no_denormals_is_allocation_free() {
    assert_no_alloc::assert_no_alloc(|| {
        for round in 0..1_000u32 {
            assert_eq!(with_no_denormals(|| round + 1), round + 1);
        }
    });
}
