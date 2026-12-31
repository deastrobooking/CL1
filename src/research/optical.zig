//! Optical / analog readout identities.
//! Stage: research reference. A device backend is roadmap increment 8.
const std = @import("std");

/// Balanced detection of a real field against a nonzero real reference:
/// ((y+l)^2 - (y-l)^2) / (4 l) = y  (guide section 14).
pub fn balanced(field: f64, local: f64) f64 {
    const p = field + local;
    const m = field - local;
    return (p * p - m * m) / (4 * local);
}

test "balanced readout recovers sign" {
    try std.testing.expectEqual(@as(f64, -2), balanced(-2, 3));
    try std.testing.expectEqual(@as(f64, 0.5), balanced(0.5, -4));
}
