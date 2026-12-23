// SPDX-License-Identifier: BSD-3-Clause
pub(crate) fn xorshift64star(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "A test helper maps a 64-bit counter onto a slice index"
)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "The sum of the index and one stays inside the chunk count"
)]
pub(crate) fn shuffle_flag_chunks<T>(chunks: &mut [Vec<T>], state: &mut u64) {
    let len = chunks.len();
    if len <= 1 {
        return;
    }
    for i in (1..len).rev() {
        let j = (xorshift64star(state) as usize) % (i + 1);
        chunks.swap(i, j);
    }
}
