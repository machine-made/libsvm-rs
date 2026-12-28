// SPDX-License-Identifier: BSD-3-Clause
//! LRU kernel cache matching the original LIBSVM.
//!
//! The cache stores rows of the kernel matrix Q as `Qfloat` (`f32`) slices.
//! When memory is exhausted, the least-recently-used row is evicted.
//!
//! The C++ original uses a doubly-linked circular list with raw pointers.
//! This Rust version uses an index-based circular doubly-linked list for
//! O(1) LRU operations, avoiding unsafe code while matching the semantics.

/// Element type for cached kernel matrix rows. Matches LIBSVM's `Qfloat = float`.
pub type Qfloat = f32;

/// Sentinel index representing "no link" in the LRU list.
const NONE: usize = usize::MAX;

/// Per-row LRU node: stores prev/next indices for a circular doubly-linked list.
struct LruNode {
    prev: usize,
    next: usize,
}

/// LRU cache for kernel matrix rows.
///
/// Each of the `l` data items may have a cached row of length up to `l`.
/// The cache tracks how much memory (in Qfloat units) is in use and evicts
/// LRU entries when the budget is exceeded.
///
/// The LRU list is a circular doubly-linked list using array indices.
/// Index `l` is the sentinel head node. All operations (insert, remove,
/// evict) are O(1).
///
/// # Example
///
/// ```
/// use libsvm_rs::cache::Cache;
/// let mut cache = Cache::new(2, 1024);
/// let (row, start) = cache.get_data(0, 2);
/// assert_eq!(start, 0);
/// row.fill(1.0);
/// let (row, start) = cache.get_data(0, 2);
/// assert_eq!(start, 2);
/// assert!(row.iter().all(|value| value.to_bits() == 1.0_f32.to_bits()));
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
pub struct Cache {
    /// Number of data items (rows in the Q matrix).
    l: usize,
    /// Whole budget in Qfloat units.
    size: usize,
    /// Allocated length of all rows in Qfloat units. A row longer than the budget can exceed it.
    used: usize,
    /// Per-row cached data. `None` means not cached.
    data: Vec<Option<Vec<Qfloat>>>,
    /// Per-row cached length (how many elements are valid).
    len: Vec<usize>,
    /// LRU doubly-linked list nodes. Index `l` is the sentinel head.
    /// Nodes with `prev == NONE` are not in the LRU list.
    nodes: Vec<LruNode>,
}

impl std::fmt::Debug for Cache {
    /// Show the sizes only, because the rows can take as much memory as the budget allows.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cache")
            .field("l", &self.l)
            .field("size", &self.size)
            .field("used", &self.used)
            .finish_non_exhaustive()
    }
}

impl Cache {
    /// Create a new cache for `l` data items with `size_bytes` of memory.
    ///
    /// # Example
    ///
    /// ```
    /// use libsvm_rs::cache::Cache;
    /// let mut cache = Cache::new(2, 1024);
    /// let (row, start) = cache.get_data(0, 2);
    /// assert_eq!(start, 0);
    /// row.fill(1.0);
    /// let (row, start) = cache.get_data(0, 2);
    /// assert_eq!(start, 2);
    /// assert!(row.iter().all(|value| value.to_bits() == 1.0_f32.to_bits()));
    /// Ok::<(), libsvm_rs::SvmError>(())
    /// ```
    #[must_use]
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "the element size is constant and not zero, so a byte count divided by it stays in range"
    )]
    #[expect(
        clippy::integer_division,
        reason = "the element size is constant and not zero, so division converts bytes to element counts"
    )]
    pub fn new(l: usize, size_bytes: usize) -> Self {
        let qfloat_bytes = std::mem::size_of::<Qfloat>();
        let node_bytes = std::mem::size_of::<LruNode>();
        let mut size = size_bytes / qfloat_bytes;
        // A huge row count saturates the header. The budget is a cap.
        let header_size = l.saturating_mul(node_bytes) / qfloat_bytes;
        // The cache must hold at least two columns.
        let floor = l.saturating_mul(2).saturating_add(header_size);
        size = size.max(floor).saturating_sub(header_size);

        // Create l+1 nodes: 0..l for data rows, l for sentinel head
        let mut nodes: Vec<LruNode> = (0..l)
            .map(|_| LruNode {
                prev: NONE,
                next: NONE,
            })
            .collect();
        // Sentinel head points to itself (empty list)
        nodes.push(LruNode { prev: l, next: l });

        Cache {
            l,
            size,
            used: 0,
            data: (0..l).map(|_| None).collect(),
            len: vec![0; l],
            nodes,
        }
    }

    /// Remove node `i` from the LRU list. O(1).
    #[inline]
    #[expect(
        clippy::indexing_slicing,
        reason = "the caller removes a listed node, so both links are node indices"
    )]
    fn lru_delete(&mut self, i: usize) {
        let prev = self.nodes[i].prev;
        let next = self.nodes[i].next;
        self.nodes[prev].next = next;
        self.nodes[next].prev = prev;
        self.nodes[i].prev = NONE;
        self.nodes[i].next = NONE;
    }

    /// Insert node `i` at the back of the LRU list (most recently used). O(1).
    #[inline]
    #[expect(
        clippy::indexing_slicing,
        reason = "the sentinel is the last node and the caller inserts a data index"
    )]
    fn lru_insert(&mut self, i: usize) {
        let head = self.l;
        let tail = self.nodes[head].prev;
        self.nodes[i].next = head;
        self.nodes[i].prev = tail;
        self.nodes[tail].next = i;
        self.nodes[head].prev = i;
    }

    /// Check if node `i` is in the LRU list.
    #[inline]
    fn in_lru(&self, i: usize) -> bool {
        self.nodes.get(i).is_some_and(|node| node.prev != NONE)
    }

    /// Return the part of the budget that no row uses.
    #[inline]
    fn free(&self) -> usize {
        self.size.saturating_sub(self.used)
    }

    /// Free row `i` and its whole length in the budget, with a tail that was never filled.
    #[expect(
        clippy::indexing_slicing,
        reason = "the caller passes a listed node, which is a row index"
    )]
    fn drop_row(&mut self, i: usize) {
        let allocated = self.data[i].take().map_or(0, |row| row.len());
        self.used = self.used.saturating_sub(allocated);
        self.len[i] = 0;
    }

    /// Request data for row `index` of length `request_len`.
    ///
    /// Returns `(data, start)` where `data` is the cached row slice and
    /// `start` is the position from which data needs to be filled.
    /// If `start >= request_len`, the entire row was already cached.
    ///
    /// The caller must fill `data[start..request_len]` with kernel values.
    ///
    /// # Panics
    ///
    /// The call panics when `index` is outside the row count.
    ///
    /// # Example
    ///
    /// ```
    /// use libsvm_rs::cache::Cache;
    /// let mut cache = Cache::new(2, 1024);
    /// let (row, start) = cache.get_data(0, 2);
    /// assert_eq!(start, 0);
    /// row.fill(1.0);
    /// let (row, start) = cache.get_data(0, 2);
    /// assert_eq!(start, 2);
    /// assert!(row.iter().all(|value| value.to_bits() == 1.0_f32.to_bits()));
    /// Ok::<(), libsvm_rs::SvmError>(())
    /// ```
    #[expect(
        clippy::indexing_slicing,
        reason = "the caller passes a row index inside the row count, and listed nodes use the same range"
    )]
    pub fn get_data(&mut self, index: usize, request_len: usize) -> (&mut [Qfloat], usize) {
        let old_len = self.len[index];

        // Remove from LRU if present (will re-insert at tail)
        if self.in_lru(index) {
            self.lru_delete(index);
        }

        let more = request_len.saturating_sub(old_len);

        if more > 0 {
            // A fill that did not finish leaves a tail that counts as used. Free it first.
            if let Some(row) = self.data[index].as_mut() {
                self.used = self.used.saturating_sub(row.len().saturating_sub(old_len));
                row.truncate(old_len);
                row.shrink_to_fit();
            }

            // Evict LRU entries until we have enough space.
            let head = self.l;
            while self.free() < more {
                let victim = self.nodes[head].next;
                if victim == head {
                    break; // list empty
                }
                self.lru_delete(victim);
                self.drop_row(victim);
            }

            // Allocate or extend
            let row = self.data[index].get_or_insert_with(Vec::new);
            // `resize` alone may reserve more than it needs, which the limit would not count.
            row.reserve_exact(request_len.saturating_sub(row.len()));
            row.resize(request_len, 0.0);
            self.used = self.used.saturating_add(more);
            self.len[index] = request_len;
        }

        // Insert at back of LRU (most recently used)
        self.lru_insert(index);

        let data = self.data[index].get_or_insert_with(Vec::new);
        (data.as_mut_slice(), old_len)
    }

    /// Return the first `len` entries of row `index`, after `fill` has computed the missing ones.
    ///
    /// `fill` gets the missing part and the position where it begins. The new entries count as
    /// cached only when `fill` returns, so a panic that the caller catches leaves no unfilled
    /// entry behind. That part stays allocated and counts as used until the next call that needs
    /// it, or until the row is dropped.
    ///
    /// # Panics
    ///
    /// The call panics when `index` is outside the row count, or when `fill` panics.
    #[inline]
    #[expect(
        clippy::indexing_slicing,
        reason = "`get_data` checks the index first and grows the row to the requested length"
    )]
    pub(crate) fn get_filled(
        &mut self,
        index: usize,
        len: usize,
        fill: impl FnOnce(&mut [Qfloat], usize),
    ) -> &[Qfloat] {
        let start = self.get_data(index, len).1;
        let row = self.data[index].get_or_insert_with(Vec::new);
        if start < len {
            self.len[index] = start;
            fill(&mut row[start..len], start);
            self.len[index] = len;
        }
        &row[..len]
    }

    /// Swap indices `i` and `j` in the cache.
    ///
    /// Used by the solver when rearranging the working set.
    ///
    /// # Panics
    ///
    /// The call panics when `i` or `j` is outside the row count.
    ///
    /// # Example
    ///
    /// ```
    /// use libsvm_rs::cache::Cache;
    /// let mut cache = Cache::new(2, 1024);
    /// cache.get_data(0, 2).0.fill(1.0);
    /// cache.get_data(1, 2).0.fill(2.0);
    /// cache.swap_index(0, 1);
    /// assert!(cache.get_data(0, 2).0.iter().all(|value| value.to_bits() == 2.0_f32.to_bits()));
    /// Ok::<(), libsvm_rs::SvmError>(())
    /// ```
    #[expect(
        clippy::indexing_slicing,
        reason = "the caller passes row indices inside the row count, and listed nodes use the same range"
    )]
    pub fn swap_index(&mut self, i: usize, j: usize) {
        // Check both indices before the equal-index return.
        // A bad index panics before the list changes.
        let _ = (&self.data[i], &self.data[j]);

        if i == j {
            return;
        }

        let i_in = self.in_lru(i);
        let j_in = self.in_lru(j);

        if i_in {
            self.lru_delete(i);
        }
        if j_in {
            self.lru_delete(j);
        }

        // Swap data and lengths
        self.data.swap(i, j);
        self.len.swap(i, j);

        // Re-insert with swapped identities
        if i_in {
            self.lru_insert(j);
        }
        if j_in {
            self.lru_insert(i);
        }

        // Column swap: iterate over all cached rows and swap columns i,j.
        // If a row covers the lower index but not the higher, evict it
        // (matching the C++ "give up" behavior).
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        let head = self.l;
        let mut h = self.nodes[head].next;
        while h != head {
            let next = self.nodes[h].next;
            let row_len = self.len[h];
            if row_len > lo {
                if row_len > hi {
                    // A missing row is a broken cache. The empty slice panics in `swap`.
                    if let Some(row) = self.data[h].as_mut() {
                        row.swap(lo, hi);
                    } else {
                        let absent: &mut [Qfloat] = &mut [];
                        absent.swap(lo, hi);
                    }
                } else {
                    // Row covers lo but not hi — evict ("give up")
                    self.lru_delete(h);
                    self.drop_row(h);
                }
            }
            h = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(row: &mut [Qfloat], index: usize, value: Qfloat) {
        let row_len = row.len();
        assert!(
            index < row_len,
            "index {index} is outside a row of length {row_len}"
        );
        if let Some(slot) = row.get_mut(index) {
            *slot = value;
        }
    }

    fn value(row: &[Qfloat], index: usize) -> Option<Qfloat> {
        row.get(index).copied()
    }

    #[test]
    fn only_a_finished_fill_counts_as_cached() {
        let mut cache = Cache::new(2, 1024);
        // The comparisons are exact, with a tolerance of zero: the cache stores these values and
        // never computes with them.
        let row = cache.get_filled(0, 2, |part, _| part.fill(1.0));
        assert_eq!(row, [1.0, 1.0]);

        let call = std::panic::AssertUnwindSafe(|| {
            cache.get_filled(0, 4, |_, _| std::panic::resume_unwind(Box::new(())));
        });
        assert!(std::panic::catch_unwind(call).is_err());

        let row = cache.get_filled(0, 4, |part, start| {
            assert_eq!((part.len(), start), (2, 2));
            part.fill(2.0);
        });
        assert_eq!(row, [1.0, 1.0, 2.0, 2.0]);
        let row = cache.get_filled(0, 4, |_, _| unreachable!());
        assert_eq!(row, [1.0, 1.0, 2.0, 2.0]);
    }

    /// Ask for a row, and catch a panic while it is filled.
    fn fail(cache: &mut Cache, index: usize, len: usize) {
        let call = std::panic::AssertUnwindSafe(|| {
            cache.get_filled(index, len, |_, _| std::panic::resume_unwind(Box::new(())));
        });
        assert!(std::panic::catch_unwind(call).is_err());
    }

    #[test]
    fn used_follows_the_allocated_length_after_an_unfinished_fill() {
        // A retry counts the row once, so both columns still fit.
        let mut cache = Cache::new(4, 0);
        assert_eq!(cache.size, 8);
        fail(&mut cache, 0, 5);
        assert_eq!(cache.used, 5);
        cache.get_filled(0, 4, |part, _| part.fill(1.0));
        assert_eq!(cache.used, 4);
        cache.get_filled(1, 4, |part, _| part.fill(1.0));
        assert_eq!(cache.used, 8);
        cache.get_filled(0, 4, |_, _| unreachable!());

        // A dropped row frees its unfilled tail too.
        let mut cache = Cache::new(4, 0);
        cache.get_filled(0, 2, |part, _| part.fill(1.0));
        fail(&mut cache, 0, 4);
        cache.swap_index(1, 3);
        assert_eq!(cache.used, 0);
    }

    #[test]
    fn a_shorter_request_keeps_the_whole_row() {
        // No tolerance: the cache stores these values and never computes with them.
        let mut cache = Cache::new(2, 1024);
        cache.get_filled(0, 5, |part, _| part.fill(1.0));
        assert_eq!(cache.get_filled(0, 3, |_, _| unreachable!()).len(), 3);
        assert_eq!(cache.used, 5);
        assert_eq!(cache.get_filled(0, 5, |_, _| unreachable!()), [1.0; 5]);
    }

    #[test]
    fn a_growing_row_reserves_no_spare_room() {
        let mut cache = Cache::new(1, 1024);
        for len in [100, 101, 150] {
            cache.get_data(0, len);
            let row = cache.data.first().and_then(Option::as_ref);
            assert_eq!(row.map(Vec::capacity), Some(len));
        }
        // A shorter retry after an unfinished fill gives the rest of the room back.
        fail(&mut cache, 0, 200);
        cache.get_filled(0, 160, |part, _| part.fill(1.0));
        let row = cache.data.first().and_then(Option::as_ref);
        assert_eq!(row.map(Vec::capacity), Some(160));
        assert_eq!(cache.used, 160);
    }

    #[test]
    fn a_row_longer_than_the_budget_does_not_enlarge_it() {
        // Once with a retry of the same row, and once with a request that evicts the long row.
        for index in [0, 1] {
            let mut cache = Cache::new(4, 0);
            fail(&mut cache, 0, 100);
            assert_eq!(cache.used, 100);
            for i in index..4 {
                assert_eq!(cache.get_data(i, 4).1, 0);
            }
            // The budget has room for two of these rows.
            assert_eq!(cache.used, 8);
        }
    }

    #[test]
    fn debug_output_leaves_out_the_rows() {
        let mut cache = Cache::new(3, 100);
        let (data, _) = cache.get_data(0, 3);
        set(data, 0, 1.0);
        let text = format!("{cache:?}");
        assert_eq!(
            text,
            format!("Cache {{ l: 3, size: {}, used: 3, .. }}", cache.size)
        );
    }

    #[test]
    fn basic_get_and_fill() {
        let mut cache = Cache::new(3, 100);
        let (data, start) = cache.get_data(0, 3);
        assert_eq!(start, 0);
        assert_eq!(data.len(), 3);
        set(data, 0, 1.0);
        set(data, 1, 2.0);
        set(data, 2, 3.0);

        // Second access should return start=3 (fully cached)
        let (data, start) = cache.get_data(0, 3);
        assert_eq!(start, 3);
        assert_eq!(value(data, 0), Some(1.0));
        assert_eq!(value(data, 1), Some(2.0));
        assert_eq!(value(data, 2), Some(3.0));
    }

    #[test]
    fn extend_cached_row() {
        let mut cache = Cache::new(3, 1000);
        let (data, start) = cache.get_data(0, 2);
        assert_eq!(start, 0);
        set(data, 0, 10.0);
        set(data, 1, 20.0);

        let (data, start) = cache.get_data(0, 3);
        assert_eq!(start, 2);
        assert_eq!(value(data, 0), Some(10.0));
        assert_eq!(value(data, 1), Some(20.0));
        set(data, 2, 30.0);
    }

    #[test]
    fn lru_eviction() {
        let l: usize = 10;
        let bytes = l
            .saturating_mul(2)
            .saturating_add(l.saturating_mul(3))
            .saturating_mul(std::mem::size_of::<Qfloat>());
        let mut cache = Cache::new(l, bytes);

        let (data, start) = cache.get_data(0, l);
        assert_eq!(start, 0);
        set(data, 0, 1.0);

        let (data, start) = cache.get_data(1, l);
        assert_eq!(start, 0);
        set(data, 0, 3.0);

        // Should evict row 0 (LRU)
        let (data, start) = cache.get_data(2, l);
        assert_eq!(start, 0);
        set(data, 0, 5.0);

        // Row 0 evicted
        let (_, start) = cache.get_data(0, l);
        assert_eq!(start, 0);
    }

    #[test]
    fn lru_order_respects_access() {
        // Verify that re-accessing a row moves it to MRU position.
        // l=5, row_len=5: min cache = 2*5=10 Qfloats. Budget = 3 rows = 15.
        let l: usize = 5;
        let row_len = l;
        let header = l
            .saturating_mul(std::mem::size_of::<LruNode>())
            .checked_div(std::mem::size_of::<Qfloat>())
            .unwrap_or(0);
        let budget = row_len.saturating_mul(3).saturating_add(header);
        let bytes = budget.saturating_mul(std::mem::size_of::<Qfloat>());
        let mut cache = Cache::new(l, bytes);

        // Fill rows 0, 1, 2. LRU order: 0(oldest), 1, 2(newest)
        let (d, _) = cache.get_data(0, row_len);
        set(d, 0, 10.0);
        let (d, _) = cache.get_data(1, row_len);
        set(d, 0, 20.0);
        let (d, _) = cache.get_data(2, row_len);
        set(d, 0, 30.0);

        // Touch row 0 → LRU order: 1(oldest), 2, 0(newest)
        let (d, start) = cache.get_data(0, row_len);
        assert_eq!(start, row_len); // already cached, no fill needed
        assert_eq!(value(d, 0), Some(10.0));

        // Insert row 3 → must evict. Row 1 is LRU, so it gets evicted.
        // LRU order: 2, 0, 3(newest)
        let (d, start) = cache.get_data(3, row_len);
        assert_eq!(start, 0); // new row, needs fill
        set(d, 0, 40.0);

        // Row 1 was evicted
        assert!(cache.data.get(1).is_some_and(Option::is_none));
        // Row 0 and 2 are still cached
        assert!(cache.data.first().is_some_and(Option::is_some));
        assert!(cache.data.get(2).is_some_and(Option::is_some));
    }

    #[test]
    fn swap_index_row_swap() {
        // Test that rows are swapped correctly.
        // Use full-length rows to avoid column-swap eviction.
        let mut cache = Cache::new(3, 1000);
        let (data, _) = cache.get_data(0, 3);
        set(data, 0, 10.0);
        set(data, 1, 20.0);
        set(data, 2, 30.0);

        cache.swap_index(0, 2);

        // Row data moved from position 0 to position 2; columns 0,2 also swapped
        let (data, start) = cache.get_data(2, 3);
        assert_eq!(start, 3); // fully cached
        assert_eq!(value(data, 0), Some(30.0)); // was data[2], swapped to col 0
        assert_eq!(value(data, 1), Some(20.0));
        assert_eq!(value(data, 2), Some(10.0)); // was data[0], swapped to col 2

        // Position 0 was empty (row 2 had no data), needs fill
        let (_, start) = cache.get_data(0, 3);
        assert_eq!(start, 0);
    }

    #[test]
    fn swap_index_swaps_columns_in_other_rows() {
        // 4 items, generous cache so nothing is evicted by budget
        let mut cache = Cache::new(4, 10000);

        // Fill row 0 with [1, 2, 3, 4] (covers all 4 columns)
        let (data, _) = cache.get_data(0, 4);
        set(data, 0, 1.0);
        set(data, 1, 2.0);
        set(data, 2, 3.0);
        set(data, 3, 4.0);

        // Fill row 1 with [10, 20, 30, 40]
        let (data, _) = cache.get_data(1, 4);
        set(data, 0, 10.0);
        set(data, 1, 20.0);
        set(data, 2, 30.0);
        set(data, 3, 40.0);

        // Swap indices 1 and 3
        cache.swap_index(1, 3);

        // Row 0 (now at index 0, not swapped) should have columns 1,3 swapped
        let (data, start) = cache.get_data(0, 4);
        assert_eq!(start, 4); // still cached
        assert_eq!(value(data, 0), Some(1.0));
        assert_eq!(value(data, 1), Some(4.0)); // was data[3]
        assert_eq!(value(data, 2), Some(3.0));
        assert_eq!(value(data, 3), Some(2.0)); // was data[1]

        // Row 1 was swapped to position 3, row 3 was swapped to position 1
        // Row at position 3 (formerly row 1) should have columns 1,3 swapped
        let (data, start) = cache.get_data(3, 4);
        assert_eq!(start, 4); // still cached
        assert_eq!(value(data, 0), Some(10.0));
        assert_eq!(value(data, 1), Some(40.0)); // was data[3]
        assert_eq!(value(data, 2), Some(30.0));
        assert_eq!(value(data, 3), Some(20.0)); // was data[1]
    }

    #[test]
    fn swap_index_evicts_partial_rows() {
        // 4 items
        let mut cache = Cache::new(4, 10000);

        // Fill row 0 with full length 4
        let (data, _) = cache.get_data(0, 4);
        set(data, 0, 1.0);
        set(data, 1, 2.0);
        set(data, 2, 3.0);
        set(data, 3, 4.0);

        // Fill row 1 with length 2 only (covers columns 0,1 but NOT 2,3)
        let (data, _) = cache.get_data(1, 2);
        set(data, 0, 10.0);
        set(data, 1, 20.0);

        // Swap indices 1 and 3: row 1 covers col 1 but NOT col 3 → evict
        cache.swap_index(1, 3);

        // Row 0 has full coverage, columns swapped
        let (data, start) = cache.get_data(0, 4);
        assert_eq!(start, 4);
        assert_eq!(value(data, 1), Some(4.0));
        assert_eq!(value(data, 3), Some(2.0));

        // Row at position 1 (formerly row 3, which was empty) should need fill
        let (_, start) = cache.get_data(1, 2);
        assert_eq!(start, 0);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::{Cache, LruNode, NONE, Qfloat};

    // Arbitrary row counts cannot be allocated in a bounded proof.
    // Keep this expression identical to Cache::new and check it against wider arithmetic.
    #[kani::proof]
    #[kani::unwind(8)]
    fn prove_element_budget_saturates() {
        let l: usize = kani::any();
        let size_bytes: usize = kani::any();
        let qfloat_bytes = std::mem::size_of::<Qfloat>();
        let node_bytes = std::mem::size_of::<LruNode>();
        let header_size = l.saturating_mul(node_bytes) / qfloat_bytes;
        let floor = l.saturating_mul(2).saturating_add(header_size);
        let size = (size_bytes / qfloat_bytes)
            .max(floor)
            .saturating_sub(header_size);

        let cap = usize::MAX as u128;
        let wide_header = ((l as u128) * (node_bytes as u128)).min(cap) / (qfloat_bytes as u128);
        let wide_floor = ((l as u128) * 2 + wide_header).min(cap);
        let wide_budget =
            ((size_bytes as u128) / (qfloat_bytes as u128)).max(wide_floor) - wide_header;
        assert_eq!(size as u128, wide_budget);
        assert!(size.checked_add(header_size).is_some());

        // Link the arithmetic proof to the constructor for small allocations.
        let small_l: usize = kani::any();
        kani::assume(small_l <= 3);
        let cache = Cache::new(small_l, size_bytes);
        let small_header = small_l * node_bytes / qfloat_bytes;
        assert_eq!(
            cache.size,
            (size_bytes / qfloat_bytes).max(small_l * 2 + small_header) - small_header
        );
    }

    // Three rows and the sentinel node at index 3. Fixed sizes and bounded loops
    // keep the proof small: symbolic row counts and iterator chains over the node
    // vector did not finish within five minutes.
    fn assert_circular(cache: &Cache) {
        for i in 0..=3 {
            let node = &cache.nodes[i];
            if node.prev == NONE {
                assert_eq!(node.next, NONE);
            } else {
                assert!(node.prev <= 3 && node.next <= 3);
                assert_eq!(cache.nodes[node.prev].next, i);
                assert_eq!(cache.nodes[node.next].prev, i);
            }
        }
        // The walk from the sentinel returns to it within four steps.
        let mut cursor = cache.nodes[3].next;
        for _ in 0..4 {
            if cursor == 3 {
                break;
            }
            assert!(cursor < 3);
            cursor = cache.nodes[cursor].next;
        }
        assert_eq!(cursor, 3);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn prove_lru_insert_delete_is_circular() {
        let index: usize = kani::any();
        let in0: bool = kani::any();
        let in1: bool = kani::any();
        let in2: bool = kani::any();
        kani::assume(index < 3);
        let mut cache = Cache::new(3, 0);
        if in0 && index != 0 {
            cache.lru_insert(0);
        }
        if in1 && index != 1 {
            cache.lru_insert(1);
        }
        if in2 && index != 2 {
            cache.lru_insert(2);
        }
        assert_circular(&cache);
        cache.lru_insert(index);
        assert_circular(&cache);
        cache.lru_delete(index);
        assert_circular(&cache);
        assert!(!cache.in_lru(index));
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn prove_get_data_covers_request() {
        // The row count and the request length are fixed (2 and 3): symbolic
        // sizes through vec! and Vec::resize did not finish within five minutes.
        // The two rows are symbolic, so the proof covers growth from empty,
        // reuse of the same row and eviction.
        let l = 2;
        let first: usize = kani::any();
        let second: usize = kani::any();
        kani::assume(first < l && second < l);
        let mut cache = Cache::new(l, 0);
        assert!(cache.get_data(first, 3).0.len() >= 3);
        assert!(cache.get_data(second, 3).0.len() >= 3);
    }
}
