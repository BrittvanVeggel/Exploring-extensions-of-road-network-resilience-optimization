import numpy as np
import pandas as pd
from numba import njit
from collections import defaultdict


# ==========================
# Naive baseline + sanity tests
# ==========================

def naive_supersets(coverage: pd.Series, later_equal_dominates: bool = True) -> pd.Series:
    """
    Slow O(n^2) baseline for small datasets or testing.

    Returns a Series of lists, where each entry contains the *original* indices
    of the sets that are a strict superset of (or equal-and-later than) that row.
    """
    idx = list(coverage.index)
    sets_py = [set(s) for s in coverage]
    result = [[] for _ in range(len(sets_py))]

    for i, a in enumerate(sets_py):
        for j, b in enumerate(sets_py):
            if i == j:
                continue
            if a.issubset(b):
                if a != b:
                    result[i].append(idx[j])
                elif later_equal_dominates and j > i:
                    result[i].append(idx[j])

    return pd.Series(result, index=coverage.index)


# ==========================
# Portable baseline (postings list)
# ==========================

def find_supersets(sets: pd.Series, *, later_equal_dominates: bool = True) -> pd.Series:
    """
    For each set A, return the original index labels of every set B with A ⊆ B.

    Parameters
    ----------
    sets : pd.Series
        Series of sets or iterables (converted to set once).
    later_equal_dominates : bool, default True
        If True, identical sets are treated as supersets of earlier duplicates
        (i.e. the last occurrence dominates all earlier ones).

    Returns
    -------
    pd.Series of list
        Each entry is the list of *index labels* of supersets of that row.
        Empty list means the set is not dominated by anything.
    """
    if not isinstance(sets, pd.Series):
        raise TypeError('`sets` must be a pandas Series.')

    idx = list(sets.index)
    set_list = [s if isinstance(s, set) else set(s) for s in sets.to_list()]
    n = len(set_list)
    if n == 0:
        return pd.Series([], dtype=object, index=sets.index)

    lengths = [len(s) for s in set_list]
    result: list[list] = [[] for _ in range(n)]

    # Handle equal-set duplicates: for each frozenset, collect all positions
    if later_equal_dominates:
        fs_positions: dict[frozenset, list[int]] = defaultdict(list)
        for i, s in enumerate(set_list):
            fs_positions[frozenset(s)].append(i)
        for positions in fs_positions.values():
            last = positions[-1]
            for i in positions[:-1]:          # every earlier duplicate
                result[i].append(idx[last])   # dominated by the last

    postings: dict = defaultdict(list)
    for i, s in enumerate(set_list):
        for el in s:
            postings[el].append(i)

    max_len = max(lengths) if lengths else 0
    already_added: set  # reused per-row to avoid duplicate superset entries

    for i, a in enumerate(set_list):
        la = lengths[i]
        if la == max_len and not a:
            continue
        if not a:
            # Empty set: every non-empty set is a superset
            for j, b in enumerate(set_list):
                if j != i and b:
                    result[i].append(idx[j])
            continue

        already_added = set(result[i])  # labels already added (equal-dup pass)
        rare_el = min(a, key=lambda e: len(postings.get(e, ())))
        for j in postings.get(rare_el, ()):
            if j == i or lengths[j] <= la:
                continue
            if idx[j] in already_added:
                continue
            if a.issubset(set_list[j]):
                result[i].append(idx[j])
                already_added.add(idx[j])

    return pd.Series(result, index=sets.index)


# ==========================
# High-performance bitmask path
# ==========================

def _validate_integer_sets(
    coverage: pd.Series,
    mode: str = 'off',
    sample_sets: int = 256,
    sample_elems_per_set: int = 64,
) -> None:
    if mode == 'off' or len(coverage) == 0:
        return
    if mode == 'sample':
        checked_sets = 0
        for s in coverage:
            k = 0
            for el in s:
                if not isinstance(el, (int, np.integer)):
                    raise TypeError('All elements must be integers (sampled check).')
                k += 1
                if k >= sample_elems_per_set:
                    break
            checked_sets += 1
            if checked_sets >= sample_sets:
                break
        return
    for s in coverage:
        for el in s:
            if not isinstance(el, (int, np.integer)):
                raise TypeError('All elements must be integers (full check).')


def _build_csr(coverage: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    n = len(coverage)
    lengths64 = np.fromiter((len(s) for s in coverage), dtype=np.int64, count=n)
    lengths = lengths64.astype(np.int32, copy=False)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths64, out=offsets[1:])
    return lengths, offsets


@njit(cache=True)
def _encode_bitmasks_from_csr(values: np.ndarray, offsets: np.ndarray, n_words: int):
    n_sets = offsets.size - 1
    bitmasks = np.zeros((n_sets, n_words), dtype=np.uint64)
    sigs = np.zeros(n_sets, dtype=np.uint64)
    lengths = np.zeros(n_sets, dtype=np.int32)
    mins = np.full(n_sets, np.int32(2**31 - 1), dtype=np.int32)

    for i in range(n_sets):
        lo = offsets[i]
        hi = offsets[i + 1]
        li = hi - lo
        lengths[i] = li
        if li == 0:
            continue
        mmin = np.int32(2**31 - 1)
        for p in range(lo, hi):
            el = values[p]
            w = el >> 6
            off = el & 63
            b = np.uint64(1) << off
            bitmasks[i, w] |= b
            sigs[i] |= b
            if el < mmin:
                mmin = el
        mins[i] = mmin

    return bitmasks, sigs, lengths, mins


@njit(cache=True)
def _scan_all_supersets(
    bitmasks: np.ndarray,
    sigs: np.ndarray,
    lengths: np.ndarray,
    mins: np.ndarray,
    order: np.ndarray,       # stable-by-length permutation (shortest first)
    batch_size: int,
    later_equal_dominates: bool,
    out_indices: np.ndarray, # pre-allocated flat output buffer (int64), size n*n worst-case
    out_offsets: np.ndarray, # size n+1, counts how many supersets each row has
) -> None:
    """
    For each set i (in sorted order), find every j > i (in sorted order) such
    that set_i ⊆ set_j.  Writes matches into a CSR-style pair of arrays.

    Because we work in the *sorted* frame (order[i] = original index), the
    caller must map back to original positions afterwards.

    out_offsets[i+1] will hold the number of supersets found for sorted row i.
    out_indices[out_offsets[i]:out_offsets[i+1]] will hold those sorted-frame
    superset positions.
    """
    n = lengths.shape[0]
    bm = bitmasks[order]
    sg = sigs[order]
    ln = lengths[order]
    mn = mins[order]

    nb = (n + batch_size - 1) // batch_size
    batch_sig_or = np.zeros(nb, dtype=np.uint64)
    batch_min = np.full(nb, np.int32(2**31 - 1), dtype=np.int32)
    for b in range(nb):
        lo = b * batch_size
        hi = min(lo + batch_size, n)
        s_or = np.uint64(0)
        mm = np.int32(2**31 - 1)
        for j in range(lo, hi):
            s_or |= sg[j]
            if mn[j] < mm:
                mm = mn[j]
        batch_sig_or[b] = s_or
        batch_min[b] = mm

    # out_offsets[0] = 0 already (caller zeros the array)
    write_ptr = np.int64(0)

    for i in range(n):
        out_offsets[i] = write_ptr
        sig_i = sg[i]
        min_i = mn[i]
        mask_i = bm[i]

        first_b = (i + 1) // batch_size
        for b in range(first_b, nb):
            blo = max(i + 1, b * batch_size)
            bhi = min((b + 1) * batch_size, n)

            if (sig_i & ~batch_sig_or[b]) != np.uint64(0):
                continue
            if batch_min[b] > min_i:
                continue

            for j in range(blo, bhi):
                if mn[j] > min_i:
                    continue
                if (sig_i & ~sg[j]) != np.uint64(0):
                    continue

                equal_masks = True
                ok_subset = True
                for w in range(mask_i.shape[0]):
                    a = mask_i[w]
                    bb = bm[j, w]
                    if (a & ~bb) != np.uint64(0):
                        ok_subset = False
                        break
                    if a != bb:
                        equal_masks = False

                if not ok_subset:
                    continue

                # Strict superset always counts.
                # Equal sets: only the later one (j > i in sorted order) counts
                # when later_equal_dominates is True.
                if equal_masks and not later_equal_dominates:
                    continue

                out_indices[write_ptr] = j
                write_ptr += np.int64(1)

    out_offsets[n] = write_ptr


def find_supersets_bitmask(
    coverage: pd.Series,
    batch_size: int = 4096,
    later_equal_dominates: bool = True,
    validate: str = 'off',
) -> pd.Series:
    """
    For each set A, return the original index labels of every set B with A ⊆ B.

    Uses bitmask encoding + Numba for high throughput on integer-element sets.

    Parameters
    ----------
    coverage : pd.Series of set[int] or frozenset[int]
    batch_size : int, default 4096
    later_equal_dominates : bool, default True
        If True, identical sets are treated as supersets of earlier duplicates.
    validate : {'off', 'sample', 'full'}, default 'off'

    Returns
    -------
    pd.Series of list
        Each entry is the list of *index labels* of supersets of that row.
        Empty list means the set is not dominated by anything.
    """
    if not isinstance(coverage, pd.Series):
        raise TypeError('`coverage` must be a pandas Series.')
    if len(coverage) == 0:
        return pd.Series([], dtype=object, index=coverage.index)

    _validate_integer_sets(coverage, mode=validate)

    idx = list(coverage.index)      # original index labels
    n = len(coverage)

    # --- CSR packing ---
    lengths, offsets = _build_csr(coverage)

    all_elems = (
        np.concatenate([np.fromiter(s, dtype=np.int64) for s in coverage])
        if offsets[-1] > 0
        else np.array([], dtype=np.int64)
    )
    if all_elems.size > 0:
        _, inv = np.unique(all_elems, return_inverse=True)
        values = inv.astype(np.int32, copy=False)
        n_bits = int(_.size)
    else:
        values = np.array([], dtype=np.int32)
        n_bits = 0

    n_words = (n_bits + 63) // 64 if n_bits > 0 else 1

    bitmasks, sigs, lengths32, mins = _encode_bitmasks_from_csr(values, offsets, n_words)

    # Stable sort by length (ties keep original order) — shortest first so
    # that for any i < j in sorted order, len(i) <= len(j), which means
    # supersets of i can only appear at positions > i.
    order = np.argsort(lengths32, kind='stable')

    # Pre-allocate worst-case CSR output buffers.
    # Worst case: every set is a subset of every later set → n*(n-1)/2 pairs.
    max_pairs = n * (n - 1) // 2
    out_indices = np.empty(max_pairs, dtype=np.int64)
    out_offsets = np.zeros(n + 1, dtype=np.int64)

    _scan_all_supersets(
        bitmasks, sigs, lengths32, mins,
        order, batch_size, later_equal_dominates,
        out_indices, out_offsets,
    )

    # --- Decode CSR output back to original index labels ---
    # order[sorted_pos] = original_pos, so we need the inverse:
    # inv_order[original_pos] = sorted_pos  (not needed here)
    # out_indices contains sorted-frame positions of supersets.
    # We map: sorted_pos → original_pos via order[sorted_pos],
    #         original_pos → index label via idx[original_pos].

    result: list[list] = [[] for _ in range(n)]

    for sorted_i in range(n):
        original_i = int(order[sorted_i])
        lo = int(out_offsets[sorted_i])
        hi = int(out_offsets[sorted_i + 1])
        superset_labels = [idx[int(order[int(out_indices[k])])] for k in range(lo, hi)]
        result[original_i] = superset_labels

    # --- Handle equal-set pairs where i > j in sorted order ---
    # _scan_all_supersets only looks forward (j > i in sorted frame).
    # Equal sets at the same length will appear consecutively in sorted order.
    # The later one (larger sorted index) is NOT reported as a superset of the
    # earlier one by the forward scan.  We fix that here when later_equal_dominates=True
    # by also marking earlier sorted positions as supersets of later ones
    # for the *equal* case.
    #
    # Actually: equal sets have the same length, so both orderings (i<j and j<i)
    # exist for them.  The forward scan already records j as a superset of i
    # (equal_masks=True, later_equal_dominates=True → recorded).
    # But it does NOT record i as a superset of j (i < j, so i is "earlier").
    # That is correct behaviour: we only want later duplicates to dominate earlier ones.
    # No fixup needed.

    return pd.Series(result, index=coverage.index)


# ==========================
# Subset info accumulation
# ==========================

def accumulate_subset_info(df: pd.DataFrame, supersets: pd.Series) -> pd.DataFrame:
    """
    For each row, accumulate the data from all its subsets (in chain order),
    then append the row's own data.

    All accumulated list columns are deduplicated (order-preserving).
    costs_20/100 and path_20/100 are taken from the current row (largest superset).

    Parameters
    ----------
    df : pd.DataFrame
        Original dataframe, indexed by the same index as `supersets`.
    supersets : pd.Series
        Output of find_supersets / find_supersets_bitmask — each entry is a
        list of index labels that are supersets of that row.

    Returns
    -------
    pd.DataFrame with one accumulated row per original row.
    """
    from collections import deque

    # Invert supersets → subsets_of
    subsets_of = {idx: [] for idx in df.index}
    for idx, sup_list in supersets.items():
        for sup_idx in sup_list:
            subsets_of[sup_idx].append(idx)

    # Topological sort: rows with no subsets first (they are the roots/leaves of chains)
    in_degree = {idx: len(subsets_of[idx]) for idx in df.index}
    queue = deque([idx for idx, d in in_degree.items() if d == 0])

    accumulated = {}
    processed_order = []

    def _unique(lst):
        """Order-preserving deduplication."""
        return list(dict.fromkeys(lst))

    while queue:
        idx = queue.popleft()
        processed_order.append(idx)
        row = df.loc[idx]
        subs = subsets_of[idx]

        if not subs:
            # Base case: no subsets, just wrap own data
            accumulated[idx] = {
                'start_nodes':       [row['start_node']],
                'end_nodes':         [row['end_node']],
                'dep_pop':           _unique(list(row['dep_pop'])),
                'nodes':             _unique(list(row['nodes'])),
                'fac_nrs':           [row['fac_nr']],
                'facilities':        [row['facility']],
                'facility_subtypes': [row['facility_subtype']],
                'path_id':           _unique(list(row['path_id'])),
                'path_20':           _unique(list(row['path_20'])),
                'path_100':          _unique(list(row['path_100'])),
                'costs_20':          row['costs_20'],
                'costs_100':         row['costs_100'],
                'ids':               [idx],
            }
        else:
            # Sort subsets by chain length so shorter chains come first
            subs_sorted = sorted(subs, key=lambda i: len(accumulated[i]['ids']))

            # Merge all subsets
            merged_start_nodes       = []
            merged_end_nodes         = []
            merged_dep_pop           = []
            merged_nodes             = []
            merged_fac_nrs           = []
            merged_facilities        = []
            merged_facility_subtypes = []
            merged_path_id           = []
            merged_ids               = []

            for sub_idx in subs_sorted:
                acc = accumulated[sub_idx]
                merged_start_nodes       += acc['start_nodes']
                merged_end_nodes         += acc['end_nodes']
                merged_dep_pop           += acc['dep_pop']
                merged_nodes             += acc['nodes']
                merged_fac_nrs           += acc['fac_nrs']
                merged_facilities        += acc['facilities']
                merged_facility_subtypes += acc['facility_subtypes']
                merged_path_id           += acc['path_id']
                merged_ids               += acc['ids']

            # Append own data
            merged_start_nodes       += [row['start_node']]
            merged_end_nodes         += [row['end_node']]
            merged_dep_pop           += list(row['dep_pop'])
            merged_nodes             += list(row['nodes'])
            merged_fac_nrs           += [row['fac_nr']]
            merged_facilities        += [row['facility']]
            merged_facility_subtypes += [row['facility_subtype']]
            merged_path_id           += list(row['path_id'])
            merged_ids               += [idx]

            accumulated[idx] = {
                'start_nodes':       _unique(merged_start_nodes),
                'end_nodes':         _unique(merged_end_nodes),
                'dep_pop':           _unique(merged_dep_pop),
                'nodes':             _unique(merged_nodes),
                'fac_nrs':           _unique(merged_fac_nrs),
                'facilities':        _unique(merged_facilities),
                'facility_subtypes': _unique(merged_facility_subtypes),
                'path_id':           _unique(merged_path_id),
                # path_20/100 and costs from the current row (largest superset)
                'path_20':           _unique(list(row['path_20'])),
                'path_100':          _unique(list(row['path_100'])),
                'costs_20':          row['costs_20'],
                'costs_100':         row['costs_100'],
                'ids':               _unique(merged_ids),
            }

        # Propagate: decrement in-degree of this row's supersets
        for sup_idx in supersets.loc[idx]:
            in_degree[sup_idx] -= 1
            if in_degree[sup_idx] == 0:
                queue.append(sup_idx)

    if len(processed_order) != len(df):
        missing = set(df.index) - set(processed_order)
        raise ValueError(f'Cycle detected in superset graph — unprocessed rows: {missing}')

    return pd.DataFrame(
        [accumulated[idx] for idx in processed_order],
        index=processed_order,
    ).reindex(df.index)
