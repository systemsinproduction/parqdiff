"""Find which slices of a dataset hold the drift (value drift, removed rows and added rows).

One search serves keyed and keyless mode:

1. Every row is flagged as drifted or not, and all slice columns are counted in one scan.
2. For each column, the values whose drift rate is significantly high are collected into one set,
   so a bad week or three bad regions are found as well as a single bad value. Every value in the
   set must pass a Bonferroni-corrected Fisher exact test on its own.
3. The best slice is reported first. Another slice is reported only if it still tells something
   once the earlier ones are known; otherwise columns that merely overlap would look like causes.

A slice is an association, not proof of a cause.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
import math
from typing import Any

import duckdb

from .io_sandbox import exact_number_text_sql, quote_ident

MIN_SLICE_ROWS = 5
MIN_COVERAGE = 0.30
MIN_LIFT = 1.5
# A slice can hold most of the rows (a dropped region with 70% of the data), which caps its lift.
# It still counts if it holds nearly all the drift and the rest of the data is barely touched.
NEAR_TOTAL_COVERAGE = 0.90
NEAR_TOTAL_RATE_RATIO = 3.0
NEAR_TOTAL_MIN_LIFT = 1.2
NEAR_TOTAL_MIN_RATE = 0.5
MAX_POPULATION_SHARE = 0.92
MAX_P_ADJ = 0.001
MAX_DIMENSIONS = 200
DIMENSIONS_PER_SCAN = 12
MAX_BUCKETS = 10_000
MAX_SET_VALUES = 1_000
MAX_CANDIDATES = 8
MAX_SLICES = 3
# A follow-up slice must hold at least this share of the drift inside one part of the data.
MIN_EXTRA_SHARE = 0.10
OWN_COLUMN_MIN_RATE = 0.5
NULL_LABEL = "<NULL>"
NOT_NULL_LABEL = "<NOT NULL>"


@dataclass(frozen=True)
class SliceDimension:
    """A column to slice by, and how: "day", "value", "number" (5.0 is shown as 5) or "null"."""

    column: str
    mode: str
    buckets: int
    self_drifted: bool
    null_share: float = 0.0

    @property
    def by_day(self) -> bool:
        return self.mode == "day"

    def sql(self, alias: str) -> str:
        col = f"{alias}.{quote_ident(self.column)}"
        if self.mode == "null":
            return f"CASE WHEN {col} IS NULL THEN '{NULL_LABEL}' ELSE '{NOT_NULL_LABEL}' END"
        if self.mode == "day":
            col = f"TRY_CAST({col} AS DATE)"
        text = exact_number_text_sql(col, "float") if self.mode == "number" else f"CAST({col} AS VARCHAR)"
        return f"COALESCE({text}, '{NULL_LABEL}')"


@dataclass(frozen=True)
class SliceTarget:
    """An SQL expression that counts drifted rows (0 or 1 per row), and how to describe them."""

    kind: str
    column: str | None
    sql: str


@dataclass(frozen=True)
class _Candidate:
    dim_index: int
    values: tuple[str, ...]
    rows: int
    drifted: int
    p_value: float
    p_value_adj: float
    coverage: float
    pop_share: float
    lift: float
    score: float
    trivial: bool


def hypergeom_sf(k: int, population: int, positives: int, sample: int) -> float:
    """One-sided Fisher exact p-value: P(X >= k) for a hypergeometric X."""
    low = max(0, positives + sample - population)
    high = min(positives, sample)
    if k <= low:
        return 1.0
    if k > high:
        return 0.0

    def log_comb(n: int, r: int) -> float:
        return math.lgamma(n + 1) - math.lgamma(r + 1) - math.lgamma(n - r + 1)

    log_scale = (
        log_comb(positives, k)
        + log_comb(population - positives, sample - k)
        - log_comb(population, sample)
    )
    term = total = 1.0
    for x in range(k, high):
        ratio = ((positives - x) * (sample - x)) / (
            (x + 1) * (population - positives - sample + x + 1)
        )
        term *= ratio
        total += term
        if ratio < 1.0 and term < total * 1e-17:
            break  # The tail shrinks from here on, so the rest cannot change the sum.
        if total > 1e200:
            term, total, log_scale = term * 1e-200, total * 1e-200, log_scale + math.log(1e200)
    return min(1.0, math.exp(min(0.0, log_scale + math.log(total))))


def _day_span(profile: dict[str, Any]) -> int | None:
    try:
        first = date.fromisoformat(str(profile.get("min_ts"))[:10])
        last = date.fromisoformat(str(profile.get("max_ts"))[:10])
    except ValueError:
        return None
    return (last - first).days + 1


def _bucket_count(profile: dict[str, Any], by_day: bool) -> int:
    distinct = int(profile.get("distinct_count") or 0)
    if by_day:
        span = _day_span(profile)
        if span is not None:
            return min(distinct, span)
    return distinct


def select_dimensions(
    columns: list[str],
    col_entries: dict[str, dict[str, Any]],
    key_set: set[str],
    rows: int,
) -> tuple[list[SliceDimension], list[dict[str, str]]]:
    """Pick the columns to slice by, and say which ones are left out and why.

    Dates are sliced by day, categories, flags, integers and whole-number floats by value. Any
    other column that has NULLs is still sliced by "is NULL or not".
    """
    ranked: list[tuple[bool, int, int, str, SliceDimension]] = []
    skipped: dict[str, str] = {}
    for col in columns:
        entry = col_entries[col]
        if entry["status"] == "IGNORED" or (len(key_set) == 1 and col in key_set):
            continue
        base = entry.get("baseline_profile") or {}
        cand = entry.get("candidate_profile") or {}
        family = base.get("family")
        type_name = str(base.get("type") or "").strip().upper()
        by_day = family == "temporal" and type_name.startswith(("DATE", "TIMESTAMP"))
        whole = family == "float" and base.get("whole_numbers")
        self_drifted = (entry.get("mismatched_rows") or 0) > 0
        null_share = float(base.get("null_pct") or 0.0) / 100.0
        reason = ""
        if by_day or whole or family in ("string", "boolean", "integer"):
            buckets = max(_bucket_count(base, by_day), _bucket_count(cand, by_day))
            # With under five rows per value no single value can stand out.
            if buckets > MAX_BUCKETS or (buckets > 100 and buckets * MIN_SLICE_ROWS > rows):
                reason = "too many distinct values"
            elif buckets >= 2:
                if by_day:
                    mode, rank = "day", 0
                elif family == "string":
                    mode, rank = "value", 1
                elif family == "boolean":
                    mode, rank = "value", 2
                else:
                    # One-hot flags come last: a wide table can have hundreds of them.
                    mode, rank = ("number" if whole else "value"), (3 if buckets > 2 else 5)
                dim = SliceDimension(col, mode, buckets, self_drifted, null_share)
                ranked.append((self_drifted, rank, buckets, col, dim))
                continue
        else:
            reason = "nested values" if family in ("vector", "complex") else "continuous values"
        if any(0 < int(p.get("null_count") or 0) < rows for p in (base, cand)):
            dim = SliceDimension(col, "null", 2, self_drifted, null_share)
            ranked.append((self_drifted, 4, 2, col, dim))
            reason = f"{reason}; only NULL or not NULL was checked" if reason else ""
        if reason:
            skipped[col] = reason
    ranked.sort(key=lambda item: item[:4])
    for item in ranked[MAX_DIMENSIONS:]:
        skipped[item[3]] = f"only the first {MAX_DIMENSIONS} columns are searched"
    return (
        [item[4] for item in ranked[:MAX_DIMENSIONS]],
        [{"column": c, "reason": skipped[c]} for c in columns if c in skipped],
    )


def _describe_values(
    values: tuple[str, ...], by_day: bool, redacted: bool, fmt: Callable[[Any], str | None]
) -> str:
    if len(values) == 1:
        return fmt(values[0]) or ""
    if by_day and not redacted and NULL_LABEL not in values:
        try:
            days = [date.fromisoformat(v) for v in values]
        except ValueError:
            days = []
        if days and all(b - a == timedelta(days=1) for a, b in zip(days, days[1:])):
            return f"{values[0]} to {values[-1]}"
        if len(days) > 5:
            return f"{len(days):,} days between {values[0]} and {values[-1]}"
    shown = ", ".join(fmt(v) or "" for v in values[:5])
    more = len(values) - 5
    return f"{shown} (+{more:,} more)" if more > 0 else shown


def _sql_list(values: tuple[str, ...]) -> str:
    # DuckDB stops reading a query at a NUL byte, so a NUL inside a value is written as chr(0).
    quoted = (v.replace("'", "''").replace("\x00", "' || chr(0) || '") for v in values)
    return ", ".join(f"'{v}'" for v in quoted)


def _rate_ratio_at_least(
    ratio: float, in_drifted: int, in_rows: int, drifted: int, rows: int
) -> bool:
    """Is the drift rate inside a slice at least `ratio` times the rate outside it?"""
    out_rows = rows - in_rows
    return out_rows > 0 and in_drifted * out_rows >= ratio * (drifted - in_drifted) * in_rows


def _candidates_for_target(
    dims: list[SliceDimension],
    target: SliceTarget,
    counts: list[list[tuple[str, int, int]]],
    population: int,
    total: int,
    tests: int,
) -> list[_Candidate]:
    out: list[_Candidate] = []
    # The drifted column itself is a valid slice by its baseline value: "country = 'US' holds 100%
    # of country drift" is exactly what a renamed category looks like.
    for idx, dim in enumerate(dims):
        hits: list[tuple[str, int, int, float]] = []
        for value, rows, drifted in counts[idx]:
            if drifted < MIN_SLICE_ROWS or not _rate_ratio_at_least(
                MIN_LIFT, drifted, rows, total, population
            ):
                continue
            p_value = hypergeom_sf(drifted, population, total, rows)
            if p_value * tests < MAX_P_ADJ:
                hits.append((value, rows, drifted, p_value))
        if not hits or len(hits) > MAX_SET_VALUES:
            continue
        hits.sort(key=lambda h: h[0] if dim.by_day else (-h[2], h[0]))
        rows = sum(h[1] for h in hits)
        drifted = sum(h[2] for h in hits)
        coverage, pop_share = drifted / total, rows / population
        if coverage < MIN_COVERAGE or pop_share >= MAX_POPULATION_SHARE:
            continue
        lift = coverage / pop_share
        if lift < MIN_LIFT and not (
            coverage >= NEAR_TOTAL_COVERAGE
            and (lift >= NEAR_TOTAL_MIN_LIFT or drifted >= NEAR_TOTAL_MIN_RATE * rows)
            and _rate_ratio_at_least(NEAR_TOTAL_RATE_RATIO, drifted, rows, total, population)
        ):
            continue
        # Prefer one plain value over a long list that says the same thing.
        score = coverage * math.log2(lift) * (1.0 - 0.03 * math.log2(len(hits)))
        if dim.self_drifted and target.kind == "value_drift" and dim.column != target.column:
            score *= 0.7
        worst_p = max(h[3] for h in hits)
        values = tuple(h[0] for h in hits)
        out.append(
            _Candidate(
                dim_index=idx,
                values=values,
                rows=rows,
                drifted=drifted,
                p_value=worst_p,
                p_value_adj=min(1.0, worst_p * tests),
                coverage=coverage,
                pop_share=pop_share,
                lift=lift,
                score=score,
                # For the drifted column itself some slices are true by definition: cells that
                # become NULL were not NULL before, and cells overwritten with 'x' were not 'x'.
                # They are held fixed while judging the others, but not reported.
                trivial=dim.column == target.column
                and target.kind == "value_drift"
                and (
                    drifted < OWN_COLUMN_MIN_RATE * rows
                    or (
                        NULL_LABEL not in values and pop_share >= 0.99 * (1.0 - dim.null_share)
                    )
                ),
            )
        )
    out.sort(
        key=lambda c: (not c.trivial, -round(c.score, 6), len(c.values), dims[c.dim_index].buckets, c.dim_index)
    )
    return out[:MAX_CANDIDATES]


def _adds_information(
    strata: list[tuple[tuple[bool, ...], int, int]],
    chosen: list[int],
    new: int,
    total: int,
    tests: int,
) -> bool:
    """Does slice `new` still separate drifted rows once the `chosen` slices are held fixed?"""
    cells: dict[tuple[bool, ...], list[int]] = {}
    for members, rows, drifted in strata:
        cell = cells.setdefault(tuple(members[i] for i in chosen), [0, 0, 0, 0])
        cell[0] += rows
        cell[1] += drifted
        if members[new]:
            cell[2] += rows
            cell[3] += drifted
    for rows, drifted, in_rows, in_drifted in cells.values():
        if in_drifted < max(MIN_SLICE_ROWS, MIN_EXTRA_SHARE * total):
            continue
        if not _rate_ratio_at_least(MIN_LIFT, in_drifted, in_rows, drifted, rows):
            continue
        if hypergeom_sf(in_drifted, rows, drifted, in_rows) * tests * len(cells) < MAX_P_ADJ:
            return True
    return False


def _count_values(
    con: duckdb.DuckDBPyConnection,
    select_sql: Callable[[list[int]], str],
    dim_ids: list[int],
    n_targets: int,
    counts: dict[int, list[tuple[str, int, list[int]]]],
) -> tuple[int, list[int]] | None:
    """Count rows and drifted rows per value of each dimension in one scan. Returns grand totals."""
    names = [f"d{i}" for i in dim_ids]
    flagged = [f"SUM(t{j})" for j in range(n_targets)]
    grouping = f"GROUPING_ID({', '.join(names)})"
    grand_total_id = 2 ** len(names) - 1
    rows = con.execute(
        f"SELECT {grouping}, COALESCE({', '.join(names)}, ''), SUM(n), {', '.join(flagged)} "  # nosec B608
        f"FROM ({select_sql(dim_ids)}) GROUP BY GROUPING SETS ({', '.join(f'({n})' for n in names)}, ()) "
        f"HAVING {grouping} = {grand_total_id} OR "
        + " OR ".join(f"{f} >= {MIN_SLICE_ROWS}" for f in flagged)
    ).fetchall()
    dim_by_id = {grand_total_id - 2 ** (len(names) - 1 - i): d for i, d in enumerate(dim_ids)}
    for d in dim_ids:
        counts[d] = []
    grand = None
    for r in rows:
        if r[0] == grand_total_id:
            grand = (int(r[2] or 0), [int(v or 0) for v in r[3:]])
        else:
            counts[dim_by_id[r[0]]].append((str(r[1]), int(r[2]), [int(v) for v in r[3:]]))
    return grand


def find_slices(
    con: duckdb.DuckDBPyConnection,
    *,
    from_sql: str,
    alias: str,
    rows_sql: str,
    dims: list[SliceDimension],
    targets: list[SliceTarget],
    tests: int,
    redacted: bool,
    fmt: Callable[[Any], str | None],
    clean: Callable[[Any], float | None],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Return slices for every target (best first, with an internal `_rank` key).

    The second value lists columns that did not fit into the memory limit. Running out of memory
    here must not lose the comparison itself, which is already done.
    """
    if not dims or not targets:
        return [], []

    def select_sql(dim_ids: list[int]) -> str:
        return (
            "SELECT "  # nosec B608
            + ", ".join(f"{dims[i].sql(alias)} AS d{i}" for i in dim_ids)
            + ", "
            + ", ".join(f"{t.sql} AS t{j}" for j, t in enumerate(targets))
            + f", {rows_sql} AS n {from_sql}"
        )

    value_counts: dict[int, list[tuple[str, int, list[int]]]] = {}
    too_big: list[str] = []
    totals: tuple[int, list[int]] | None = None
    queue = [
        list(range(start, min(start + DIMENSIONS_PER_SCAN, len(dims))))
        for start in range(0, len(dims), DIMENSIONS_PER_SCAN)
    ]
    while queue:
        batch = queue.pop(0)
        try:
            totals = _count_values(con, select_sql, batch, len(targets), value_counts) or totals
        except duckdb.OutOfMemoryException:
            if len(batch) == 1:
                too_big.append(dims[batch[0]].column)
            else:
                queue[:0] = [batch[: len(batch) // 2], batch[len(batch) // 2 :]]
    if totals is None:
        return [], too_big
    population = totals[0]
    found: list[dict[str, Any]] = []
    for j, target in enumerate(targets):
        total = totals[1][j]
        if total < MIN_SLICE_ROWS or total >= MAX_POPULATION_SHARE * population:
            continue
        counts = [
            [(value, n, hits[j]) for value, n, hits in value_counts.get(i, [])]
            for i in range(len(dims))
        ]
        cands = _candidates_for_target(dims, target, counts, population, total, tests)
        if not cands:
            continue
        chosen = [0]
        if len(cands) > 1:
            flags = ", ".join(
                f"d{c.dim_index} IN ({_sql_list(c.values)}) AS m{i}"
                for i, c in enumerate(cands)
            )
            members = ", ".join(f"m{i}" for i in range(len(cands)))
            try:
                strata = [
                    (tuple(bool(v) for v in s[: len(cands)]), int(s[-2]), int(s[-1]))
                    for s in con.execute(
                        f"SELECT {members}, SUM(n), SUM(t{j}) "  # nosec B608
                        f"FROM (SELECT {flags}, n, t{j} FROM ({select_sql([c.dim_index for c in cands])})) "
                        f"GROUP BY {members}"
                    ).fetchall()
                ]
            except duckdb.OutOfMemoryException:
                strata = []  # Report only the best slice: the others could not be checked.
            for i in range(1, len(cands)):
                if len(chosen) >= MAX_SLICES:
                    break
                # Low-lift slices are only worth showing as the main finding, never as an extra.
                if cands[i].lift >= MIN_LIFT and _adds_information(strata, chosen, i, total, tests):
                    chosen.append(i)
        for rank, i in enumerate(i for i in chosen if not cands[i].trivial):
            c = cands[i]
            dim = dims[c.dim_index]
            found.append(
                {
                    "kind": target.kind,
                    "column": dim.column,
                    "value": _describe_values(c.values, dim.by_day, redacted, fmt),
                    "values": [fmt(v) for v in c.values[:50]],
                    "value_count": len(c.values),
                    "target_column": target.column,
                    "target_drifted_rows": total,
                    "drifted_rows_in_slice": c.drifted,
                    "total_rows_in_slice": c.rows,
                    "slice_drift_rate_pct": round((c.drifted * 100.0) / c.rows, 2),
                    "share_of_all_drift_pct": round(c.coverage * 100.0, 2),
                    "population_share_pct": round(c.pop_share * 100.0, 2),
                    "lift": round(c.lift, 2),
                    "p_value": clean(c.p_value),
                    "p_value_adj": clean(c.p_value_adj),
                    "_rank": (rank, -c.score),
                }
            )
    return found, too_big


def top_slices(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the best slices overall, giving every target its best slice before second ones."""
    ordered = sorted(found, key=lambda s: s["_rank"])[:MAX_SLICES]
    return [{k: v for k, v in s.items() if k != "_rank"} for s in ordered]


def slice_operator(sl: dict[str, Any]) -> str:
    """`=` for one value, `in` for a set of values."""
    return "in" if (sl.get("value_count") or 1) > 1 else "="
