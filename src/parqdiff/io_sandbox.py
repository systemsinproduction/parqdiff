"""Zero-egress dataset resolution, fast SHA-256 manifest, DataFrame support, and locked DuckDB sandbox."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import glob as glob_mod
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import duckdb

from .policy import ParqDiffConfigError

_REMOTE_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_HIVE_SEG_RE = re.compile(r"^([^/\\=]+)=(.+)$")
_PARQUET_EXTS = frozenset({".parquet", ".pq", ".geoparquet"})
_CSV_EXTS = frozenset({".csv"})
_TSV_EXTS = frozenset({".tsv"})
_JSON_EXTS = frozenset({".jsonl", ".ndjson", ".json"})
_DUCKDB_EXTS = frozenset({".duckdb", ".db"})
_BYTES_PER_THREAD = 128 * 1000**2
_LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"


def quote_ident(identifier: str) -> str:
    """Safely quote a DuckDB SQL identifier (embedded double quotes doubled)."""
    if "\x00" in identifier:
        raise ParqDiffConfigError("SQL identifier must not contain NUL bytes")
    return '"' + identifier.replace('"', '""') + '"'


def exact_number_text_sql(expr: str, family: str) -> str:
    """Text of a number that is equal for 5 and 5.0, and never merges integers beyond 2^53."""
    if family != "float":
        return f"CAST({expr} AS VARCHAR)"
    val = f"CAST({expr} AS DOUBLE)"
    return (
        f"(CASE WHEN isfinite({val}) AND {val} = trunc({val}) AND ABS({val}) < 1e37 "
        f"THEN CAST(CAST({val} AS HUGEINT) AS VARCHAR) ELSE CAST({val} AS VARCHAR) END)"
    )


def is_dataframe_like(obj: Any) -> bool:
    """Detect in-memory pandas, polars, pyarrow, or DuckDB tabular objects without importing them."""
    if isinstance(obj, (str, Path, bytes, os.PathLike)):
        return False
    mod = getattr(type(obj), "__module__", "") or ""
    cls_name = type(obj).__name__
    if mod.split(".")[0] == "pandas" and cls_name == "DataFrame":
        return True
    if mod.startswith("polars.") and cls_name in ("DataFrame", "LazyFrame"):
        return True
    if mod.startswith("pyarrow.") and cls_name in ("Table", "RecordBatch"):
        return True
    if mod.startswith("duckdb") and cls_name == "DuckDBPyRelation":
        return True
    if callable(getattr(obj, "__arrow_c_stream__", None)):
        return True
    return False


def _memory_bytes(limit: str) -> int:
    """'512MB' -> 512000000, '1GiB' -> 1073741824 (the format is validated by the policy)."""
    match = re.fullmatch(r"([\d.]+)\s*([KMGT]?)(i?)B", limit.strip(), re.IGNORECASE)
    if match is None:
        raise ParqDiffConfigError(f"Unrecognised memory limit: {limit!r}")
    power = " KMGT".index(match[2].upper() or " ")
    return int(float(match[1]) * (1024 if match[3] else 1000) ** power)


def parse_git_lfs_pointer(path: str | Path) -> dict[str, str] | None:
    """Return parsed Git LFS pointer metadata if `path` is a Git LFS pointer stub, else None."""
    p = Path(path)
    try:
        if not p.is_file() or p.stat().st_size > 1024:
            return None
        raw = p.read_bytes()
    except OSError:
        return None
    if not raw.startswith(_LFS_HEADER):
        return None
    info: dict[str, str] = {}
    for line in raw.decode("utf-8", errors="replace").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            info[parts[0]] = parts[1].strip()
    if "oid" in info and "size" in info:
        return info
    return None


@dataclass(frozen=True)
class ResolvedDataset:
    """Validated local dataset or in-memory DataFrame ready for sandboxed DuckDB loading."""

    raw_spec: str
    display_name: str
    format: str  # "parquet" | "csv" | "tsv" | "json" | "duckdb" | "memory"
    files: tuple[str, ...]
    table_name: str | None
    total_bytes: int
    content_sha256: str
    hive_enabled: bool = False
    internal_hive_keys: tuple[str, ...] = ()
    memory_obj: Any = None


def _sha256_file(path: str) -> tuple[int, str]:
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
    except OSError as exc:
        raise ParqDiffConfigError(f"Cannot read dataset file {path!r}: {exc}") from exc
    return size, digest


def _compute_manifest_digest(
    files: tuple[str, ...], table_name: str | None, *, compute_hash: bool = True
) -> tuple[int, str]:
    effective_files = list(files)
    if table_name is not None and len(files) == 1:
        wal_path = files[0] + ".wal"
        if os.path.isfile(wal_path):
            effective_files.append(wal_path)

    if not compute_hash:
        total = 0
        for fp in effective_files:
            try:
                total += os.path.getsize(fp)
            except OSError as exc:
                raise ParqDiffConfigError(f"Cannot stat dataset file {fp!r}: {exc}") from exc
        return total, ""

    if len(effective_files) == 1 and table_name is None:
        return _sha256_file(effective_files[0])

    manifest = hashlib.sha256()
    total_bytes = 0
    if table_name is not None:
        manifest.update(f"table:{table_name}\n".encode("utf-8"))
    common_parent = (
        os.path.commonpath(effective_files)
        if len(effective_files) > 1
        else os.path.dirname(effective_files[0])
    )
    for fp in effective_files:
        sz, digest = _sha256_file(fp)
        total_bytes += sz
        rel = os.path.relpath(fp, common_parent).replace("\\", "/")
        manifest.update(f"{rel}\t{sz}\t{digest}\n".encode("utf-8"))
    return total_bytes, manifest.hexdigest()


def _infer_format_from_ext(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _PARQUET_EXTS:
        return "parquet"
    if ext in _CSV_EXTS:
        return "csv"
    if ext in _TSV_EXTS:
        return "tsv"
    if ext in _JSON_EXTS:
        return "json"
    if ext in _DUCKDB_EXTS:
        return "duckdb"
    raise ParqDiffConfigError(
        f"Unsupported file extension {ext!r} on {str(path)!r} "
        "(expected .parquet, .pq, .geoparquet, .csv, .tsv, .jsonl, .ndjson, .json, or .duckdb::table)"
    )


def _compute_glob_root(expanded_pattern: Path) -> Path:
    parts = expanded_pattern.parts
    prefix_parts: list[str] = []
    for part in parts:
        if any(ch in part for ch in ("*", "?", "[")):
            break
        prefix_parts.append(part)
    if not prefix_parts:
        return Path.cwd().resolve()
    return Path(*prefix_parts).resolve()


def _detect_internal_hive_keys(root: Path, files: tuple[str, ...]) -> tuple[str, ...]:
    keys: list[str] = []
    seen: set[str] = set()
    for fp in files:
        try:
            rel_parts = Path(fp).relative_to(root).parts[:-1]
        except ValueError:
            continue
        for seg in rel_parts:
            m = _HIVE_SEG_RE.match(seg)
            if m and m.group(1) not in seen:
                seen.add(m.group(1))
                keys.append(m.group(1))
    return tuple(keys)


def _resolve_hive_flag(hive_partitioning: str, internal_keys: tuple[str, ...]) -> bool:
    if hive_partitioning == "true":
        return True
    if hive_partitioning == "false":
        return False
    return len(internal_keys) > 0


def _refuse_lakehouse_files(raw: str, folder: Path, *, parents: bool = True) -> None:
    """Fail closed when `folder` is, or lies inside, a Delta Lake or Apache Iceberg table.

    Such tables keep the files of deleted and old rows next to the live ones, and only the
    transaction log says which count. Reading all of them would silently mix the two.
    """
    for d in (folder, *folder.parents) if parents else (folder,):
        metadata = d / "metadata"
        if (d / "_delta_log").is_dir():
            kind, snapshot = "Delta Lake", "DeltaTable(path).to_pyarrow_table()"
        elif metadata.is_dir() and any(metadata.glob("*.metadata.json")):
            kind, snapshot = "Apache Iceberg", "table.scan().to_arrow()"
        else:
            continue
        raise ParqDiffConfigError(
            f"Detected {kind} table directory at {str(d)!r} ({raw!r}): its Parquet files include "
            f"deleted and old rows. Compare a snapshot instead (in Python, pass {snapshot} to "
            "parqdiff.compare), or name one single Parquet file."
        )


def resolve_dataset(
    spec: str | Path | Any,
    *,
    hive_partitioning: str = "auto",
    compute_hash: bool = True,
    memory_label: str = "dataframe",
) -> ResolvedDataset:
    """Resolve and validate a local file, directory, glob, .duckdb::table, or in-memory DataFrame."""
    if is_dataframe_like(spec):
        cls_mod = getattr(type(spec), "__module__", "").split(".")[0]
        cls_name = type(spec).__name__
        label = f"{memory_label} ({cls_mod}.{cls_name})"
        return ResolvedDataset(
            raw_spec=f"<memory:{label}>",
            display_name=label,
            format="memory",
            files=(),
            table_name=None,
            total_bytes=0,
            content_sha256="",
            memory_obj=spec,
        )

    raw = str(spec).strip()
    if not raw or "\x00" in raw:
        raise ParqDiffConfigError("Dataset path must be a non-empty local path without NUL bytes")

    if _REMOTE_SCHEME_RE.match(raw):
        raise ParqDiffConfigError(
            f"Remote URI schemes are disabled (zero-egress local files only): {raw!r}"
        )

    if raw.startswith("\\\\") or raw.startswith("//"):
        raise ParqDiffConfigError(
            f"Network UNC paths are disabled (zero-egress local files only): {raw!r}"
        )

    table_name: str | None = None
    file_part = raw
    if "::" in raw:
        file_part, table_part = raw.rsplit("::", 1)
        table_name = table_part.strip()
        if not table_name:
            raise ParqDiffConfigError(f"Missing table name after '::' in {raw!r}")

    p = Path(file_part).expanduser()
    if p.drive.startswith("\\\\"):
        raise ParqDiffConfigError(
            f"Network UNC drives are disabled (zero-egress local files only): {raw!r}"
        )

    # Check literal existing directory / file FIRST so literal paths containing `[` work cleanly
    if p.exists() and p.is_dir():
        if table_name is not None:
            raise ParqDiffConfigError(f"'::table' syntax cannot target a directory: {raw!r}")
        root_real = p.resolve()

        _refuse_lakehouse_files(raw, root_real)

        collected: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root_real, followlinks=False):
            if "_delta_log" in dirnames or "metadata" in dirnames:
                _refuse_lakehouse_files(raw, Path(dirpath), parents=False)
            safe_dirs: list[str] = []
            for d in sorted(dirnames):
                if d.startswith(".") or d.startswith("_"):
                    continue
                dp = Path(dirpath) / d
                if dp.is_symlink():
                    if not dp.resolve().is_relative_to(root_real):
                        raise ParqDiffConfigError(
                            f"Refusing symlinked directory escaping dataset root: {dp}"
                        )
                    continue
                safe_dirs.append(d)
            dirnames[:] = safe_dirs
            for fn in sorted(filenames):
                if fn.startswith(".") or fn.startswith("_"):
                    continue
                cand = Path(dirpath) / fn
                if cand.is_symlink():
                    target = cand.resolve()
                    if not target.is_relative_to(root_real):
                        raise ParqDiffConfigError(
                            f"Refusing symlink escaping dataset directory: {cand}"
                        )
                if cand.suffix.lower() in _PARQUET_EXTS and cand.is_file():
                    if parse_git_lfs_pointer(cand) is not None:
                        raise ParqDiffConfigError(
                            f"Dataset file {str(cand)!r} is an unpulled Git LFS pointer stub "
                            "(run 'git lfs pull' or enable 'lfs: true' in actions/checkout)"
                        )
                    collected.append(str(cand.resolve()))
        if not collected:
            raise ParqDiffConfigError(f"Directory contains zero Parquet files: {raw!r}")
        canonical = tuple(sorted(set(collected)))
        internal_hive = _detect_internal_hive_keys(root_real, canonical)
        hive_on = _resolve_hive_flag(hive_partitioning, internal_hive)
        total_bytes, digest = _compute_manifest_digest(canonical, None, compute_hash=compute_hash)
        return ResolvedDataset(
            raw_spec=raw,
            display_name=p.name + "/",
            format="parquet",
            files=canonical,
            table_name=None,
            total_bytes=total_bytes,
            content_sha256=digest,
            hive_enabled=hive_on,
            internal_hive_keys=internal_hive,
        )

    if p.exists() and p.is_file():
        if parse_git_lfs_pointer(p) is not None:
            raise ParqDiffConfigError(
                f"Dataset file {raw!r} is an unpulled Git LFS pointer stub "
                "(run 'git lfs pull' or enable 'lfs: true' in actions/checkout)"
            )
        resolved = str(p.resolve())
        fmt = _infer_format_from_ext(p)
        if fmt == "duckdb" and not table_name:
            raise ParqDiffConfigError(
                f"DuckDB database files require '<path>.duckdb::<table_name>': {raw!r}"
            )
        if fmt != "duckdb" and table_name is not None:
            raise ParqDiffConfigError(
                f"'::table' syntax is only valid for .duckdb/.db files, got {raw!r}"
            )
        canonical = (resolved,)
        # Never auto-inject ancestor `=` directories (e.g. Hydra `lr=0.001/` or `exp=v1/`) on single files!
        hive_on = hive_partitioning == "true"
        total_bytes, digest = _compute_manifest_digest(
            canonical, table_name, compute_hash=compute_hash
        )
        disp = f"{p.name}::{table_name}" if table_name else p.name
        return ResolvedDataset(
            raw_spec=raw,
            display_name=disp,
            format=fmt,
            files=canonical,
            table_name=table_name,
            total_bytes=total_bytes,
            content_sha256=digest,
            hive_enabled=hive_on,
            internal_hive_keys=(),
        )

    # Glob pattern (*, ?, [) when literal file/dir does not exist
    if any(ch in file_part for ch in ("*", "?", "[")):
        if table_name is not None:
            raise ParqDiffConfigError(f"'::table' syntax cannot be combined with glob {raw!r}")
        glob_root = _compute_glob_root(p)
        matched = sorted(glob_mod.glob(str(p), recursive=True))
        file_paths: list[Path] = []
        for m in matched:
            mp = Path(m)
            if not mp.is_file():
                continue
            resolved_mp = mp.resolve()
            if not resolved_mp.is_relative_to(glob_root):
                raise ParqDiffConfigError(
                    f"Refusing symlink in glob {raw!r} escaping root {glob_root}: {mp}"
                )
            if parse_git_lfs_pointer(resolved_mp) is not None:
                raise ParqDiffConfigError(
                    f"Dataset file {str(mp)!r} is an unpulled Git LFS pointer stub "
                    "(run 'git lfs pull' or enable 'lfs: true' in actions/checkout)"
                )
            file_paths.append(resolved_mp)
        for folder in {fp.parent for fp in file_paths}:
            _refuse_lakehouse_files(raw, folder)
        if not file_paths:
            raise ParqDiffConfigError(f"Glob pattern matched zero files: {raw!r}")
        formats = {_infer_format_from_ext(fp) for fp in file_paths}
        if len(formats) != 1 or "duckdb" in formats:
            raise ParqDiffConfigError(
                f"Glob pattern {raw!r} matched mixed or unsupported formats: {sorted(formats)}"
            )
        fmt = next(iter(formats))
        canonical = tuple(sorted(set(str(fp) for fp in file_paths)))
        internal_hive = _detect_internal_hive_keys(glob_root, canonical)
        hive_on = _resolve_hive_flag(hive_partitioning, internal_hive)
        total_bytes, digest = _compute_manifest_digest(canonical, None, compute_hash=compute_hash)
        return ResolvedDataset(
            raw_spec=raw,
            display_name=raw,
            format=fmt,
            files=canonical,
            table_name=None,
            total_bytes=total_bytes,
            content_sha256=digest,
            hive_enabled=hive_on,
            internal_hive_keys=internal_hive,
        )

    raise ParqDiffConfigError(f"Dataset file not found: {raw!r}")


def _sql_string_literal(val: str) -> str:
    if "\x00" in val:
        raise ParqDiffConfigError("String literal must not contain NUL bytes")
    return "'" + val.replace("'", "''") + "'"


def _sql_string_list_literal(items: tuple[str, ...]) -> str:
    return "[" + ", ".join(_sql_string_literal(x) for x in items) + "]"


def _is_row_number(index: Any) -> bool:
    return type(index).__name__ == "RangeIndex" and index.start == 0 and index.step == 1


def has_unlabelled_integer_index(obj: Any) -> bool:
    """A pandas frame whose integer index has no name and is not simply 0..n.

    Usually filtering or sorting left it behind, so it is not compared, but it could hold IDs.
    """
    index = getattr(obj, "index", None)
    return (
        type(obj).__module__.split(".")[0] == "pandas"
        and index is not None
        and not _is_row_number(index)
        and list(index.names) == [None]
        and index.dtype.kind in "iu"
    )


def _with_text_periods(df: Any) -> Any:
    """DuckDB cannot read pandas periods and intervals, so pass them on as text."""
    odd = {
        name: df[name].astype(str).where(df[name].notna())
        for name in df.columns
        if list(df.columns).count(name) == 1
        and str(df[name].dtype).startswith(("period", "interval"))
    }
    return df.assign(**odd) if odd and all(isinstance(n, str) for n in odd) else df


def _pandas_with_index_columns(df: Any) -> Any:
    """Turn a meaningful pandas index into columns; DuckDB would drop it without a word.

    A plain 0..n row number carries no data, and neither does the unnamed integer index that
    filtering or sorting leaves behind. Anything else (group labels, dates, a named or multi-level
    index) is part of the data.
    """
    index = df.index
    names = list(index.names)
    if _is_row_number(index) or has_unlabelled_integer_index(df):
        return _with_text_periods(df)
    new_names = [
        str(name) if name is not None else ("index" if len(names) == 1 else f"level_{i}")
        for i, name in enumerate(names)
    ]
    clash = [n for n in new_names if n in set(map(str, df.columns))]
    if clash:
        raise ParqDiffConfigError(
            f"The DataFrame index and a column share the name {clash[0]!r}. "
            "Call reset_index() or rename one of them, so no data is ignored."
        )
    return _with_text_periods(df.reset_index(names=new_names))


class _ArrowStreamProxy:
    """Zero-dependency Arrow C Data Interface proxy (allows cross-connection DuckDBPyRelation)."""

    def __init__(self, obj: Any) -> None:
        self._obj = obj

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self._obj.__arrow_c_stream__(requested_schema)


def _csv_source_sql(ds: ResolvedDataset, options: str = "") -> str:
    delim = "delim=e'\\t', " if ds.format == "tsv" else ""
    return (
        f"read_csv({_sql_string_list_literal(ds.files)}, {delim}auto_detect=true, "
        f"union_by_name=true{options})"
    )


def _load_csv(con: duckdb.DuckDBPyConnection, qv: str, ds: ResolvedDataset, options: str = "") -> None:
    """Parse the file once into a temp table (a view would parse it again for every query)."""
    try:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {qv} AS SELECT * FROM {_csv_source_sql(ds, options)}"  # nosec B608
        )
    except duckdb.ConversionException:
        if "sample_size" in options:
            raise
        # Types are guessed from the first rows. A later value did not fit, so look at all rows.
        _load_csv(con, qv, ds, f"{options}, sample_size=-1")
    except duckdb.Error as exc:
        if "utf-8" in str(exc).lower() or "unicode" in str(exc).lower():
            raise ParqDiffConfigError(
                f"{ds.display_name!r} is not UTF-8. Convert it first, for example: "
                f"iconv -f LATIN1 -t UTF-8 {ds.display_name} > utf8.csv"
            ) from exc
        raise


_CSV_NUMBER = r"^-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$"
_CSV_INTEGER = r"^-?(0|[1-9][0-9]*)(\.0+)?$"
_CSV_DAY = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}([ T]00:00(:00(\.0+)?)?)?$"
_TIMESTAMP_DIGITS = {"TIMESTAMP_S": 0, "TIMESTAMP_MS": 3, "TIMESTAMP": 6, "TIMESTAMP_NS": 9}


def _lossless_cast_sql(col: str, target: str) -> str | None:
    """SQL that is true when the text in `col` becomes `target` without losing anything.

    The text is the truth: '01037' is not 1037, a 19-digit ID does not fit into a DOUBLE, and a
    timestamp with an offset is not a naive one. Returns None for types that are never converted.
    """
    parses = f"TRY_CAST({col} AS {target}) IS NOT NULL"

    def matches(pattern: str) -> str:
        return f"regexp_matches({col}, {_sql_string_literal(pattern)})"

    if target == "VARCHAR":
        return "TRUE"
    if target in ("DOUBLE", "FLOAT"):
        # Whole numbers must come back digit for digit; fractions must fit the type's precision.
        back = exact_number_text_sql(f"TRY_CAST({col} AS {target})", "float")
        digits = f"length(ltrim(regexp_replace(regexp_extract({col}, '^[^eE]*'), '[^0-9]', '', 'g'), '0'))"
        return (
            f"{parses} AND {matches(_CSV_NUMBER)} AND CASE WHEN {matches(_CSV_INTEGER)} "
            f"THEN {back} = regexp_replace(regexp_replace({col}, '\\.0+$', ''), '^-0$', '0') "
            f"ELSE {digits} <= {17 if target == 'DOUBLE' else 9} END"
        )
    if target.endswith("INT") or target in ("INTEGER", "UINTEGER"):
        return f"{parses} AND {matches(_CSV_INTEGER)}"
    decimal = re.fullmatch(r"DECIMAL\(\d+,\s*(\d+)\)", target)
    if decimal:
        pattern = r"^-?(0|[1-9][0-9]*)(\.[0-9]{0,SCALE}0*)?$".replace("SCALE", decimal[1])
        return f"{parses} AND {matches(pattern)}"
    if target == "DATE":
        return f"{parses} AND {matches(_CSV_DAY)}"
    if target in _TIMESTAMP_DIGITS:
        pattern = r"^[0-9-]{10}([ T][0-9]{2}:[0-9]{2}(:[0-9]{2}(\.[0-9]{0,DIGITS}0*)?)?)?$"
        return f"{parses} AND {matches(pattern.replace('DIGITS', str(_TIMESTAMP_DIGITS[target])))}"
    if target == "BOOLEAN":
        return f"lower({col}) IN ('true', 'false')"
    return None


def align_csv_types(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
    ds: ResolvedDataset,
    csv_schema: list[tuple[str, str]],
    typed_schema: list[tuple[str, str]],
) -> bool:
    """Correct the types DuckDB guessed for a CSV, by checking them against the text in the file.

    - DuckDB guesses from the first rows only. A number column that contains text like '01037' or
      '+5' further down, or integers a DOUBLE cannot hold, is read as text.
    - CSV has no types, so where the other dataset has them (`typed_schema`) they are used, unless
      that would lose anything. Then the guess stays, and the difference shows up as a type change.

    Returns True if the table was reloaded.
    """
    typed = {name: dtype.strip().upper() for name, dtype in typed_schema}
    checks: list[tuple[str, str, str]] = []  # (column, type to use if the check passes, check)
    for name, dtype in csv_schema:
        guess, col = dtype.strip().upper(), quote_ident(name)
        if guess in ("DOUBLE", "BIGINT", "HUGEINT") or guess.startswith("DECIMAL"):
            odd = f"regexp_matches({col}, '^([+]|-?0[0-9])')"
            if guess == "DOUBLE":
                back = exact_number_text_sql(f"TRY_CAST({col} AS DOUBLE)", "float")
                odd += f" OR (regexp_matches({col}, '^-?[1-9][0-9]*$') AND {back} <> {col})"
            checks.append((name, "", f"NOT ({odd})"))
        target = typed.get(name, guess)
        lossless = None if target == guess else _lossless_cast_sql(col, target)
        if lossless:
            checks.append((name, target, lossless))
    if not checks:
        return False
    row = con.execute(
        "SELECT "  # nosec B608
        + ", ".join(
            f"COUNT(*) FILTER (WHERE {quote_ident(n)} <> '' AND ({sql}) IS NOT TRUE)" for n, _, sql in checks
        )
        + f" FROM {_csv_source_sql(ds, ', all_varchar=true')}"
    ).fetchone() or ()
    types: dict[str, str] = {}
    for (name, target, _), bad in zip(checks, row):
        if target and bad == 0:
            types[name] = target
        elif not target and bad > 0:
            types[name] = "VARCHAR"
    if not types:
        return False
    spec = ", ".join(f"{_sql_string_literal(n)}: {_sql_string_literal(t)}" for n, t in types.items())
    _load_csv(con, quote_ident(view_name), ds, f", types={{{spec}}}")
    return True


def _create_dataset_view(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
    ds: ResolvedDataset,
    attached_dbs: dict[str, str],
) -> None:
    qv = quote_ident(view_name)
    if ds.format == "memory":
        raw_alias = f"{view_name}_mem"
        mem_obj = ds.memory_obj
        # DuckDBPyRelation is bound to its originating connection; bridge via Arrow C stream
        if type(mem_obj).__name__ == "DuckDBPyRelation" and callable(
            getattr(mem_obj, "__arrow_c_stream__", None)
        ):
            mem_obj = _ArrowStreamProxy(mem_obj)
        elif type(mem_obj).__module__.split(".")[0] == "pandas":
            mem_obj = _pandas_with_index_columns(mem_obj)
        try:
            con.register(raw_alias, mem_obj)
        except (duckdb.Error, RuntimeError):  # older DuckDB versions raise RuntimeError
            if type(mem_obj).__module__.split(".")[0] != "pandas":
                raise
            # DuckDB cannot read the text columns of a reversed pandas frame (df.iloc[::-1]), and
            # before 1.4 it does not know the text type of pandas 3 at all.
            text = {c: object for c in mem_obj.columns if str(mem_obj[c].dtype) == "str"}
            con.register(raw_alias, mem_obj.copy().astype(text))
        # Materialize once into a TEMP TABLE so one-shot Arrow streams can be scanned repeatedly
        sql = f"CREATE TEMP TABLE {qv} AS SELECT * FROM {quote_ident(raw_alias)}"  # nosec B608
        con.execute(sql)
        con.unregister(raw_alias)
        return

    files_lit = _sql_string_list_literal(ds.files)
    if ds.format == "parquet":
        if ds.hive_enabled:
            raw_v = f"{view_name}_raw_hive"
            sql_h = f"CREATE TEMP VIEW {quote_ident(raw_v)} AS SELECT * FROM read_parquet({files_lit}, union_by_name=true, hive_partitioning=true)"  # nosec B608
            con.execute(sql_h)
            # If internal_hive_keys were detected (auto mode), strip any ancestor `=` phantom columns
            if ds.internal_hive_keys:
                no_hive_sql = f"DESCRIBE SELECT * FROM read_parquet({files_lit}, union_by_name=true, hive_partitioning=false)"  # nosec B608
                base_cols = {str(r[0]) for r in con.execute(no_hive_sql).fetchall()}
                all_hive_cols = [
                    str(r[0])
                    for r in con.execute(
                        f"DESCRIBE SELECT * FROM {quote_ident(raw_v)}"  # nosec B608
                    ).fetchall()
                ]
                allowed = base_cols | set(ds.internal_hive_keys)
                keep = [quote_ident(c) for c in all_hive_cols if c in allowed]
                proj = ", ".join(keep) if keep else "*"
                sql = f"CREATE TEMP VIEW {qv} AS SELECT {proj} FROM {quote_ident(raw_v)}"  # nosec B608
                con.execute(sql)
            else:
                sql = f"CREATE TEMP VIEW {qv} AS SELECT * FROM {quote_ident(raw_v)}"  # nosec B608
                con.execute(sql)
        else:
            sql = f"CREATE TEMP VIEW {qv} AS SELECT * FROM read_parquet({files_lit}, union_by_name=true, hive_partitioning=false)"  # nosec B608
            con.execute(sql)
    elif ds.format == "csv":
        _load_csv(con, qv, ds)
    elif ds.format == "tsv":
        _load_csv(con, qv, ds)
    elif ds.format == "json":
        sql = f"CREATE TEMP TABLE {qv} AS SELECT * FROM read_json_auto({files_lit}, union_by_name=true)"  # nosec B608
        con.execute(sql)
    elif ds.format == "duckdb":
        if ds.table_name is None:
            raise ParqDiffConfigError("Missing table_name for DuckDB dataset")
        db_file = ds.files[0]
        if db_file in attached_dbs:
            db_alias = attached_dbs[db_file]
        else:
            db_alias = f"_ext_db_{len(attached_dbs)}"
            con.execute(
                f"ATTACH {_sql_string_literal(db_file)} AS {quote_ident(db_alias)} (READ_ONLY)"
            )
            attached_dbs[db_file] = db_alias
        qalias = quote_ident(db_alias)
        if "." in ds.table_name:
            sch, tbl = ds.table_name.split(".", 1)
        else:
            sch, tbl = "main", ds.table_name
        exists = con.execute(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_catalog = ? AND table_schema = ? AND table_name = ?",
            [db_alias, sch, tbl],
        ).fetchone()
        if not exists:
            raise ParqDiffConfigError(
                f"Table {ds.table_name!r} not found in DuckDB file {db_file!r}"
            )
        sql = f"CREATE TEMP VIEW {qv} AS SELECT * FROM {qalias}.{quote_ident(sch)}.{quote_ident(tbl)}"  # nosec B608
        con.execute(sql)
    else:  # pragma: no cover
        raise ParqDiffConfigError(f"Unsupported dataset format: {ds.format!r}")


def compute_memory_dataset_digest(
    con: duckdb.DuckDBPyConnection, view_name: str, schema: list[tuple[str, str]], row_count: int
) -> str:
    """Compute an order-independent deterministic SHA-256 fingerprint for any view/DataFrame."""
    h = hashlib.sha256()
    h.update(f"dataset-v1|rows={row_count}|".encode("utf-8"))
    for name, dtype in schema:
        h.update(f"{name}:{dtype};".encode("utf-8"))
    if row_count > 0 and schema:
        # hash() gives an empty list and NULL the same value, so nested columns also hash IS NULL.
        cols_expr = ", ".join(
            quote_ident(name)
            + (f", {quote_ident(name)} IS NULL" if "[" in dtype or "(" in dtype else "")
            for name, dtype in schema
        )
        agg_sql = (
            f"SELECT CAST(COALESCE(bit_xor(hash({cols_expr})), 0) AS VARCHAR), "  # nosec B608
            f"CAST(COALESCE(SUM(CAST(hash({cols_expr}) % 2147483647 AS HUGEINT)), 0) AS VARCHAR) "
            f"FROM {quote_ident(view_name)}"
        )
        r = con.execute(agg_sql).fetchone()
        if r:
            h.update(f"|xor={r[0]}|sum={r[1]}".encode("utf-8"))
    return h.hexdigest()


def extract_parquet_footer_info(
    con: duckdb.DuckDBPyConnection, ds: ResolvedDataset
) -> dict[str, Any]:
    """Read zero-data-scan Parquet footer metadata (row groups, compression, GeoParquet CRS)."""
    if ds.format != "parquet":
        return {}
    info: dict[str, Any] = {"file_count": len(ds.files)}
    try:
        rg_row = con.execute(
            "SELECT COUNT(*), STRING_AGG(DISTINCT compression, ', ' ORDER BY compression) "
            "FROM parquet_metadata(?)",
            [list(ds.files)],
        ).fetchone()
        if rg_row:
            info["row_groups"] = int(rg_row[0] or 0)
            info["compressions"] = str(rg_row[1] or "UNCOMPRESSED")
    except duckdb.Error:
        pass

    try:
        geo_row = con.execute(
            "SELECT value FROM parquet_kv_metadata(?) WHERE key = encode('geo') LIMIT 1",
            [list(ds.files)],
        ).fetchone()
        if geo_row and geo_row[0] is not None:
            raw_val = geo_row[0]
            geo_txt = (
                bytes(raw_val).decode("utf-8", errors="replace")
                if isinstance(raw_val, (bytes, bytearray, memoryview))
                else str(raw_val)
            )
            geo_json = json.loads(geo_txt)
            if isinstance(geo_json, dict):
                prim = str(geo_json.get("primary_column") or "")
                cols = geo_json.get("columns") if isinstance(geo_json.get("columns"), dict) else {}
                pmeta = cols.get(prim, {}) if isinstance(cols, dict) else {}
                crs_obj = pmeta.get("crs") if isinstance(pmeta, dict) else None
                crs_name = "OGC:CRS84 (default)"
                if isinstance(crs_obj, dict):
                    cid = crs_obj.get("id")
                    if isinstance(cid, dict) and cid.get("authority") and cid.get("code"):
                        crs_name = f"{cid['authority']}:{cid['code']}"
                    elif crs_obj.get("name"):
                        crs_name = str(crs_obj["name"])
                elif isinstance(crs_obj, str):
                    crs_name = crs_obj
                info["geoparquet"] = {
                    "version": str(geo_json.get("version") or ""),
                    "primary_column": prim,
                    "geometry_types": pmeta.get("geometry_types", [])
                    if isinstance(pmeta, dict)
                    else [],
                    "crs": crs_name,
                    "bbox": pmeta.get("bbox") if isinstance(pmeta, dict) else None,
                }
    except (duckdb.Error, ValueError, TypeError):
        pass
    return info


@contextmanager
def sandboxed_diff_session(
    baseline: ResolvedDataset,
    candidate: ResolvedDataset | None = None,
    *,
    memory_limit: str | None = None,
    threads: int | None = None,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield a locked, out-of-core DuckDB session with managed temp spill dir cleaned up on exit."""
    allowed_files: list[str] = []
    for ds in (baseline, candidate):
        if ds is None:
            continue
        for f in ds.files:
            if f not in allowed_files:
                allowed_files.append(f)
            if ds.format == "duckdb":
                wal = f + ".wal"
                if wal not in allowed_files:
                    allowed_files.append(wal)

    with tempfile.TemporaryDirectory(prefix="parqdiff-spill-") as spill_dir:
        con = duckdb.connect(
            ":memory:",
            config={
                "autoload_known_extensions": False,
                "autoinstall_known_extensions": False,
            },
        )
        try:
            # Lock UTC determinism, out-of-core spill settings, and filesystem sandbox BEFORE any ATTACH/VIEW bind
            con.execute("SET TimeZone = 'UTC'")
            con.execute("SET preserve_insertion_order = false")
            con.execute("SET parquet_metadata_cache = true")
            con.execute("SET temp_directory = ?", [spill_dir])
            if memory_limit is not None:
                con.execute("SET memory_limit = ?", [memory_limit])
                if threads is None:
                    # Every thread needs its own buffers; too many cannot fit a small limit.
                    fits = max(1, _memory_bytes(memory_limit) // _BYTES_PER_THREAD)
                    threads = min(os.cpu_count() or 1, fits)
            if threads is not None:
                con.execute("SET threads = ?", [threads])
            con.execute("SET allowed_paths = ?", [allowed_files])
            con.execute("SET enable_external_access = false")
            con.execute("SET lock_configuration = true")

            attached_dbs: dict[str, str] = {}
            _create_dataset_view(con, "_pq_base", baseline, attached_dbs)
            if candidate is not None:
                _create_dataset_view(con, "_pq_cand", candidate, attached_dbs)
        except duckdb.Error as exc:
            con.close()
            raise ParqDiffConfigError(f"Failed to load dataset into DuckDB sandbox: {exc}") from exc

        try:
            yield con
        finally:
            con.close()
