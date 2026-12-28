"""Zero-egress dataset resolution, SHA-256 content manifest, and locked DuckDB sandbox."""

from __future__ import annotations

from dataclasses import dataclass
import glob as glob_mod
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

import duckdb

from .policy import ParqDiffConfigError

_REMOTE_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_PARQUET_EXTS = frozenset({".parquet", ".pq", ".geoparquet"})
_CSV_EXTS = frozenset({".csv"})
_TSV_EXTS = frozenset({".tsv"})
_JSON_EXTS = frozenset({".jsonl", ".ndjson", ".json"})
_DUCKDB_EXTS = frozenset({".duckdb", ".db"})


def quote_ident(identifier: str) -> str:
    """Safely quote a DuckDB SQL identifier (embedded double quotes doubled)."""
    if "\x00" in identifier:
        raise ParqDiffConfigError("SQL identifier must not contain NUL bytes")
    return '"' + identifier.replace('"', '""') + '"'


@dataclass(frozen=True)
class ResolvedDataset:
    """Validated local dataset ready for sandboxed DuckDB loading."""

    raw_spec: str
    display_name: str
    format: str  # "parquet" | "csv" | "tsv" | "json" | "duckdb"
    files: tuple[str, ...]
    table_name: str | None
    total_bytes: int
    content_sha256: str


def _sha256_file(path: str) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    try:
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                h.update(chunk)
    except OSError as exc:
        raise ParqDiffConfigError(f"Cannot read dataset file {path!r}: {exc}") from exc
    return total, h.hexdigest()


def _compute_manifest_digest(files: tuple[str, ...], table_name: str | None) -> tuple[int, str]:
    # Include DuckDB WAL sidecar in digest & byte total when present so WAL edits invalidate receipts
    effective_files = list(files)
    if table_name is not None and len(files) == 1:
        wal_path = files[0] + ".wal"
        if os.path.isfile(wal_path):
            effective_files.append(wal_path)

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


def resolve_dataset(spec: str | Path) -> ResolvedDataset:
    """Resolve and validate a local file, directory, glob, or .duckdb::table specification."""
    raw = str(spec).strip()
    if not raw or "\x00" in raw:
        raise ParqDiffConfigError("Dataset path must be a non-empty local path without NUL bytes")

    if _REMOTE_SCHEME_RE.match(raw):
        raise ParqDiffConfigError(
            f"Remote URI schemes are disabled (zero-egress local files only): {raw!r}"
        )

    # Block Windows UNC / SMB network shares (`\\server\share` or `//server/share`)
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

    # Check literal existing directory / file FIRST so literal paths containing `[` work cleanly!
    if p.exists() and p.is_dir():
        if table_name is not None:
            raise ParqDiffConfigError(f"'::table' syntax cannot target a directory: {raw!r}")
        root_real = p.resolve()
        collected: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root_real, followlinks=False):
            safe_dirs: list[str] = []
            for d in sorted(dirnames):
                if d.startswith("."):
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
                    collected.append(str(cand.resolve()))
        if not collected:
            raise ParqDiffConfigError(f"Directory contains zero Parquet files: {raw!r}")
        canonical = tuple(sorted(set(collected)))
        total_bytes, digest = _compute_manifest_digest(canonical, None)
        return ResolvedDataset(
            raw_spec=raw,
            display_name=p.name + "/",
            format="parquet",
            files=canonical,
            table_name=None,
            total_bytes=total_bytes,
            content_sha256=digest,
        )

    if p.exists() and p.is_file():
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
        total_bytes, digest = _compute_manifest_digest(canonical, table_name)
        disp = f"{p.name}::{table_name}" if table_name else p.name
        return ResolvedDataset(
            raw_spec=raw,
            display_name=disp,
            format=fmt,
            files=canonical,
            table_name=table_name,
            total_bytes=total_bytes,
            content_sha256=digest,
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
            file_paths.append(resolved_mp)
        if not file_paths:
            raise ParqDiffConfigError(f"Glob pattern matched zero files: {raw!r}")
        formats = {_infer_format_from_ext(fp) for fp in file_paths}
        if len(formats) != 1 or "duckdb" in formats:
            raise ParqDiffConfigError(
                f"Glob pattern {raw!r} matched mixed or unsupported formats: {sorted(formats)}"
            )
        fmt = next(iter(formats))
        canonical = tuple(sorted(set(str(fp) for fp in file_paths)))
        total_bytes, digest = _compute_manifest_digest(canonical, None)
        return ResolvedDataset(
            raw_spec=raw,
            display_name=raw,
            format=fmt,
            files=canonical,
            table_name=None,
            total_bytes=total_bytes,
            content_sha256=digest,
        )

    raise ParqDiffConfigError(f"Dataset file not found: {raw!r}")


def _sql_string_literal(val: str) -> str:
    if "\x00" in val:
        raise ParqDiffConfigError("String literal must not contain NUL bytes")
    return "'" + val.replace("'", "''") + "'"


def _sql_string_list_literal(items: tuple[str, ...]) -> str:
    return "[" + ", ".join(_sql_string_literal(x) for x in items) + "]"


def _create_dataset_view(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
    ds: ResolvedDataset,
    attached_dbs: dict[str, str],
) -> None:
    qv = quote_ident(view_name)
    files_lit = _sql_string_list_literal(ds.files)
    if ds.format == "parquet":
        sql = f"CREATE TEMP VIEW {qv} AS SELECT * FROM read_parquet({files_lit}, union_by_name=true)"  # nosec B608
        con.execute(sql)
    elif ds.format == "csv":
        sql = f"CREATE TEMP VIEW {qv} AS SELECT * FROM read_csv({files_lit}, auto_detect=true, union_by_name=true)"  # nosec B608
        con.execute(sql)
    elif ds.format == "tsv":
        sql = f"CREATE TEMP VIEW {qv} AS SELECT * FROM read_csv({files_lit}, delim=e'\\t', auto_detect=true, union_by_name=true)"  # nosec B608
        con.execute(sql)
    elif ds.format == "json":
        sql = f"CREATE TEMP VIEW {qv} AS SELECT * FROM read_json_auto({files_lit}, union_by_name=true)"  # nosec B608
        con.execute(sql)
    elif ds.format == "duckdb":
        if ds.table_name is None:
            raise ParqDiffConfigError("Missing table_name for DuckDB dataset")
        db_file = ds.files[0]
        if db_file in attached_dbs:
            db_alias = attached_dbs[db_file]
        else:
            db_alias = f"_ext_db_{len(attached_dbs)}"
            con.execute(f"ATTACH {_sql_string_literal(db_file)} AS {quote_ident(db_alias)} (READ_ONLY)")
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


def open_sandboxed_diff_session(
    baseline: ResolvedDataset,
    candidate: ResolvedDataset | None = None,
) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB session locked strictly to the resolved input file paths."""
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

    con = duckdb.connect(
        ":memory:",
        config={
            "autoload_known_extensions": False,
            "autoinstall_known_extensions": False,
        },
    )
    try:
        # Lock timezone (UTC determinism + zero OS TZ leak) and filesystem sandbox BEFORE any ATTACH or VIEW bind!
        con.execute("SET TimeZone = 'UTC'")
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
    return con
