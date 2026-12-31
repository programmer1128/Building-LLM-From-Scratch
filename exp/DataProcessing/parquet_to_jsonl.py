#!/usr/bin/env python3
"""
Stream and filter Parquet dataset shards into JSONL compatible with JsonlReader.

Why Python + DuckDB instead of native C++ Arrow/Parquet?
DuckDB executes Parquet decoding (row-group pruning, column projection,
Snappy/Zstd/GZIP/LZ4 decompression, and SQL predicate pushdown) inside its
multi-threaded vectorized C++ engine while keeping the core C++ repository
free of heavy Apache Arrow / Thrift build dependencies.

Typical pretraining corpus pipeline:
  Hugging Face Parquet shards (FineWeb-Edu, DCLM-edu, Stack-Edu, FineMath,
  MegaMath, Cosmopedia v2, FineWiki, FinePDFs)
    -> parquet_to_jsonl.py  (schema check, quality/language/length filtering)
    -> filtered .jsonl (or .jsonl.zst archival copy)
    -> C++ JsonlReader (simdjson) -> BPE Tokenizer -> uint16_t binary shards

Presets (aligned with the Stage 1 Stable / Stage 2 Decay corpus strategy):
  - generic         : no preset filter (you choose columns/thresholds)
  - fineweb-edu     : text column 'text', optional score column 'score'
  - dclm-edu-s2     : tighter decay threshold (score > 3.2)
  - stack-edu       : code filter for python, java, cpp (language column 'lang')
  - finemath-s2     : tighter decay threshold (score > 4.1)
  - finepdfs-s2     : tighter decay threshold (score > 2.1)

Preset column names are defaults only; override them with --text-column,
--score-column, --language-column, or --source-column whenever an upstream
Hugging Face dataset uses different field names. Use --inspect-schema first on
any new dataset.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import glob
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, BinaryIO, Sequence

try:
    import duckdb
except ImportError as exc:
    raise SystemExit(
        "duckdb is required for parquet_to_jsonl.py. "
        "Run with a Python interpreter that has duckdb installed "
        "(e.g. `python3` or install via `pip install duckdb`)."
    ) from exc


# Optional preset defaults matching the curated 20B-token corpus mix and
# Stage 2 tighter decay quality thresholds. None disables a threshold.
PRESETS: dict[str, dict[str, Any]] = {
    "generic": {},
    "fineweb-edu": {
        "text_column": "text",
        "source_column": "url",
        "score_column": "score",
    },
    "dclm-edu-s2": {
        "text_column": "text",
        "source_column": "url",
        "score_column": "score",
        "min_score": 3.2,
    },
    "stack-edu": {
        "text_column": "text",
        "source_column": "repo_name",
        "language_column": "lang",
        "languages": ["python", "java", "cpp", "c++"],
    },
    "finemath-s2": {
        "text_column": "text",
        "source_column": "url",
        "score_column": "score",
        "min_score": 4.1,
    },
    "finepdfs-s2": {
        "text_column": "text",
        "source_column": "url",
        "score_column": "score",
        "min_score": 2.1,
    },
}


@dataclass
class ConversionStats:
    """Summary metrics recorded for reproducible dataset builds."""

    input_files: int = 0
    rows_matched: int = 0
    rows_emitted: int = 0
    skipped_empty: int = 0
    skipped_invalid_utf8: int = 0
    skipped_length: int = 0
    output_bytes_uncompressed: int = 0
    output_sha256_uncompressed: str = ""
    elapsed_seconds: float = 0.0
    rows_per_second: float = 0.0
    mb_per_second_uncompressed: float = 0.0


def quote_ident(identifier: str) -> str:
    """Safely double-quote a SQL column identifier for DuckDB."""
    if not identifier or "\x00" in identifier:
        raise ValueError(f"Invalid SQL identifier: {identifier!r}")
    return '"' + identifier.replace('"', '""') + '"'


def resolve_input_files(inputs: Sequence[str]) -> list[str]:
    """
    Expand file paths, directories, and glob patterns into a sorted,
    deduplicated list of .parquet files for deterministic traversal.
    """
    resolved: set[str] = set()
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            for match in path.rglob("*.parquet"):
                if match.is_file():
                    resolved.add(str(match.resolve()))
        elif path.is_file():
            resolved.add(str(path.resolve()))
        else:
            matches = glob.glob(raw, recursive=True)
            if not matches:
                raise FileNotFoundError(f"Input path or glob matched no files: {raw}")
            for match_str in matches:
                match = Path(match_str)
                if match.is_file():
                    resolved.add(str(match.resolve()))

    if not resolved:
        raise FileNotFoundError(f"No .parquet files found in inputs: {list(inputs)}")

    return sorted(resolved)


def get_parquet_schema(
    con: duckdb.DuckDBPyConnection, files: Sequence[str]
) -> list[tuple[str, str]]:
    """Return [(column_name, duckdb_type), ...] from the Parquet schema."""
    rows = con.execute(
        "DESCRIBE SELECT * FROM read_parquet(?, union_by_name=true)", [list(files)]
    ).fetchall()
    return [(str(r[0]), str(r[1])) for r in rows]


def inspect_schema(
    files: Sequence[str], memory_limit: str | None = None, threads: int | None = None
) -> dict[str, Any]:
    """Inspect schema columns, types, and total row count without reading payloads."""
    con = open_connection(memory_limit=memory_limit, threads=threads)
    try:
        schema = get_parquet_schema(con, files)
        row_count = int(
            con.execute(
                "SELECT count(*) FROM read_parquet(?, union_by_name=true)", [list(files)]
            ).fetchone()[0]
        )
        return {
            "files": len(files),
            "row_count": row_count,
            "columns": [{"name": name, "type": dtype} for name, dtype in schema],
        }
    finally:
        con.close()


def open_connection(
    memory_limit: str | None = None, threads: int | None = None
) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB connection with optional resource bounds."""
    con = duckdb.connect(database=":memory:")
    if memory_limit:
        con.execute(f"SET memory_limit = ?", [memory_limit])
    if threads is not None:
        if threads <= 0:
            con.close()
            raise ValueError("--threads must be a positive integer")
        con.execute("SET threads = ?", [threads])
    return con


def _open_output_stream(temp_path: Path, zstd_level: int) -> tuple[BinaryIO, Any | None]:
    """
    Open the output binary writer. Uses Zstandard streaming when temp_path's
    final logical target ends with '.zst'.
    """
    raw_file = temp_path.open("wb")
    if temp_path.name.endswith(".zst.tmp"):
        try:
            import zstandard
        except ImportError as exc:
            raw_file.close()
            raise SystemExit(
                "zstandard is required to write .zst outputs. "
                "Install it or write plain .jsonl for direct C++ JsonlReader ingestion."
            ) from exc
        compressor = zstandard.ZstdCompressor(level=zstd_level)
        stream = compressor.stream_writer(raw_file, closefd=True)
        return stream, raw_file
    return raw_file, None


def convert_parquet_to_jsonl(
    *,
    inputs: Sequence[str],
    output_path: str | Path,
    text_column: str = "text",
    source_column: str | None = None,
    require_source_column: bool = True,
    score_column: str | None = None,
    min_score: float | None = None,
    strict_gt_score: bool = False,
    language_column: str | None = None,
    languages: Sequence[str] | None = None,
    min_chars: int = 0,
    max_chars: int | None = None,
    where_sql: str | None = None,
    skip_empty: bool = True,
    limit: int | None = None,
    fetch_batch_size: int = 8192,
    memory_limit: str | None = None,
    threads: int | None = None,
    zstd_level: int = 3,
    emit_file_as_source: bool = False,
) -> ConversionStats:
    """
    Stream rows from one or more Parquet files into an atomic JSONL (or
    JSONL.zst) output file compatible with exp/DataProcessing/JsonlReader.

    Quality, language, and length predicates are pushed down into DuckDB's C++
    Parquet scanner whenever possible so filtered-out row groups and unused
    columns are never decoded into Python memory.
    """
    if fetch_batch_size <= 0:
        raise ValueError("fetch_batch_size must be positive")
    if min_chars < 0:
        raise ValueError("min_chars cannot be negative")
    if max_chars is not None and max_chars < min_chars:
        raise ValueError("max_chars cannot be smaller than min_chars")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")

    files = resolve_input_files(inputs)
    final_path = Path(output_path)
    if not final_path.name:
        raise ValueError("output_path must include a filename")
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = Path(str(final_path) + ".tmp")

    con = open_connection(memory_limit=memory_limit, threads=threads)
    stats = ConversionStats(input_files=len(files))
    start_time = time.perf_counter()

    try:
        schema = get_parquet_schema(con, files)
        available_cols = {name for name, _ in schema}

        def require_column(col: str, role: str) -> None:
            if col not in available_cols:
                cols_list = ", ".join(sorted(available_cols))
                raise KeyError(
                    f"{role} column {col!r} not found in Parquet schema. "
                    f"Available columns: [{cols_list}]"
                )

        require_column(text_column, "text")
        if source_column is not None:
            if require_source_column:
                require_column(source_column, "source")
            elif source_column not in available_cols:
                source_column = None
        if min_score is not None:
            if not score_column:
                raise ValueError("--min-score requires --score-column")
            require_column(score_column, "score")
        if languages:
            if not language_column:
                raise ValueError("--languages requires --language-column")
            require_column(language_column, "language")

        # Project only the columns needed for output (column pruning).
        select_exprs = [f"{quote_ident(text_column)}"]
        if source_column is not None:
            select_exprs.append(f"{quote_ident(source_column)}")
        elif emit_file_as_source:
            select_exprs.append("filename")
        else:
            select_exprs.append("NULL")

        # Build SQL predicates pushed down into DuckDB's C++ Parquet scanner.
        where_clauses: list[str] = [f"{quote_ident(text_column)} IS NOT NULL"]
        params: list[Any] = [files]

        if min_score is not None and score_column is not None:
            op = ">" if strict_gt_score else ">="
            where_clauses.append(f"{quote_ident(score_column)} {op} ?")
            params.append(float(min_score))

        if languages and language_column is not None:
            norm_langs = [lang.strip().lower() for lang in languages if lang.strip()]
            if not norm_langs:
                raise ValueError("--languages contained no valid language names")
            placeholders = ", ".join("?" for _ in norm_langs)
            where_clauses.append(
                f"lower(trim(CAST({quote_ident(language_column)} AS VARCHAR))) IN ({placeholders})"
            )
            params.extend(norm_langs)

        if where_sql:
            where_clauses.append(f"({where_sql})")

        sql = (
            f"SELECT {', '.join(select_exprs)} "
            f"FROM read_parquet(?, union_by_name=true, filename=true) "
            f"WHERE {' AND '.join(where_clauses)}"
        )
        if limit is not None:
            # Note: LIMIT applies after SQL filters so smoke tests yield up to `limit` rows.
            sql += " LIMIT ?"
            params.append(int(limit))

        cursor = con.execute(sql, params)
        hasher = hashlib.sha256()

        writer, raw_file = _open_output_stream(temp_path, zstd_level=zstd_level)
        try:
            while True:
                batch = cursor.fetchmany(fetch_batch_size)
                if not batch:
                    break

                lines_buf: list[bytes] = []
                for text_val, source_val in batch:
                    stats.rows_matched += 1

                    # Ensure extracted text is a string (defends against unusual schemas).
                    if not isinstance(text_val, str):
                        text_val = str(text_val)

                    if skip_empty and not text_val.strip():
                        stats.skipped_empty += 1
                        continue

                    text_len = len(text_val)
                    if text_len < min_chars or (max_chars is not None and text_len > max_chars):
                        stats.skipped_length += 1
                        continue

                    record: dict[str, str] = {"text": text_val}
                    if source_val is not None:
                        source_str = source_val if isinstance(source_val, str) else str(source_val)
                        if source_str:
                            record["source"] = source_str

                    try:
                        # ensure_ascii=False keeps UTF-8 compact and fast for simdjson.
                        encoded = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
                    except UnicodeEncodeError:
                        # Reject lone UTF-16 surrogates so downstream simdjson never fails.
                        stats.skipped_invalid_utf8 += 1
                        continue

                    lines_buf.append(encoded)
                    stats.rows_emitted += 1

                if lines_buf:
                    chunk = b"".join(lines_buf)
                    writer.write(chunk)
                    hasher.update(chunk)
                    stats.output_bytes_uncompressed += len(chunk)

            writer.flush()
        except Exception:
            writer.close()
            if raw_file is not None and not raw_file.closed:
                raw_file.close()
            if temp_path.exists():
                temp_path.unlink()
            raise
        else:
            writer.close()
            if raw_file is not None and not raw_file.closed:
                raw_file.close()

        os.replace(temp_path, final_path)
        elapsed = max(time.perf_counter() - start_time, 1e-9)
        stats.elapsed_seconds = elapsed
        stats.rows_per_second = stats.rows_emitted / elapsed
        stats.mb_per_second_uncompressed = (
            stats.output_bytes_uncompressed / (1024.0 * 1024.0)
        ) / elapsed
        stats.output_sha256_uncompressed = hasher.hexdigest()
        return stats
    finally:
        con.close()


def _apply_preset(args: argparse.Namespace) -> bool:
    """Apply preset defaults; returns True if source_column came from the preset."""
    preset = PRESETS[args.preset]
    source_from_preset = False
    if args.text_column is None:
        args.text_column = preset.get("text_column", "text")
    if args.source_column is None and "source_column" in preset:
        args.source_column = preset["source_column"]
        source_from_preset = True
    if args.score_column is None:
        args.score_column = preset.get("score_column")
    if args.min_score is None:
        args.min_score = preset.get("min_score")
    if args.language_column is None:
        args.language_column = preset.get("language_column")
    if args.languages is None and "languages" in preset:
        args.languages = ",".join(preset["languages"])
    return source_from_preset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert and filter Parquet shards into JsonlReader-compatible JSONL "
            "(or .jsonl.zst) using DuckDB's C++ Parquet engine."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input .parquet file(s), directories, or glob patterns.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output .jsonl or .jsonl.zst path (required unless --inspect-schema).",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="generic",
        help="Corpus preset supplying default column names and Stage 2 thresholds.",
    )
    parser.add_argument(
        "--inspect-schema",
        action="store_true",
        help="Print Parquet schema columns, types, and row count as JSON, then exit.",
    )
    parser.add_argument("--text-column", default=None, help="Column containing raw text.")
    parser.add_argument(
        "--source-column",
        default=None,
        help="Optional column written into JSONL 'source' field.",
    )
    parser.add_argument(
        "--emit-file-as-source",
        action="store_true",
        help="When --source-column is unset, write the source Parquet filename into 'source'.",
    )
    parser.add_argument(
        "--score-column",
        default=None,
        help="Numeric quality-score column used with --min-score.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Filter rows by score >= min_score (or > when --strict-gt-score is set).",
    )
    parser.add_argument(
        "--strict-gt-score",
        action="store_true",
        help="Use '>' instead of '>=' for --min-score (e.g. DCLM-edu > 3.2).",
    )
    parser.add_argument(
        "--language-column",
        default=None,
        help="Language column used with --languages (e.g. Stack-Edu 'lang').",
    )
    parser.add_argument(
        "--languages",
        default=None,
        help="Comma-separated case-insensitive language allowlist (e.g. python,java,cpp).",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=0,
        help="Minimum character count for emitted text.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Maximum character count for emitted text.",
    )
    parser.add_argument(
        "--where",
        default=None,
        help="Optional raw SQL predicate appended to WHERE (trusted local input).",
    )
    parser.add_argument(
        "--keep-empty",
        action="store_true",
        help="Keep empty / whitespace-only text records instead of skipping them.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of SQL-matched rows to emit (useful for smoke tests).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8192,
        help="Rows fetched per DuckDB streaming batch (default: 8192).",
    )
    parser.add_argument(
        "--memory-limit",
        default=None,
        help="Optional DuckDB memory limit (e.g. '4GB').",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional DuckDB worker thread count.",
    )
    parser.add_argument(
        "--zstd-level",
        type=int,
        default=3,
        help="Zstandard compression level when output ends with '.zst' (default: 3).",
    )
    parser.add_argument(
        "--stats-out",
        default=None,
        help="Optional path to write ConversionStats as JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    source_from_preset = _apply_preset(args)

    if args.inspect_schema:
        files = resolve_input_files(args.inputs)
        info = inspect_schema(files, memory_limit=args.memory_limit, threads=args.threads)
        print(json.dumps(info, indent=2))
        return 0

    if not args.output:
        parser.error("--output is required unless --inspect-schema is used")

    languages = (
        [item.strip() for item in args.languages.split(",") if item.strip()]
        if args.languages
        else None
    )

    # Apply strict '>' automatically for Stage 2 presets when user did not override.
    strict_gt = args.strict_gt_score or args.preset in {
        "dclm-edu-s2",
        "finemath-s2",
        "finepdfs-s2",
    }

    stats = convert_parquet_to_jsonl(
        inputs=args.inputs,
        output_path=args.output,
        text_column=args.text_column,
        source_column=args.source_column,
        require_source_column=not source_from_preset,
        score_column=args.score_column,
        min_score=args.min_score,
        strict_gt_score=strict_gt,
        language_column=args.language_column,
        languages=languages,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        where_sql=args.where,
        skip_empty=not args.keep_empty,
        limit=args.limit,
        fetch_batch_size=args.batch_size,
        memory_limit=args.memory_limit,
        threads=args.threads,
        zstd_level=args.zstd_level,
        emit_file_as_source=args.emit_file_as_source,
    )

    summary = json.dumps(asdict(stats), indent=2)
    if args.stats_out:
        stats_path = Path(args.stats_out)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
