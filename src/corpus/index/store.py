"""Dual PostgreSQL 18 (pgvector HNSW / DOUBLE PRECISION[] fallback) and local warehouse persistence."""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from corpus.config import EMBED_DIM
from corpus.governance.chunking import ChunkRecord

HNSW_BULK_REBUILD_THRESHOLD = 5000
HNSW_PARALLEL_BUILD_THRESHOLD = 50000
COPY_BATCH_SIZE = 10000


@dataclass
class BackendCapabilities:
    adapter: str  # "pgvector_hnsw" | "postgres_array_fallback" | "local_warehouse"
    pg_version: str | None = None
    has_vector: bool = False
    has_pg_trgm: bool = False
    degraded_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "pg_version": self.pg_version,
            "has_vector": self.has_vector,
            "has_pg_trgm": self.has_pg_trgm,
            "degraded_reason": self.degraded_reason,
        }


@dataclass
class SnapshotState:
    snapshot_id: str
    parent_snapshot_id: str | None
    batch_id: str
    mode: str
    model_id: str
    status: str
    adapter: str
    created_at: str
    manifest: dict[str, Any]
    retrieval_config: dict[str, Any]
    incremental_summary: dict[str, Any] = field(default_factory=dict)


class LocalWarehouseStore:
    """File-backed local store (for zero-PG unit tests & fallback) with embedding cache, tombstones, and rollback."""

    def __init__(self, warehouse_dir: Path) -> None:
        self.warehouse_dir = warehouse_dir
        self.warehouse_dir.mkdir(parents=True, exist_ok=True)
        self._state_path = self.warehouse_dir / "store_state.json"
        self._embed_dir = self.warehouse_dir / "embedding_cache"
        self._embed_dir.mkdir(parents=True, exist_ok=True)
        self._state = self._load_state()
        self.capabilities = BackendCapabilities(
            adapter="local_warehouse",
            pg_version=None,
            has_vector=False,
            has_pg_trgm=False,
            degraded_reason="DATABASE_URL not configured; using local Parquet/NumPy warehouse store",
        )

    def _load_state(self) -> dict[str, Any]:
        if self._state_path.exists():
            return json.loads(self._state_path.read_text(encoding="utf-8"))
        return {
            "active_snapshot_id": None,
            "previous_snapshot_id": None,
            "snapshots": {},
            "snapshot_order": [],
            "membership": {},  # snapshot_id -> {corpus_version: {active: [...], tombstones: [...]}}
            "eval_runs": {},
        }

    def _save_state(self) -> None:
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._state, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self._state_path)

    def migrate(self, sql_dir: Path | None = None) -> BackendCapabilities:
        return self.capabilities

    def _cache_paths(self, model_id: str) -> tuple[Path, Path]:
        return (
            self._embed_dir / f"{model_id}_index.json",
            self._embed_dir / f"{model_id}_vectors.npy",
        )

    def get_cached_embeddings(
        self,
        model_id: str,
        content_hashes: list[str],
    ) -> dict[str, np.ndarray]:
        idx_path, vec_path = self._cache_paths(model_id)
        if not idx_path.exists() or not vec_path.exists():
            return {}
        sha_to_row: dict[str, int] = json.loads(idx_path.read_text(encoding="utf-8"))
        mat = np.load(vec_path, mmap_mode="r")
        found: dict[str, np.ndarray] = {}
        for sha in content_hashes:
            row = sha_to_row.get(sha)
            if row is not None:
                found[sha] = np.array(mat[row], dtype=np.float32, copy=True)
        return found

    def upsert_embeddings(
        self,
        model_id: str,
        new_embeddings: dict[str, np.ndarray],
    ) -> int:
        if not new_embeddings:
            return 0
        idx_path, vec_path = self._cache_paths(model_id)
        if idx_path.exists() and vec_path.exists():
            sha_to_row: dict[str, int] = json.loads(idx_path.read_text(encoding="utf-8"))
            existing = np.load(vec_path)
        else:
            sha_to_row = {}
            existing = np.zeros((0, EMBED_DIM), dtype=np.float32)

        to_add_shas = [sha for sha in sorted(new_embeddings.keys()) if sha not in sha_to_row]
        if not to_add_shas:
            return 0

        new_mat = np.stack([np.asarray(new_embeddings[s], dtype=np.float32) for s in to_add_shas], axis=0)
        if not np.all(np.isfinite(new_mat)):
            raise ValueError("Refusing to store non-finite embedding vector.")
        start_row = existing.shape[0]
        for offset, sha in enumerate(to_add_shas):
            sha_to_row[sha] = start_row + offset
        combined = np.vstack([existing, new_mat]) if existing.shape[0] > 0 else new_mat

        tmp_vec = self._embed_dir / f"{model_id}_vectors.tmp.npy"
        np.save(tmp_vec, combined)
        os.replace(tmp_vec, vec_path)

        tmp_idx = self._embed_dir / f"{model_id}_index.tmp.json"
        tmp_idx.write_text(json.dumps(sha_to_row), encoding="utf-8")
        os.replace(tmp_idx, idx_path)
        return len(to_add_shas)

    def get_active_snapshot_id(self) -> str | None:
        return self._state.get("active_snapshot_id")

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        return self._state["snapshots"].get(snapshot_id)

    def get_active_chunk_ids(self, snapshot_id: str, corpus_version: str) -> set[str]:
        m = self._state["membership"].get(snapshot_id, {}).get(corpus_version, {})
        return set(m.get("active", []))

    def get_tombstone_chunk_ids(self, snapshot_id: str, corpus_version: str) -> set[str]:
        m = self._state["membership"].get(snapshot_id, {}).get(corpus_version, {})
        return set(m.get("tombstones", []))

    def publish_snapshot(
        self,
        snapshot_id: str,
        parent_snapshot_id: str | None,
        batch_id: str,
        mode: str,
        model_id: str,
        manifest: dict[str, Any],
        retrieval_config: dict[str, Any],
        raw_chunks: list[ChunkRecord],
        curated_chunks: list[ChunkRecord],
        embeddings_by_sha: dict[str, np.ndarray],
        incremental_summary: dict[str, Any],
    ) -> dict[str, Any]:
        prev_active = self._state.get("active_snapshot_id")
        # Compute tombstones relative to parent snapshot (disappeared chunk_ids)
        membership_entry: dict[str, dict[str, list[str]]] = {}
        for view, chunks in (("v1_raw", raw_chunks), ("v2_curated", curated_chunks)):
            new_ids = [c.chunk_id for c in chunks]
            new_set = set(new_ids)
            prev_ids = self.get_active_chunk_ids(parent_snapshot_id, view) if parent_snapshot_id else set()
            tombstones = sorted(prev_ids - new_set)
            membership_entry[view] = {"active": new_ids, "tombstones": tombstones}

        created_at = datetime.now(timezone.utc).isoformat()
        if prev_active and prev_active in self._state["snapshots"] and prev_active != snapshot_id:
            self._state["snapshots"][prev_active]["status"] = "superseded"

        snap_record = {
            "snapshot_id": snapshot_id,
            "parent_snapshot_id": parent_snapshot_id,
            "batch_id": batch_id,
            "mode": mode,
            "model_id": model_id,
            "status": "active",
            "adapter": self.capabilities.adapter,
            "created_at": created_at,
            "manifest": manifest,
            "retrieval_config": retrieval_config,
            "incremental_summary": incremental_summary,
        }
        self._state["snapshots"][snapshot_id] = snap_record
        if snapshot_id not in self._state["snapshot_order"]:
            self._state["snapshot_order"].append(snapshot_id)
        self._state["membership"][snapshot_id] = membership_entry
        if prev_active != snapshot_id:
            self._state["previous_snapshot_id"] = prev_active
        self._state["active_snapshot_id"] = snapshot_id
        self._save_state()
        return snap_record

    def rollback_snapshot(self, target_snapshot_id: str) -> dict[str, Any]:
        if target_snapshot_id not in self._state["snapshots"]:
            raise KeyError(f"Target snapshot '{target_snapshot_id}' not found.")
        # Validate both view manifests exist if persisted
        snap_dir = self.warehouse_dir / target_snapshot_id
        for view in ("v1_raw", "v2_curated"):
            manifest_file = snap_dir / view / "manifest.json"
            if snap_dir.exists() and not manifest_file.exists():
                raise FileNotFoundError(f"Missing manifest for {target_snapshot_id}/{view}; rollback aborted.")

        current = self._state.get("active_snapshot_id")
        if current and current != target_snapshot_id and current in self._state["snapshots"]:
            self._state["snapshots"][current]["status"] = "rolled_back"

        self._state["previous_snapshot_id"] = current
        self._state["active_snapshot_id"] = target_snapshot_id
        self._state["snapshots"][target_snapshot_id]["status"] = "active"
        self._save_state()
        return self._state["snapshots"][target_snapshot_id]

    def list_snapshots(self, cursor: str | None = None, limit: int = 20) -> tuple[list[dict[str, Any]], str | None]:
        order = list(reversed(self._state.get("snapshot_order", [])))
        start_idx = 0
        if cursor:
            try:
                start_idx = order.index(cursor) + 1
            except ValueError:
                start_idx = 0
        page_ids = order[start_idx : start_idx + limit]
        items = [self._state["snapshots"][sid] for sid in page_ids if sid in self._state["snapshots"]]
        next_cursor = page_ids[-1] if (start_idx + limit) < len(order) and page_ids else None
        return items, next_cursor

    def save_eval_run(self, eval_run_id: str, snapshot_id: str, report: dict[str, Any]) -> None:
        self._state["eval_runs"][eval_run_id] = {
            "eval_run_id": eval_run_id,
            "snapshot_id": snapshot_id,
            "status": report.get("status", "completed"),
            "report": report,
        }
        self._save_state()

    def get_eval_run(self, snapshot_id: str, eval_run_id: str | None = None) -> dict[str, Any] | None:
        runs = self._state.get("eval_runs", {})
        if eval_run_id:
            entry = runs.get(eval_run_id)
            if entry and entry.get("snapshot_id") == snapshot_id:
                return entry
            return None
        # Return latest matching snapshot_id ONLY (never borrow from another snapshot!)
        matching = [r for r in runs.values() if r.get("snapshot_id") == snapshot_id]
        return matching[-1] if matching else None


class PostgresCorpusStore(LocalWarehouseStore):
    """PostgreSQL 18 dual-adapter store (pgvector HNSW OR DOUBLE PRECISION[] fallback).

    Extends LocalWarehouseStore so local Parquet/NPZ warehouse artifacts remain synchronized
    with PostgreSQL tables while PostgreSQL holds authoritative metadata, embeddings, membership,
    tombstones, atomic release pointers, and eval_pairs.
    """

    def __init__(self, database_url: str, warehouse_dir: Path) -> None:
        super().__init__(warehouse_dir=warehouse_dir)
        self.database_url = database_url
        self.last_bulk_timings: dict[str, float] = {}
        self.capabilities = BackendCapabilities(
            adapter="postgres_array_fallback",
            pg_version=None,
            has_vector=False,
            has_pg_trgm=False,
            degraded_reason="Not yet probed; run migrate() to probe PostgreSQL 18 extensions",
        )

    @staticmethod
    def _log_progress(msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        print(f"[{ts} UTC] [pg-store] {msg}", file=sys.stderr, flush=True)

    @staticmethod
    def _copy_rows(
        cur: Any,
        table_name: str,
        columns: tuple[str, ...],
        rows: list[tuple[Any, ...]],
        batch_size: int = COPY_BATCH_SIZE,
    ) -> None:
        """Bulk-load non-null rows into a table/TEMP TABLE via PostgreSQL COPY FROM STDIN (CSV).

        Strips embedded NUL bytes (``\\x00``) from string values because PostgreSQL UTF-8
        ``TEXT`` columns reject ``0x00`` (e.g. intentionally corrupted raw records in ``v1_raw``).
        """
        if not rows:
            return
        cols_sql = ", ".join(columns)
        copy_sql = f"COPY {table_name} ({cols_sql}) FROM STDIN WITH (FORMAT csv)"
        for start in range(0, len(rows), batch_size):
            buf = io.StringIO()
            writer = csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\n")
            writer.writerows(
                [v.replace("\x00", "") if isinstance(v, str) and "\x00" in v else v for v in row]
                for row in rows[start : start + batch_size]
            )
            buf.seek(0)
            cur.copy_expert(copy_sql, buf)

    def _connect(self):
        import psycopg2

        return psycopg2.connect(self.database_url)

    def _probe_extension(self, ext_name: str) -> tuple[bool, str | None]:
        """Try enabling an extension in an isolated transaction; rollback cleanly on failure."""
        conn = self._connect()
        try:
            conn.autocommit = False
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = %s)",
                    (ext_name,),
                )
                if cur.fetchone()[0]:
                    conn.commit()
                    return True, None
                try:
                    cur.execute(f"CREATE EXTENSION IF NOT EXISTS {ext_name}")
                    conn.commit()
                    return True, None
                except Exception as exc:
                    conn.rollback()
                    return False, f"{ext_name} unavailable: {type(exc).__name__}"
        finally:
            conn.close()

    def migrate(self, sql_dir: Path | None = None) -> BackendCapabilities:
        """Probe PostgreSQL 18 extensions in isolated transactions and run compatible migrations."""
        if sql_dir is None:
            sql_dir = Path(__file__).resolve().parents[3] / "sql"

        # 1. Server version + base schema in its own transaction
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SHOW server_version")
                pg_ver = str(cur.fetchone()[0])
                base_sql = (sql_dir / "001_base_schema.sql").read_text(encoding="utf-8")
                cur.execute(base_sql)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        # 2. Isolated probes for vector and pg_trgm
        has_vector, vec_err = self._probe_extension("vector")
        has_trgm, trgm_err = self._probe_extension("pg_trgm")

        # 3. Apply backend-appropriate DDL ONLY (never run vector(128) SQL when vector is absent!)
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                if has_vector:
                    cur.execute((sql_dir / "002_pgvector_hnsw.sql").read_text(encoding="utf-8"))
                else:
                    cur.execute((sql_dir / "003_fallback_array.sql").read_text(encoding="utf-8"))
                if has_trgm:
                    cur.execute((sql_dir / "004_pg_trgm_title.sql").read_text(encoding="utf-8"))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        degraded_parts: list[str] = []
        if not has_vector:
            degraded_parts.append(vec_err or "pgvector extension unavailable; using DOUBLE PRECISION[128] array backend")
        if not has_trgm:
            degraded_parts.append(trgm_err or "pg_trgm unavailable; title fuzzy auxiliary recall disabled")

        self.capabilities = BackendCapabilities(
            adapter="pgvector_hnsw" if has_vector else "postgres_array_fallback",
            pg_version=pg_ver,
            has_vector=has_vector,
            has_pg_trgm=has_trgm,
            degraded_reason="; ".join(degraded_parts) if degraded_parts else None,
        )
        return self.capabilities

    def get_cached_embeddings(
        self,
        model_id: str,
        content_hashes: list[str],
    ) -> dict[str, np.ndarray]:
        if not content_hashes:
            return {}
        col = "embedding_vec" if self.capabilities.has_vector else "embedding_arr"
        found: dict[str, np.ndarray] = {}
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                # Batch lookup in chunks of 5000 hashes
                for i in range(0, len(content_hashes), 5000):
                    batch = content_hashes[i : i + 5000]
                    cur.execute(
                        f"SELECT content_sha256, {col} FROM rag.embeddings "
                        f"WHERE model_id = %s AND content_sha256 = ANY(%s) AND {col} IS NOT NULL",
                        (model_id, batch),
                    )
                    for sha, raw_vec in cur.fetchall():
                        if isinstance(raw_vec, str):
                            found[sha] = np.fromstring(raw_vec.strip("[]"), sep=",", dtype=np.float32)
                        else:
                            found[sha] = np.asarray(raw_vec, dtype=np.float32)
        finally:
            conn.close()
        return found

    def upsert_embeddings(
        self,
        model_id: str,
        new_embeddings: dict[str, np.ndarray],
    ) -> int:
        if not new_embeddings:
            return 0
        t0 = time.perf_counter()

        # Validate finiteness before DB write
        rows: list[tuple[Any, ...]] = []
        for sha in sorted(new_embeddings.keys()):
            vec = np.asarray(new_embeddings[sha], dtype=np.float32)
            if vec.shape != (EMBED_DIM,) or not np.all(np.isfinite(vec)):
                raise ValueError(f"Invalid embedding vector for {sha}: shape={vec.shape}")
            is_zero = bool(np.linalg.norm(vec) < 1e-12)
            vals = vec.tolist()
            if self.capabilities.has_vector:
                vec_param = "[" + ",".join(f"{v:.7g}" for v in vals) + "]"
            else:
                vec_param = "{" + ",".join(f"{v:.7g}" for v in vals) + "}"
            rows.append((model_id, sha, EMBED_DIM, is_zero, vec_param))

        col = "embedding_vec" if self.capabilities.has_vector else "embedding_arr"
        col_type = f"vector({EMBED_DIM})" if self.capabilities.has_vector else "DOUBLE PRECISION[]"
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SET LOCAL work_mem = '128MB'")
                cur.execute(
                    f"""
                    CREATE TEMP TABLE _tmp_embeddings (
                        model_id TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        is_zero_vector BOOLEAN NOT NULL,
                        embedding_col {col_type} NOT NULL
                    ) ON COMMIT DROP
                    """
                )
                self._copy_rows(
                    cur,
                    "_tmp_embeddings",
                    ("model_id", "content_sha256", "dim", "is_zero_vector", "embedding_col"),
                    rows,
                )
                cur.execute(
                    f"""
                    INSERT INTO rag.embeddings (model_id, content_sha256, dim, is_zero_vector, {col})
                    SELECT model_id, content_sha256, dim, is_zero_vector, embedding_col
                    FROM _tmp_embeddings
                    ON CONFLICT (model_id, content_sha256) DO NOTHING
                    """
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        pg_sec = round(time.perf_counter() - t0, 4)
        self.last_bulk_timings["pg_upsert_embeddings_sec"] = pg_sec
        if len(rows) >= HNSW_BULK_REBUILD_THRESHOLD:
            self._log_progress(f"COPY+UPSERT rag.embeddings ({len(rows):,} vectors) in {pg_sec:.2f}s")

        # Keep local mirror updated as well
        super().upsert_embeddings(model_id, new_embeddings)
        return len(rows)

    def publish_snapshot(
        self,
        snapshot_id: str,
        parent_snapshot_id: str | None,
        batch_id: str,
        mode: str,
        model_id: str,
        manifest: dict[str, Any],
        retrieval_config: dict[str, Any],
        raw_chunks: list[ChunkRecord],
        curated_chunks: list[ChunkRecord],
        embeddings_by_sha: dict[str, np.ndarray],
        incremental_summary: dict[str, Any],
    ) -> dict[str, Any]:
        from psycopg2.extras import Json

        t_pub = time.perf_counter()
        timings: dict[str, float] = {}
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SET LOCAL work_mem = '128MB'")

                # 1. Insert or update snapshot row
                cur.execute(
                    """
                    INSERT INTO rag.snapshots
                      (snapshot_id, parent_snapshot_id, batch_id, mode, model_id,
                       manifest_json, retrieval_config, status, adapter)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, 'active', %s)
                    ON CONFLICT (snapshot_id) DO UPDATE
                      SET status = 'active',
                          manifest_json = EXCLUDED.manifest_json,
                          retrieval_config = EXCLUDED.retrieval_config,
                          adapter = EXCLUDED.adapter
                    """,
                    (
                        snapshot_id,
                        parent_snapshot_id,
                        batch_id,
                        mode,
                        model_id,
                        Json({**manifest, "incremental_summary": incremental_summary}),
                        Json(retrieval_config),
                        self.capabilities.adapter,
                    ),
                )

                # 2. Upsert chunks, membership, and native pgvector HNSW entries
                all_chunks = raw_chunks + curated_chunks
                skip_bulk_upsert = False
                if incremental_summary.get("is_idempotent_rerun"):
                    cur.execute(
                        """
                        SELECT COUNT(*) FROM rag.membership
                        WHERE snapshot_id = %s AND is_visible = TRUE AND is_tombstone = FALSE
                        """,
                        (snapshot_id,),
                    )
                    if int(cur.fetchone()[0]) == len(all_chunks):
                        skip_bulk_upsert = True

                inserted_vec_rows = 0
                if not skip_bulk_upsert:
                    is_large_batch = len(all_chunks) >= HNSW_BULK_REBUILD_THRESHOLD

                    # 2a. Bulk COPY rag.chunks via TEMP TABLE
                    t0 = time.perf_counter()
                    chunk_rows = [
                        (
                            c.chunk_id,
                            c.corpus_version,
                            c.doc_id,
                            c.canonical_doc_id,
                            c.ordinal,
                            c.char_start,
                            c.char_end,
                            c.hard_cut,
                            c.redacted_title,
                            c.redacted_text,
                            c.content_sha256,
                        )
                        for c in all_chunks
                    ]
                    cur.execute("CREATE TEMP TABLE _tmp_chunks (LIKE rag.chunks) ON COMMIT DROP")
                    self._copy_rows(
                        cur,
                        "_tmp_chunks",
                        (
                            "chunk_id",
                            "corpus_version",
                            "doc_id",
                            "canonical_doc_id",
                            "ordinal",
                            "char_start",
                            "char_end",
                            "hard_cut",
                            "redacted_title",
                            "redacted_text",
                            "content_sha256",
                        ),
                        chunk_rows,
                    )
                    deferred_trgm_build = False
                    if self.capabilities.has_pg_trgm and is_large_batch:
                        cur.execute(
                            """
                            SELECT COUNT(*) FROM _tmp_chunks t
                            WHERE NOT EXISTS (SELECT 1 FROM rag.chunks c WHERE c.chunk_id = t.chunk_id)
                            """
                        )
                        if int(cur.fetchone()[0]) >= HNSW_BULK_REBUILD_THRESHOLD:
                            cur.execute("DROP INDEX IF EXISTS rag.idx_rag_chunks_title_trgm")
                            deferred_trgm_build = True
                    cur.execute(
                        """
                        INSERT INTO rag.chunks
                          (chunk_id, corpus_version, doc_id, canonical_doc_id, ordinal,
                           char_start, char_end, hard_cut, redacted_title, redacted_text, content_sha256)
                        SELECT chunk_id, corpus_version, doc_id, canonical_doc_id, ordinal,
                               char_start, char_end, hard_cut, redacted_title, redacted_text, content_sha256
                        FROM _tmp_chunks
                        ON CONFLICT (chunk_id) DO NOTHING
                        """
                    )
                    if deferred_trgm_build:
                        trgm_mem = "1GB" if len(chunk_rows) >= HNSW_PARALLEL_BUILD_THRESHOLD else "64MB"
                        cur.execute(f"SET LOCAL maintenance_work_mem = '{trgm_mem}'")
                        cur.execute(
                            """
                            CREATE INDEX IF NOT EXISTS idx_rag_chunks_title_trgm
                                ON rag.chunks
                                USING gin (redacted_title gin_trgm_ops)
                            """
                        )
                    timings["pg_copy_chunks_sec"] = round(time.perf_counter() - t0, 4)
                    if is_large_batch:
                        self._log_progress(
                            f"COPY+INSERT rag.chunks ({len(chunk_rows):,} rows) in {timings['pg_copy_chunks_sec']:.2f}s"
                        )

                    # 2b. Bulk COPY rag.membership (active + tombstones) via TEMP TABLE
                    t0 = time.perf_counter()
                    mem_rows: list[tuple[Any, ...]] = []
                    for view, chunks in (("v1_raw", raw_chunks), ("v2_curated", curated_chunks)):
                        new_ids = {c.chunk_id for c in chunks}
                        prev_ids: set[str] = set()
                        if parent_snapshot_id:
                            cur.execute(
                                """
                                SELECT chunk_id FROM rag.membership
                                WHERE snapshot_id = %s AND corpus_version = %s
                                  AND is_visible = TRUE AND is_tombstone = FALSE
                                """,
                                (parent_snapshot_id, view),
                            )
                            prev_ids = {r[0] for r in cur.fetchall()}

                        mem_rows.extend((snapshot_id, view, cid, True, False) for cid in new_ids)
                        for tomb_cid in sorted(prev_ids - new_ids):
                            mem_rows.append((snapshot_id, view, tomb_cid, False, True))

                    cur.execute("CREATE TEMP TABLE _tmp_membership (LIKE rag.membership) ON COMMIT DROP")
                    self._copy_rows(
                        cur,
                        "_tmp_membership",
                        ("snapshot_id", "corpus_version", "chunk_id", "is_visible", "is_tombstone"),
                        mem_rows,
                    )
                    cur.execute(
                        """
                        INSERT INTO rag.membership
                          (snapshot_id, corpus_version, chunk_id, is_visible, is_tombstone)
                        SELECT snapshot_id, corpus_version, chunk_id, is_visible, is_tombstone
                        FROM _tmp_membership
                        ON CONFLICT (snapshot_id, corpus_version, chunk_id) DO NOTHING
                        """
                    )
                    timings["pg_copy_membership_sec"] = round(time.perf_counter() - t0, 4)
                    if is_large_batch:
                        self._log_progress(
                            f"COPY+INSERT rag.membership ({len(mem_rows):,} rows) in {timings['pg_copy_membership_sec']:.2f}s"
                        )

                    # 2c. Populate pgvector HNSW table; drop & parallel-rebuild HNSW only when >= 5,000 new vectors
                    if self.capabilities.has_vector:
                        t0 = time.perf_counter()
                        cur.execute(
                            """
                            CREATE TEMP TABLE _tmp_vec_entries ON COMMIT DROP AS
                            SELECT m.snapshot_id, m.corpus_version, m.chunk_id, e.model_id, e.embedding_vec
                            FROM rag.membership m
                            JOIN rag.chunks c ON c.chunk_id = m.chunk_id
                            JOIN rag.embeddings e
                              ON e.model_id = %s
                             AND e.content_sha256 = c.content_sha256
                            WHERE m.snapshot_id = %s
                              AND m.is_visible = TRUE
                              AND m.is_tombstone = FALSE
                              AND e.is_zero_vector = FALSE
                              AND e.embedding_vec IS NOT NULL
                              AND NOT EXISTS (
                                  SELECT 1 FROM rag.vector_index_entries v
                                  WHERE v.snapshot_id = m.snapshot_id
                                    AND v.corpus_version = m.corpus_version
                                    AND v.chunk_id = m.chunk_id
                              )
                            """,
                            (model_id, snapshot_id),
                        )
                        pending_vec_rows = max(0, cur.rowcount)
                        deferred_hnsw_build = pending_vec_rows >= HNSW_BULK_REBUILD_THRESHOLD

                        if pending_vec_rows > 0:
                            if deferred_hnsw_build:
                                cur.execute("DROP INDEX IF EXISTS rag.idx_rag_vec_hnsw_raw")
                                cur.execute("DROP INDEX IF EXISTS rag.idx_rag_vec_hnsw_curated")

                            cur.execute(
                                """
                                INSERT INTO rag.vector_index_entries
                                  (snapshot_id, corpus_version, chunk_id, model_id, embedding_vec)
                                SELECT snapshot_id, corpus_version, chunk_id, model_id, embedding_vec
                                FROM _tmp_vec_entries
                                ON CONFLICT (snapshot_id, corpus_version, chunk_id) DO UPDATE
                                  SET model_id = EXCLUDED.model_id,
                                      embedding_vec = EXCLUDED.embedding_vec
                                """
                            )
                            inserted_vec_rows = max(0, cur.rowcount)
                        timings["pg_insert_vector_entries_sec"] = round(time.perf_counter() - t0, 4)
                        if is_large_batch:
                            self._log_progress(
                                f"INSERT rag.vector_index_entries ({inserted_vec_rows:,} vectors, deferred_hnsw={deferred_hnsw_build}) "
                                f"in {timings['pg_insert_vector_entries_sec']:.2f}s"
                            )

                        if deferred_hnsw_build:
                            t_hnsw = time.perf_counter()
                            if pending_vec_rows >= HNSW_PARALLEL_BUILD_THRESHOLD:
                                cur.execute("SET LOCAL maintenance_work_mem = '1GB'")
                                cur.execute("SET LOCAL max_parallel_maintenance_workers = 4")
                            else:
                                cur.execute("SET LOCAL maintenance_work_mem = '64MB'")
                                cur.execute("SET LOCAL max_parallel_maintenance_workers = 0")
                            t_raw = time.perf_counter()
                            cur.execute(
                                """
                                CREATE INDEX idx_rag_vec_hnsw_raw
                                    ON rag.vector_index_entries
                                    USING hnsw (embedding_vec vector_cosine_ops)
                                    WITH (m = 16, ef_construction = 64)
                                    WHERE corpus_version = 'v1_raw'
                                """
                            )
                            timings["pg_hnsw_build_raw_sec"] = round(time.perf_counter() - t_raw, 4)
                            self._log_progress(
                                f"CREATE INDEX idx_rag_vec_hnsw_raw in {timings['pg_hnsw_build_raw_sec']:.2f}s"
                            )
                            t_cur = time.perf_counter()
                            cur.execute(
                                """
                                CREATE INDEX idx_rag_vec_hnsw_curated
                                    ON rag.vector_index_entries
                                    USING hnsw (embedding_vec vector_cosine_ops)
                                    WITH (m = 16, ef_construction = 64)
                                    WHERE corpus_version = 'v2_curated'
                                """
                            )
                            timings["pg_hnsw_build_curated_sec"] = round(time.perf_counter() - t_cur, 4)
                            timings["pg_hnsw_build_total_sec"] = round(time.perf_counter() - t_hnsw, 4)
                            self._log_progress(
                                f"CREATE INDEX idx_rag_vec_hnsw_curated in {timings['pg_hnsw_build_curated_sec']:.2f}s "
                                f"(total HNSW build {timings['pg_hnsw_build_total_sec']:.2f}s)"
                            )

                # 3. Atomically update A/B release pointer
                cur.execute(
                    "SELECT active_snapshot_id FROM rag.release_pointers WHERE pointer_name = 'default'"
                )
                row = cur.fetchone()
                prev_active = row[0] if row else None
                if prev_active and prev_active != snapshot_id:
                    cur.execute(
                        "UPDATE rag.snapshots SET status = 'superseded' WHERE snapshot_id = %s",
                        (prev_active,),
                    )
                cur.execute(
                    """
                    INSERT INTO rag.release_pointers (pointer_name, active_snapshot_id, previous_snapshot_id)
                    VALUES ('default', %s, %s)
                    ON CONFLICT (pointer_name) DO UPDATE
                      SET previous_snapshot_id = rag.release_pointers.active_snapshot_id,
                          active_snapshot_id = EXCLUDED.active_snapshot_id,
                          updated_at = NOW()
                    """,
                    (snapshot_id, prev_active),
                )
            conn.commit()
            if self.capabilities.has_vector and inserted_vec_rows > 0:
                t_an = time.perf_counter()
                with conn.cursor() as cur:
                    cur.execute("ANALYZE rag.chunks")
                    cur.execute("ANALYZE rag.membership")
                    cur.execute("ANALYZE rag.vector_index_entries")
                conn.commit()
                timings["pg_analyze_sec"] = round(time.perf_counter() - t_an, 4)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        timings["pg_publish_total_sec"] = round(time.perf_counter() - t_pub, 4)
        self.last_bulk_timings.update(timings)

        return super().publish_snapshot(
            snapshot_id=snapshot_id,
            parent_snapshot_id=parent_snapshot_id,
            batch_id=batch_id,
            mode=mode,
            model_id=model_id,
            manifest=manifest,
            retrieval_config=retrieval_config,
            raw_chunks=raw_chunks,
            curated_chunks=curated_chunks,
            embeddings_by_sha=embeddings_by_sha,
            incremental_summary=incremental_summary,
        )

    def rollback_snapshot(self, target_snapshot_id: str) -> dict[str, Any]:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT snapshot_id FROM rag.snapshots WHERE snapshot_id = %s",
                    (target_snapshot_id,),
                )
                if cur.fetchone() is None:
                    raise KeyError(f"Snapshot '{target_snapshot_id}' not found in PostgreSQL.")
                cur.execute(
                    "SELECT active_snapshot_id FROM rag.release_pointers WHERE pointer_name = 'default'"
                )
                row = cur.fetchone()
                cur_active = row[0] if row else None
                if cur_active and cur_active != target_snapshot_id:
                    cur.execute(
                        "UPDATE rag.snapshots SET status = 'rolled_back' WHERE snapshot_id = %s",
                        (cur_active,),
                    )
                cur.execute(
                    "UPDATE rag.snapshots SET status = 'active' WHERE snapshot_id = %s",
                    (target_snapshot_id,),
                )
                cur.execute(
                    """
                    UPDATE rag.release_pointers
                    SET previous_snapshot_id = active_snapshot_id,
                        active_snapshot_id = %s,
                        updated_at = NOW()
                    WHERE pointer_name = 'default'
                    """,
                    (target_snapshot_id,),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return super().rollback_snapshot(target_snapshot_id)

    def save_eval_pairs_pg(self, eval_run_id: str, snapshot_id: str, pairs: list[dict[str, Any]]) -> None:
        if not pairs:
            return
        from psycopg2.extras import execute_values

        rows = [
            (
                eval_run_id,
                p["query_id"],
                snapshot_id,
                p["category"],
                p["mode"],
                p["rank_a"],
                p["rank_b"],
                bool(p["hit5_a"]),
                bool(p["hit5_b"]),
                bool(p["hit10_a"]),
                bool(p["hit10_b"]),
                float(p["mrr10_a"]),
                float(p["mrr10_b"]),
                float(p["ndcg10_a"]),
                float(p["ndcg10_b"]),
                float(p["dup5_a"]),
                float(p["dup5_b"]),
                float(p["latency_ms_a"]),
                float(p["latency_ms_b"]),
                bool(p.get("order_ab", True)),
                bool(p.get("error_flag", False)),
            )
            for p in pairs
        ]
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                execute_values(
                    cur,
                    """
                    INSERT INTO rag.eval_pairs
                      (eval_run_id, query_id, snapshot_id, category, mode,
                       rank_a, rank_b, hit5_a, hit5_b, hit10_a, hit10_b,
                       mrr10_a, mrr10_b, ndcg10_a, ndcg10_b, dup5_a, dup5_b,
                       latency_ms_a, latency_ms_b, order_ab, error_flag)
                    VALUES %s
                    ON CONFLICT (eval_run_id, query_id, mode) DO NOTHING
                    """,
                    rows,
                    page_size=1000,
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def search_hnsw(
        self,
        snapshot_id: str,
        corpus_version: str,
        query_vec: np.ndarray,
        top_k: int = 100,
        ef_search: int = 100,
    ) -> list[tuple[str, float]]:
        """Online pgvector HNSW approximate cosine search (only when has_vector=True)."""
        if not self.capabilities.has_vector:
            raise RuntimeError("HNSW search requested while pgvector extension is unavailable.")
        vec_str = "[" + ",".join(f"{v:.7g}" for v in np.asarray(query_vec, dtype=np.float32).tolist()) + "]"
        ef_val = max(int(ef_search), int(top_k))
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL hnsw.ef_search = {ef_val}")
                cur.execute(
                    """
                    WITH ann AS (
                        SELECT chunk_id, (embedding_vec <=> %s::vector) AS dist
                        FROM rag.vector_index_entries
                        WHERE snapshot_id = %s AND corpus_version = %s
                        ORDER BY embedding_vec <=> %s::vector ASC
                        LIMIT %s
                    )
                    SELECT chunk_id, 1.0 - dist AS cos_sim
                    FROM ann
                    ORDER BY dist ASC, chunk_id ASC
                    """,
                    (vec_str, snapshot_id, corpus_version, vec_str, int(top_k)),
                )
                return [(str(r[0]), float(r[1])) for r in cur.fetchall()]
        finally:
            conn.close()


def create_store(
    warehouse_dir: Path,
    database_url: str | None = None,
    sql_dir: Path | None = None,
) -> LocalWarehouseStore:
    """Create PostgreSQL 18 store if DATABASE_URL is configured and reachable, else local warehouse."""
    if database_url:
        pg_store = PostgresCorpusStore(database_url=database_url, warehouse_dir=warehouse_dir)
        pg_store.migrate(sql_dir=sql_dir)
        return pg_store
    return LocalWarehouseStore(warehouse_dir=warehouse_dir)
