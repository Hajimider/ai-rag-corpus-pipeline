"""Dual PostgreSQL 18 (pgvector HNSW / DOUBLE PRECISION[] fallback) and local warehouse persistence."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from corpus.config import EMBED_DIM
from corpus.governance.chunking import ChunkRecord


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
        self.capabilities = BackendCapabilities(
            adapter="postgres_array_fallback",
            pg_version=None,
            has_vector=False,
            has_pg_trgm=False,
            degraded_reason="Not yet probed; run migrate() to probe PostgreSQL 18 extensions",
        )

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
                            vals = [float(x) for x in raw_vec.strip("[]").split(",")]
                            found[sha] = np.asarray(vals, dtype=np.float32)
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
        from psycopg2.extras import execute_values

        # Validate finiteness before DB write
        rows = []
        for sha in sorted(new_embeddings.keys()):
            vec = np.asarray(new_embeddings[sha], dtype=np.float32)
            if vec.shape != (EMBED_DIM,) or not np.all(np.isfinite(vec)):
                raise ValueError(f"Invalid embedding vector for {sha}: shape={vec.shape}")
            is_zero = bool(np.linalg.norm(vec) < 1e-12)
            if self.capabilities.has_vector:
                vec_param: Any = "[" + ",".join(f"{float(v):.7g}" for v in vec) + "]"
            else:
                vec_param = [float(v) for v in vec]
            rows.append((model_id, sha, EMBED_DIM, is_zero, vec_param))

        col = "embedding_vec" if self.capabilities.has_vector else "embedding_arr"
        sql = (
            f"INSERT INTO rag.embeddings (model_id, content_sha256, dim, is_zero_vector, {col}) "
            f"VALUES %s ON CONFLICT (model_id, content_sha256) DO NOTHING"
        )
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                for i in range(0, len(rows), 2000):
                    execute_values(cur, sql, rows[i : i + 2000], page_size=1000)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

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
        from psycopg2.extras import Json, execute_values

        conn = self._connect()
        try:
            with conn.cursor() as cur:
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

                # 2. Upsert chunks & membership (including tombstones relative to parent)
                all_chunks = raw_chunks + curated_chunks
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
                for i in range(0, len(chunk_rows), 2000):
                    execute_values(
                        cur,
                        """
                        INSERT INTO rag.chunks
                          (chunk_id, corpus_version, doc_id, canonical_doc_id, ordinal,
                           char_start, char_end, hard_cut, redacted_title, redacted_text, content_sha256)
                        VALUES %s
                        ON CONFLICT (chunk_id) DO NOTHING
                        """,
                        chunk_rows[i : i + 2000],
                        page_size=1000,
                    )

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

                    mem_rows = [(snapshot_id, view, cid, True, False) for cid in new_ids]
                    for tomb_cid in sorted(prev_ids - new_ids):
                        mem_rows.append((snapshot_id, view, tomb_cid, False, True))

                    for i in range(0, len(mem_rows), 2000):
                        execute_values(
                            cur,
                            """
                            INSERT INTO rag.membership
                              (snapshot_id, corpus_version, chunk_id, is_visible, is_tombstone)
                            VALUES %s
                            ON CONFLICT (snapshot_id, corpus_version, chunk_id) DO NOTHING
                            """,
                            mem_rows[i : i + 2000],
                            page_size=1000,
                        )

                    # Populate pgvector HNSW table if native vector extension is active
                    if self.capabilities.has_vector:
                        vec_rows = []
                        for c in chunks:
                            vec = embeddings_by_sha.get(c.content_sha256)
                            if vec is not None and np.linalg.norm(vec) >= 1e-12:
                                vec_str = "[" + ",".join(f"{float(v):.7g}" for v in vec) + "]"
                                vec_rows.append((snapshot_id, view, c.chunk_id, model_id, vec_str))
                        for i in range(0, len(vec_rows), 2000):
                            execute_values(
                                cur,
                                """
                                INSERT INTO rag.vector_index_entries
                                  (snapshot_id, corpus_version, chunk_id, model_id, embedding_vec)
                                VALUES %s
                                ON CONFLICT (snapshot_id, corpus_version, chunk_id) DO NOTHING
                                """,
                                vec_rows[i : i + 2000],
                                page_size=1000,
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
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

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
        vec_str = "[" + ",".join(f"{float(v):.7g}" for v in query_vec) + "]"
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
                cur.execute(
                    """
                    SELECT chunk_id, 1.0 - (embedding_vec <=> %s::vector) AS cos_sim
                    FROM rag.vector_index_entries
                    WHERE snapshot_id = %s AND corpus_version = %s
                    ORDER BY embedding_vec <=> %s::vector ASC, chunk_id ASC
                    LIMIT %s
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
