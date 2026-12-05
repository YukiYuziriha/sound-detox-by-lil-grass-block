"""Local, query-scoped search ratings and bounded timbre reranking."""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np

from src.embedder import InvalidAudioError

MAX_EXAMPLES_PER_SIGN = 16
DIRECT_BOOST = 0.35
DIRECT_PENALTY = 0.75
NEIGHBOR_BOOST = 0.12
NEIGHBOR_PENALTY = 0.22
MIN_NEIGHBOR_COSINE = 0.8


def query_key(audio: Path, offset: float, duration: float | None, digest: str | None = None) -> str:
    if digest is None:
        try:
            with audio.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as exc:
            raise InvalidAudioError("Could not read the reference audio.") from exc
    return json.dumps((digest, offset or 0.0, duration), separators=(",", ":"))


class FeedbackStore:
    def __init__(self, index_dir: Path) -> None:
        self.path = index_dir / "search-feedback.sqlite3"

    def load(self, key: str) -> dict[tuple[str, str, str], int]:
        # Insertion order gives the newest eligible examples priority when capped.
        with closing(sqlite3.connect(self.path.absolute().as_uri() + "?mode=ro", uri=True)) as conn:
            return {(source, path, digest): rating for source, path, digest, rating in conn.execute(
                "SELECT source, result_path, result_hash, rating FROM ratings WHERE query = ? "
                "ORDER BY updated DESC, source, result_path, result_hash", (key,),
            )}

    def set(self, key: str, identity: tuple[str, str, str], rating: int) -> None:
        if rating == 0 and not self.path.is_file():
            return
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ratings (
                    query TEXT NOT NULL, source TEXT NOT NULL, result_path TEXT NOT NULL,
                    result_hash TEXT NOT NULL, rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
                    updated INTEGER NOT NULL, PRIMARY KEY (query, source, result_path, result_hash)
                )
            """)
            if rating == 0:
                conn.execute(
                    "DELETE FROM ratings WHERE query = ? AND source = ? AND result_path = ? AND result_hash = ?",
                    (key, *identity),
                )
            else:
                conn.execute("""
                    INSERT INTO ratings VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT (query, source, result_path, result_hash)
                    DO UPDATE SET rating = excluded.rating, updated = excluded.updated
                """, (key, *identity, rating, time.time_ns()))


def neighborhood_adjustments(
    candidates: np.ndarray, positive: np.ndarray, negative: np.ndarray,
) -> np.ndarray:
    """Use nearest-example evidence per sign, so repeated similar votes cannot stack."""
    def normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 1e-8)

    candidates = normalize(candidates)
    delta = np.zeros(len(candidates), dtype=np.float32)
    for examples, weight in ((positive, NEIGHBOR_BOOST), (negative, -NEIGHBOR_PENALTY)):
        if len(examples):
            cosine = (candidates @ normalize(examples).T).max(axis=1)
            strength = np.clip((cosine - MIN_NEIGHBOR_COSINE) / (1.0 - MIN_NEIGHBOR_COSINE), 0.0, 1.0)
            delta += weight * strength ** 2
    return delta
