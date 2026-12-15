"""
app/core/vectorstore.py
────────────────────────
Vector store wrapper for storing and retrieving transcript chunks.

Modes:
  - Local mode (default): Persistent ChromaDB client in chroma_db/ (or CHROMA_DIR).
  - Cloud PostgreSQL mode (when DATABASE_URL is PostgreSQL): Persistent pgvector
    storage in the vector_chunks table so vectors survive ephemeral container resets.

Design decisions:
  - Logical per-video isolation (one ChromaDB collection per video locally, or
    filtered by youtube_video_id in pgvector) — no cross-contamination.
  - Embeddings are computed externally (in embeddings.py) and passed in.
  - Metadata stored per chunk: video_id, start_time, end_time, chunk_index.
"""

import os
from typing import List, Optional

from app.core.chunking import ChunkData
from app.models.db import IS_POSTGRES, SessionLocal, VectorChunk


# ── ChromaDB Client Setup (Local Mode) ─────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHROMA_DB_PATH = os.environ.get("CHROMA_DIR", os.path.join(BASE_DIR, "chroma_db"))

# Single client instance (module-level) to avoid re-initializing ChromaDB per request.
_chroma_client = None


def get_chroma_client():
    """
    Return the global ChromaDB persistent client, creating it if needed.
    The client writes to chroma_db/ directory — all data survives restarts.
    """
    global _chroma_client
    if _chroma_client is None:
        import chromadb
        from chromadb.config import Settings

        os.makedirs(CHROMA_DB_PATH, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(
            path=CHROMA_DB_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
        print(f"[vectorstore] ChromaDB initialized at: {CHROMA_DB_PATH}")
    return _chroma_client


def get_collection_name(video_id: str) -> str:
    """
    Generate a safe ChromaDB collection name from a YouTube video ID.
    ChromaDB collection names must be 3-63 chars, alphanumeric + hyphens.
    YouTube video IDs can contain underscores — we replace them with hyphens.
    """
    # Prefix with "vid-" in case the video ID starts with a number (ChromaDB restriction)
    safe_name = f"vid-{video_id}".replace("_", "-").lower()
    return safe_name


# ── Store Chunks ───────────────────────────────────────────────────────────────

def store_chunks(
    video_id: str,
    chunks: List[ChunkData],
    embeddings: List[List[float]],
) -> List[str]:
    """
    Store transcript chunks and their embeddings in the active vector store.

    Args:
      video_id   : YouTube video ID
      chunks     : list of ChunkData objects (text + timestamp metadata)
      embeddings : list of embedding vectors (one per chunk, same order)

    Returns:
      list of document IDs (one per chunk)
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings."
        )

    doc_ids = [f"{video_id}_chunk_{chunk.chunk_index}" for chunk in chunks]

    if IS_POSTGRES:
        db = SessionLocal()
        try:
            db.query(VectorChunk).filter(
                VectorChunk.youtube_video_id == video_id
            ).delete(synchronize_session=False)

            rows = [
                VectorChunk(
                    doc_id=doc_id,
                    youtube_video_id=video_id,
                    text=chunk.text,
                    start_time=float(chunk.start_time),
                    end_time=float(chunk.end_time),
                    chunk_index=int(chunk.chunk_index),
                    embedding=[float(x) for x in emb],
                )
                for doc_id, chunk, emb in zip(doc_ids, chunks, embeddings)
            ]
            db.add_all(rows)
            db.commit()
            print(f"[vectorstore] Stored {len(chunks)} chunks in pgvector for '{video_id}'.")
            return doc_ids
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    client = get_chroma_client()
    collection_name = get_collection_name(video_id)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},  # cosine similarity for semantic search
    )

    documents = [chunk.text for chunk in chunks]
    metadatas = [
        {
            "video_id": video_id,
            "start_time": chunk.start_time,
            "end_time": chunk.end_time,
            "chunk_index": chunk.chunk_index,
        }
        for chunk in chunks
    ]

    collection.add(
        ids=doc_ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"[vectorstore] Stored {len(chunks)} chunks in collection '{collection_name}'.")
    return doc_ids


# ── Query Collection ───────────────────────────────────────────────────────────

def query_collection(
    video_id: str,
    query_embedding: List[float],
    top_k: int = 5,
) -> List[dict]:
    """
    Retrieve the top-k most similar chunks for a given query embedding.

    Returns:
      list of result dicts with keys: text, start_time, end_time, chunk_index, distance
    """
    if IS_POSTGRES:
        from sqlalchemy import select

        query_vec = [float(x) for x in query_embedding]
        distance_expr = VectorChunk.embedding.cosine_distance(query_vec).label("distance")
        stmt = (
            select(VectorChunk, distance_expr)
            .where(VectorChunk.youtube_video_id == video_id)
            .order_by(distance_expr)
            .limit(top_k)
        )
        db = SessionLocal()
        try:
            rows = db.execute(stmt).all()
        finally:
            db.close()

        if not rows:
            raise ValueError(
                f"No vector store data found for video '{video_id}'. "
                "Make sure the video has been processed first."
            )

        return [
            {
                "text": row.text,
                "start_time": row.start_time,
                "end_time": row.end_time,
                "chunk_index": row.chunk_index,
                "distance": float(dist if dist is not None else 0.0),
            }
            for row, dist in rows
        ]

    client = get_chroma_client()
    collection_name = get_collection_name(video_id)

    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        raise ValueError(
            f"No ChromaDB collection found for video '{video_id}'. "
            "Make sure the video has been processed first."
        )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieved.append({
            "text": doc,
            "start_time": meta.get("start_time", 0.0),
            "end_time": meta.get("end_time", 0.0),
            "chunk_index": meta.get("chunk_index", 0),
            "distance": dist,
        })

    return retrieved


# ── Utility ────────────────────────────────────────────────────────────────────

def collection_exists(video_id: str) -> bool:
    """
    Check whether vector data exists for the given video ID.
    Used to skip re-processing videos that have already been embedded.
    """
    if IS_POSTGRES:
        return get_collection_chunk_count(video_id) > 0

    client = get_chroma_client()
    collection_name = get_collection_name(video_id)
    existing_collections = [col.name for col in client.list_collections()]
    return collection_name in existing_collections


def get_collection_chunk_count(video_id: str) -> int:
    """
    Return the number of chunks stored for this video (0 if missing).
    Used during ingestion to detect when embeddings can be reused.
    """
    if IS_POSTGRES:
        db = SessionLocal()
        try:
            return db.query(VectorChunk).filter(
                VectorChunk.youtube_video_id == video_id
            ).count()
        except Exception:
            return 0
        finally:
            db.close()

    client = get_chroma_client()
    collection_name = get_collection_name(video_id)
    try:
        collection = client.get_collection(name=collection_name)
        return collection.count()
    except Exception:
        return 0


def delete_collection(video_id: str) -> bool:
    """
    Delete stored vectors for a video.
    Returns True if deleted, False if it didn't exist.
    """
    if IS_POSTGRES:
        db = SessionLocal()
        try:
            deleted = db.query(VectorChunk).filter(
                VectorChunk.youtube_video_id == video_id
            ).delete(synchronize_session=False)
            db.commit()
            if deleted:
                print(f"[vectorstore] Deleted {deleted} pgvector chunks for '{video_id}'.")
            return deleted > 0
        except Exception:
            db.rollback()
            return False
        finally:
            db.close()

    client = get_chroma_client()
    collection_name = get_collection_name(video_id)
    try:
        client.delete_collection(name=collection_name)
        print(f"[vectorstore] Deleted collection '{collection_name}'.")
        return True
    except Exception:
        return False


def get_all_chunks(video_id: str) -> List[dict]:
    """
    Retrieve ALL chunks for a video ordered by timestamp (used for notes, quiz,
    and hybrid retrieval).
    """
    if IS_POSTGRES:
        db = SessionLocal()
        try:
            rows = (
                db.query(VectorChunk)
                .filter(VectorChunk.youtube_video_id == video_id)
                .order_by(VectorChunk.start_time.asc())
                .all()
            )
        finally:
            db.close()

        if not rows:
            raise ValueError(
                f"No vector store data found for video '{video_id}'. "
                "Make sure the video has been processed first."
            )

        chunks = [
            {
                "text": row.text,
                "start_time": row.start_time,
                "end_time": row.end_time,
                "chunk_index": row.chunk_index,
            }
            for row in rows
        ]
        print(f"[vectorstore] Retrieved all {len(chunks)} pgvector chunks for '{video_id}'.")
        return chunks

    client = get_chroma_client()
    collection_name = get_collection_name(video_id)

    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        raise ValueError(
            f"No ChromaDB collection found for video '{video_id}'. "
            "Make sure the video has been processed first."
        )

    total = collection.count()
    if total == 0:
        return []

    results = collection.get(
        include=["documents", "metadatas"],
        limit=total,
    )

    chunks = []
    for doc, meta in zip(results["documents"], results["metadatas"]):
        chunks.append({
            "text": doc,
            "start_time": meta.get("start_time", 0.0),
            "end_time": meta.get("end_time", 0.0),
            "chunk_index": meta.get("chunk_index", 0),
        })

    # Sort by time order
    chunks.sort(key=lambda c: c["start_time"])
    print(f"[vectorstore] Retrieved all {len(chunks)} chunks for video '{video_id}'.")
    return chunks

