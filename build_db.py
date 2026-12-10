#!/usr/bin/env python3
"""
Chunks (separated by ===CHUNK===) -> red_cross.db (sqlite-vec).

Embeddings are obtained from a `llama-server` instance, launched using the SAME command as the one used on the Live USB:
    llama-server -m bge-small-en-v1.5-f16.gguf --embedding --pooling cls \
                 -c 512 -b 512 -ub 512 --port 8081
This ensures that both indexing and querying go through the exact same pipeline (pooling, normalization). Furthermore, since the table uses cosine distance, L2 normalization is not critical.

    pip install sqlite-vec
    python scripts/build_db.py --chunks data/chunks.txt --out assets/red_cross.db
"""
import argparse
import json
import os
import re
import sqlite3
import urllib.request

import sqlite_vec
from sqlite_vec import serialize_float32

DIM = 384  # bge-small-en-v1.5
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
HDR = re.compile(r"^\[TOPIC:\s*(.*?)\s*\|\s*SYMPTOMS:\s*(.*?)\]\s*$", re.M)


def embed(url: str, text: str) -> list[float]:
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/embeddings",
        data=json.dumps({"input": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        vec = json.load(r)["data"][0]["embedding"]
    assert len(vec) == DIM, f"expected {DIM} float, got {len(vec)}"
    return vec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", default="assets/red_cross.db")
    ap.add_argument("--embed-url", default="http://127.0.0.1:8081")
    args = ap.parse_args()

    raw = open(args.chunks, encoding="utf-8").read()
    chunks = [c.strip() for c in raw.split("===CHUNK===") if c.strip()]
    print(f"Chunks: {len(chunks)}")

    if os.path.exists(args.out):
        os.remove(args.out)
    db = sqlite3.connect(args.out)
    db.enable_load_extension(True)  # on macOS, the system Python can't do this -> use brew Python
    sqlite_vec.load(db)
    db.enable_load_extension(False)

    db.executescript(
        f"""
        CREATE TABLE chunks(id INTEGER PRIMARY KEY, topic TEXT, text TEXT);
        CREATE VIRTUAL TABLE vec_chunks USING vec0(
            embedding float[{DIM}] distance_metric=cosine
        );
        """
    )

    for i, text in enumerate(chunks, start=1):
        m = HDR.search(text)
        topic = m.group(1) if m else f"chunk-{i}"
        # BGE has a 512-token context window: anything longer will be silently truncated.
        if len(text.split()) * 1.4 > 450:
            print(f"  ! chunk {i} ({topic}) might be longer than 512 tokens — break it up")
        vec = embed(args.embed_url, text)
        db.execute("INSERT INTO chunks(id, topic, text) VALUES (?,?,?)", (i, topic, text))
        db.execute(
            "INSERT INTO vec_chunks(rowid, embedding) VALUES (?,?)",
            (i, serialize_float32(vec)),
        )
        print(f"  [{i}/{len(chunks)}] {topic}")
    db.commit()

    print("\nText search:")
    for q in ["jellyfish sting", "severe bleeding", "burn"]:
        qv = serialize_float32(embed(args.embed_url, QUERY_PREFIX + q))
        rows = db.execute(
            """
            SELECT c.topic, v.distance
            FROM (SELECT rowid, distance FROM vec_chunks
                  WHERE embedding MATCH ? AND k = 2) v
            JOIN chunks c ON c.id = v.rowid
            ORDER BY v.distance
            """,
            (qv,),
        ).fetchall()
        print(f"  {q!r}")
        for topic, dist in rows:
            print(f"     {dist:.3f}  {topic}")
    db.close()


if __name__ == "__main__":
    main()
