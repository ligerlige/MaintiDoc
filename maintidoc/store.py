"""Atomic indexing and document-scoped PGVector retrieval."""
from collections import Counter
from hashlib import sha256
import os

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pgvector.psycopg import register_vector
from llama_index.core import QueryBundle
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, TextNode

from maintidoc.pdf import extract_pdf


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id text PRIMARY KEY,
    name text NOT NULL,
    warnings jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS evidence (
    id text PRIMARY KEY,
    doc_id text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page integer NOT NULL CHECK (page > 0),
    kind text NOT NULL CHECK (kind IN ('texte', 'tableau', 'figure')),
    content text NOT NULL,
    image bytea,
    embedding vector(384) NOT NULL
);
CREATE INDEX IF NOT EXISTS evidence_scope ON evidence(doc_id, kind);
CREATE TABLE IF NOT EXISTS visual_vectors (
    evidence_id text PRIMARY KEY REFERENCES evidence(id) ON DELETE CASCADE,
    embedding vector(512) NOT NULL
);
CREATE INDEX IF NOT EXISTS visual_cosine
    ON visual_vectors USING hnsw (embedding vector_cosine_ops);
"""


def connect():
    return psycopg.connect(host="127.0.0.1", port=os.getenv("POSTGRES_PORT", "5433"),
                           dbname=os.getenv("POSTGRES_DB", "maintidoc"),
                           user=os.getenv("POSTGRES_USER", "maintidoc"),
                           password=os.getenv("POSTGRES_PASSWORD", ""),
                           connect_timeout=4, row_factory=dict_row)


def initialize():
    with connect() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(84515126)")
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(SCHEMA)


def documents():
    with connect() as conn:
        return conn.execute("SELECT * FROM documents ORDER BY name, id").fetchall()


def existing(conn, doc_id):
    doc = conn.execute("SELECT * FROM documents WHERE id = %s", (doc_id,)).fetchone()
    if doc is None:
        return None
    counts = conn.execute(
        "SELECT kind, count(*) AS n FROM evidence WHERE doc_id = %s GROUP BY kind",
        (doc_id,),
    ).fetchall()
    return doc["warnings"], {row["kind"]: row["n"] for row in counts}


def ingest(data, name, models, progress):
    doc_id = sha256(data).hexdigest()
    with connect() as conn:
        previous = existing(conn, doc_id)
    if previous is not None:
        return True, *previous
    progress("Extraction du texte, des tableaux et des figures…")
    elements, warnings = extract_pdf(data)
    tokenizer = models.text_model.tokenizer

    def count_tokens(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    splitter = SentenceSplitter(chunk_size=320, chunk_overlap=45,
                                paragraph_separator="\n\n", tokenizer=count_tokens)
    nodes, images = [], {}
    for i, element in enumerate(elements, 1):
        content = element.text
        if element.image:
            progress(f"Description de la figure · page {element.page} ({i}/{len(elements)})…")
            caption = f"Légende PDF : {content}" if content else "Légende PDF absente."
            content = f"{caption}\nDescription générée : {models.describe(element.image)}"
        chunks = splitter.split_text(content) if element.kind == "texte" else [content]
        for j, chunk in enumerate(chunks):
            node_id = sha256(f"{doc_id}:{element.page}:{element.kind}:{i}:{j}".encode()).hexdigest()
            nodes.append(TextNode(
                id_=node_id, text=chunk,
                metadata={"page": element.page, "kind": element.kind},
            ))
            if element.image:
                images[node_id] = element.image
    if not nodes:
        raise ValueError("Aucun contenu exploitable. " + " ".join(warnings))
    progress("Calcul des embeddings et enregistrement dans PostgreSQL…")
    vectors = models.text_vectors([node.text for node in nodes])
    visual = [(key, models.image_vector(image)) for key, image in images.items()]
    with connect() as conn:
        register_vector(conn)
        inserted = conn.execute(
            "INSERT INTO documents VALUES (%s, %s, %s) ON CONFLICT DO NOTHING RETURNING id",
            (doc_id, name, Jsonb(warnings)),
        ).fetchone()
        if inserted is None:
            return True, *existing(conn, doc_id)
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO evidence VALUES (%s,%s,%s,%s,%s,%s,%s)",
                [(node.id_, doc_id, node.metadata["page"], node.metadata["kind"],
                  node.text, images.get(node.id_), vector)
                 for node, vector in zip(nodes, vectors, strict=True)],
            )
            cursor.executemany("INSERT INTO visual_vectors VALUES (%s,%s)", visual)
    return False, warnings, dict(Counter(node.metadata["kind"] for node in nodes))


class DocumentRetriever(BaseRetriever):
    def __init__(self, doc_id, models, kind, mode="text", photo_vector=None):
        super().__init__()
        self.doc_id = doc_id
        self.models = models
        self.kind = kind
        self.mode = mode
        self.photo_vector = photo_vector

    def _retrieve(self, query_bundle: QueryBundle):
        query = query_bundle.query_str
        if self.mode == "photo":
            vector = self.photo_vector
        elif self.mode == "clip":
            vector = self.models.clip_query(query)
        else:
            vector = self.models.text_vectors([query], query=True)[0]
        # Only predefined SQL fragments vary. Document ID and vectors are bound.
        source = ("visual_vectors v JOIN evidence e ON e.id = v.evidence_id"
                  if self.mode != "text" else "evidence e")
        embedding = "v.embedding" if self.mode != "text" else "e.embedding"
        with connect() as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            register_vector(conn)
            rows = conn.execute(
                f"""SELECT e.id, e.page, e.kind, e.content, d.name,
                           {embedding} <=> %s AS distance
                    FROM {source} JOIN documents d ON d.id = e.doc_id
                    WHERE e.doc_id = %s AND e.kind = %s
                    ORDER BY distance, e.id LIMIT 4""",
                (vector, self.doc_id, self.kind),
            ).fetchall()
        return [
            NodeWithScore(node=TextNode(
                id_=row["id"], text=row["content"],
                metadata={"document": row["name"], "page": row["page"], "kind": row["kind"]},
            ), score=1 - row["distance"])
            for row in rows
        ]


def figure_bytes(doc_id, ids):
    if not ids:
        return {}
    with connect() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        return {row["id"]: row["image"] for row in conn.execute(
            "SELECT id, image FROM evidence WHERE doc_id = %s AND id = ANY(%s)",
            (doc_id, ids),
        )}
