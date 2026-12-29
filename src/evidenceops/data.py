"""Versioned benchmark ingestion. Raw third-party datasets are never bundled."""
from __future__ import annotations
import csv, hashlib, io, json, urllib.request, zipfile
from pathlib import Path

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"

def download(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read(20_000_001)
    if len(data) > 20_000_000 or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected benchmark bytes; review the upstream source")
    temp = path.with_suffix(".tmp")
    temp.write_bytes(data)
    temp.replace(path)

def load(path: Path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("SciFact download does not match the recorded SHA-256")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        def jsonl(name):
            return [json.loads(line) for line in archive.read("scifact/"+name).decode().splitlines()]
        docs = jsonl("corpus.jsonl")
        queries = {str(row["_id"]): row["text"] for row in jsonl("queries.jsonl")}
        def labels(split):
            out = {}
            for row in csv.DictReader(io.StringIO(archive.read(f"scifact/qrels/{split}.tsv").decode()), delimiter="\t"):
                if int(row["score"]) > 0:
                    out.setdefault(row["query-id"], set()).add(row["corpus-id"])
            return out
        train, test = labels("train"), labels("test")
    ids = {str(row["_id"]) for row in docs}
    if len(ids)!=len(docs) or set(train)&set(test) or not(set(train)|set(test)) <= set(queries):
        raise ValueError("Invalid corpus or overlapping split")
    if not set().union(*train.values(), *test.values()) <= ids:
        raise ValueError("Unresolved relevance document")
    return docs, queries, train, test
