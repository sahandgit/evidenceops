"""Versioned, local-only inference, telemetry, and evidence citations."""
from __future__ import annotations
import hashlib, json, re, sqlite3, threading, time
from collections import OrderedDict
from pathlib import Path
import joblib

def model_digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class Engine:
    def __init__(self,index,threshold,model_id,method="learned",cache_size=128):
        self.index=index;self.threshold=threshold;self.model_id=model_id;self.method=method
        self.cache_size=cache_size;self.cache=OrderedDict();self.lock=threading.RLock()
    @classmethod
    def load(cls,path:Path,expected_digest:str):
        # joblib/pickle is executable: only load a trusted, locally produced artifact.
        if model_digest(path)!=expected_digest: raise ValueError("Model artifact digest mismatch")
        bundle=joblib.load(path)
        return cls(bundle["index"],bundle["threshold"],bundle["model_id"],bundle["method"])
    def search(self,q,k):
        key=(q,k)
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key);return {**self.cache[key],"cache_hit":True}
        ids,scores=self.index.rank(q,pool=max(30,k),method=self.method)
        accepted=bool(scores[0]>=self.threshold) and bool(self.index.words.transform([q]).nnz) if len(scores) else False
        # Exact source spans only. This is evidence retrieval, not a generated scientific verdict.
        tokens=set(re.findall(r"\w+",q.lower()))
        evidence=[]
        if accepted:
            for i,s in zip(ids[:k],scores[:k]):
                doc=self.index.docs[int(i)]
                spans=re.split(r"(?<=[.!?])\s+",doc["text"])
                excerpt=max(spans,key=lambda span:len(tokens&set(re.findall(r"\w+",span.lower()))),default="")
                evidence.append({"document_id":str(doc["_id"]),"title":doc["title"],"source_span":excerpt[:500],"score":float(s)})
        out={"model_id":self.model_id,"status":"evidence_retrieved" if accepted else "abstain",
             "confidence_score":float(scores[0]) if len(scores) else 0.,
             "evidence":evidence,"cache_hit":False}
        with self.lock:
            self.cache[key]=out
            while len(self.cache)>self.cache_size:self.cache.popitem(last=False)
        return out

class Telemetry:
    def __init__(self,path):
        self.path=str(path)
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS events (time REAL, model TEXT, accepted INTEGER, latency_ms REAL, cached INTEGER, query_length INTEGER, score REAL)")
    def log(self,model,accepted,latency,cached,query_length,score):
        with sqlite3.connect(self.path,timeout=10) as db:
            db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?)",(time.time(),model,int(accepted),latency,int(cached),query_length,score))
    def summary(self):
        with sqlite3.connect(self.path) as db:
            rows=db.execute("SELECT accepted,latency_ms,cached,query_length,score FROM events ORDER BY time DESC LIMIT 1000").fetchall()
        if not rows:return {"requests":0}
        import numpy as np
        a=np.asarray(rows,float)
        return {"requests":len(a),"acceptance_rate":float(a[:,0].mean()),"p50_ms":float(np.percentile(a[:,1],50)),
                "p95_ms":float(np.percentile(a[:,1],95)),"cache_hit_rate":float(a[:,2].mean()),"mean_query_length":float(a[:,3].mean()),
                "mean_score":float(a[:,4].mean())}
    def drift(self,baseline):
        actual=self.summary()
        if actual["requests"]<20:return {"status":"insufficient_requests","observed":actual}
        shifts={k:actual[k]-baseline[k] for k in ("acceptance_rate","mean_score") if k in baseline}
        return {"status":"review" if any(abs(v)>.15 for v in shifts.values()) else "stable","shifts":shifts,"observed":actual}
