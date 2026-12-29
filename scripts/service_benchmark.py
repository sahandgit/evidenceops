"""Exercise the actual FastAPI stack with a fixed held-out query workload; no query text saved."""
import argparse,json,time,tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from fastapi.testclient import TestClient
from evidenceops.data import load
from evidenceops.api import create_app
from evidenceops.service import Engine,Telemetry
from evidenceops.registry import Registry,release_gate

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data/scifact.zip"))
    p.add_argument("--models",type=Path,default=Path("models"))
    p.add_argument("--results",type=Path,default=Path("results"))
    a=p.parse_args()
    manifest=json.loads((a.models/"manifest.json").read_text())
    report=json.loads((a.results/"benchmark.json").read_text())
    _,queries,_,test=load(a.data)
    texts=[queries[q] for q in sorted(test)[:40]]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);reg=Registry(root/"registry")
        state=reg.promote(a.models/"champion.joblib",manifest,report)
        active=state["active"];engine=Engine.load(root/"registry"/active["filename"],active["sha256"])
        tele=Telemetry(root/"metrics.db")
        client=TestClient(create_app(engine,tele))
        assert client.get("/health").json()["model_id"]==active["model_id"]
        def query(text):
            t=time.perf_counter()
            r=client.post("/retrieve",json={"query":text,"top_k":10})
            assert r.status_code==200
            body=r.json()
            assert body["model_id"]==active["model_id"]
            return 1000*(time.perf_counter()-t),body["status"],body["cache_hit"]
        start=time.perf_counter()
        # Cold then repeat the identical workload to quantify warm cache behavior.
        with ThreadPoolExecutor(max_workers=4) as pool:
            cold=list(pool.map(query,texts))
            warm=list(pool.map(query,texts))
        elapsed=time.perf_counter()-start
        def summary(rows):
            return {"requests":len(rows),"p50_ms":float(np.percentile([r[0] for r in rows],50)),
                    "p95_ms":float(np.percentile([r[0] for r in rows],95)),
                    "accepted":sum(r[1]=="evidence_retrieved" for r in rows),"cache_hits":sum(r[2] for r in rows)}
        out={"model_id":active["model_id"],"release_gate":release_gate(report),"cold":summary(cold),
             "warm":summary(warm),"requests_per_second":len(cold+warm)/elapsed,"workers":4,
             "telemetry":tele.summary(),"method":"In-process FastAPI TestClient, no network or authentication; machine-specific"}
    (a.results/"service_benchmark.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
