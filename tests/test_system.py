import json,sqlite3
from pathlib import Path
import joblib,numpy as np,pytest
from fastapi.testclient import TestClient
from evidenceops.retrieval import Index,quality,gate_threshold,topk
from evidenceops.service import Engine,Telemetry,model_digest
from evidenceops.api import create_app
from evidenceops.cli import split
from evidenceops.data import load

@pytest.fixture(scope="module")
def index():
    docs=[{"_id":str(i),"title":t,"text":s} for i,(t,s) in enumerate([
        ("molecular hydration","Hydration free energy depends on intermolecular interactions."),
        ("quantum dynamics","Quantum scattering involves phase interference."),
        ("climate model","Atmospheric carbon affects climate sensitivity."),
        ("protein folding","Protein conformations depend on molecular free energy."),
        ("credit risk","Defaults affect credit model calibration."),
        ("quantum circuits","A quantum gate transforms amplitudes."),
        ("molecular dynamics","Hamiltonian simulation conserves energy."),
        ("astronomy","Galaxies contain stars and dark matter.")
    ])]
    idx=Index(docs,dim=4)
    q={"a":"hydration free energy","b":"quantum gates amplitudes","c":"credit default models","d":"climate atmospheric carbon"}
    idx.train(q,{"a":{"0"},"b":{"5"},"c":{"4"},"d":{"2"}},pool=8,negatives=5)
    return idx

def test_stable_topk():
    assert topk(np.array([2,1,2,3]),3).tolist()==[3,0,2]
def test_metrics():
    m=quality(["x","a","b"],{"a","b"},2)
    assert m["recall"]==.5 and m["mrr"]==.5
    assert quality(["x"],{"a"})["ndcg"]==0
def test_dedup_ids():
    d={"_id":"1","title":"title","text":"words"}
    with pytest.raises(ValueError):Index([d,d,d])
def test_disjoint_split():
    a,b,c=split({str(i):{str(i)} for i in range(100)})
    assert len(a)==70 and len(b)==15 and len(c)==15
    assert not(set(a)&set(b) or set(b)&set(c) or set(a)&set(c))
    assert split({str(i):{str(i)} for i in range(100)})==(a,b,c)
def test_threshold():
    scores=np.r_[np.repeat(.9,15),np.repeat(.1,15)]
    hits=np.r_[np.ones(15,dtype=bool),np.zeros(15,dtype=bool)]
    assert gate_threshold(scores,hits)==.9
    assert gate_threshold(scores,np.zeros(30,dtype=bool))>.9
def test_ranking(index):
    for m in ["bm25","char","latent","rrf","learned"]:
        ids,scores=index.rank("hydration free energy",pool=5,method=m)
        assert len(ids)==len(set(ids))==5 and np.isfinite(scores).all()
        assert np.all(np.diff(scores)<=1e-10)
        assert "0" in index.ids[ids]
def test_abstention(index):
    eng=Engine(index,2.0,"test","learned")
    out=eng.search("hydration free energy",5)
    assert out["status"]=="abstain" and not out["evidence"]
def test_unseen_query(index):
    eng=Engine(index,0.,"test","learned")
    assert eng.search("zzzxxyyq",5)["status"]=="abstain"
def test_evidence_and_cache(index):
    eng=Engine(index,0.,"test","learned",cache_size=1)
    out=eng.search("hydration free energy",5)
    assert out["status"]=="evidence_retrieved" and not out["cache_hit"]
    docs={str(d["_id"]):d for d in index.docs}
    assert all(r["source_span"] in docs[r["document_id"]]["text"] for r in out["evidence"])
    assert eng.search("hydration free energy",5)["cache_hit"]
    eng.search("credit risk calibration",5)
    assert not eng.search("hydration free energy",5)["cache_hit"]
def test_bad_download(tmp_path):
    p=tmp_path/"bad.zip";p.write_text("bad")
    with pytest.raises(ValueError):load(p)
def test_artifact_integrity(index,tmp_path):
    p=tmp_path/"test.joblib"
    joblib.dump({"index":index,"threshold":0.,"model_id":"demo","method":"learned"},p)
    with pytest.raises(ValueError):Engine.load(p,"wrong")
    e=Engine.load(p,model_digest(p))
    assert e.model_id=="demo"
def test_telemetry_privacy(tmp_path):
    t=Telemetry(tmp_path/"metrics.db")
    assert t.summary()=={"requests":0}
    for i in range(25):t.log("id",i%2,10.,False,20,.5)
    s=t.summary()
    assert s["requests"]==25 and s["p95_ms"]==10.
    with sqlite3.connect(t.path) as db:
        assert "query" not in [r[1] for r in db.execute("PRAGMA table_info(events)")]
    assert t.drift({"acceptance_rate":1.,"mean_score":.5})["status"]=="review"
def test_api(index,tmp_path):
    client=TestClient(create_app(Engine(index,0.,"demo"),Telemetry(tmp_path/"api.db")))
    assert client.get("/health").json()["model_id"]=="demo"
    assert client.post("/retrieve",json={"query":"q"}).status_code==422
    assert client.post("/retrieve",json={"query":"protein folding","top_k":11}).status_code==422
    r=client.post("/retrieve",json={"query":"protein folding","top_k":5})
    assert r.status_code==200 and r.json()["status"]=="evidence_retrieved"
    assert client.get("/metrics").json()["requests"]==1

def test_regression_gate_and_rollback(tmp_path):
    from evidenceops.registry import Registry,release_gate
    r={"model_id":"a","champion":"learned","validation":{"bm25":{"ndcg":.7},"learned":{"ndcg":.8}},
       "selective":{"calibration_coverage":.4,"calibration_precision":.92,"target_validation_precision":.9}}
    assert release_gate(r)["passed"]
    r["test"]={"learned":{"ndcg":0.0}} # Gate never sees test metrics.
    assert release_gate(r)["passed"]
    model=tmp_path/"model";model.write_bytes(b"first")
    reg=Registry(tmp_path/"registry")
    a={"model_id":"a","sha256":model_digest(model)}
    s=reg.promote(model,a,r);assert s["active"]["model_id"]=="a"
    model.write_bytes(b"second");r["model_id"]="b"
    b={"model_id":"b","sha256":model_digest(model)}
    reg.promote(model,b,r);assert reg.rollback()["active"]["model_id"]=="a"
    r["selective"]["calibration_precision"]=.5
    with pytest.raises(ValueError):reg.promote(model,b,r)

def test_cascade_selection(index):
    queries={"a":"hydration free energy","b":"quantum circuits","c":"credit risk"}
    relevant={"a":{"0"},"b":{"5"},"c":{"4"}}
    details=index.choose_cascade(queries,relevant)
    assert 0<=details["validation_fast_path"]<=1
    ranked,scores=index.rank("hydration free energy",pool=5,method="cascade")
    assert len(ranked)==5 and np.isfinite(scores).all()
