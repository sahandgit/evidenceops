from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import joblib,numpy as np
from evidenceops.data import load,download,SHA256
from evidenceops.retrieval import Index,quality,gate_threshold,confidence
from evidenceops.service import Engine,Telemetry,model_digest

def split(qrels,seed=42):
    ids=np.array(sorted(qrels))
    np.random.default_rng(seed).shuffle(ids)
    n=len(ids)
    return tuple({str(i):qrels[str(i)] for i in part} for part in (ids[:int(n*.7)],ids[int(n*.7):int(n*.85)],ids[int(n*.85):]))

def evaluate(index,queries,rels,method):
    values=[];scores=[];timing=[]
    for qid,relevant in rels.items():
        start=time.perf_counter();ind,s=index.rank(queries[qid],method=method)
        timing.append((time.perf_counter()-start)*1000)
        values.append(quality(index.ids[ind],relevant,10));scores.append(confidence(s))
    metrics={k:float(np.mean([v[k] for v in values])) for k in values[0]}
    metrics["p95_ms"]=float(np.percentile(timing,95))
    return metrics,np.asarray(scores),np.array([v["success"] for v in values])

def run(path,out,models):
    docs,queries,train,test=load(path)
    tr,val,cal=split(train)
    print("Splits",len(tr),len(val),len(cal),len(test),flush=True)
    index=Index(docs)
    n=index.train(queries,tr)
    methods=["bm25","char","latent","rrf","learned"]
    cascade=index.choose_cascade(queries,val)
    validation={m:evaluate(index,queries,val,m)[0] for m in methods}
    # Freeze champion by validation nDCG, learned ranking is benchmarked regardless of winner.
    champion=max(methods,key=lambda m:validation[m]["ndcg"])
    _,cal_scores,cal_hits=evaluate(index,queries,cal,champion)
    threshold=gate_threshold(cal_scores,cal_hits,target=.90)
    test_metrics={}
    for m in methods+["cascade"]:
        metrics,scores,hits=evaluate(index,queries,test,m);test_metrics[m]=metrics
        if m==champion: test_scores,test_hits=scores,hits
    accept=test_scores>=threshold
    caccept=cal_scores>=threshold
    curve=[]
    for t in np.quantile(test_scores,np.linspace(0,1,21)):
        a=test_scores>=t;curve.append({"coverage":float(a.mean()),"precision":float(test_hits[a].mean()),"threshold":float(t)})
    report={"dataset":{"name":"BEIR SciFact","sha256":SHA256,"documents":len(docs),"training":len(tr),"model_selection":len(val),"threshold_calibration":len(cal),"test":len(test)},
            "candidate_pairs":n,"cascade":{**cascade,"test_fast_path":float(np.mean([index.lexical_margin(index.bm25_scores(queries[qid])[0])>=index.cascade_threshold for qid in test]))},"validation":validation,"test":test_metrics,"champion":champion,
            "selective":{"target_validation_precision":.9,"threshold":threshold,"calibration_coverage":float(caccept.mean()),
            "calibration_precision":float(cal_hits[caccept].mean()) if caccept.any() else None,"test_coverage":float(accept.mean()),
            "test_precision":float(test_hits[accept].mean()) if accept.any() else None,
            "test_accepted":int(accept.sum()),"calibration_accepted":int(caccept.sum())},"risk_coverage_curve":curve}
    models.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    model_id=hashlib.sha256((SHA256+champion+str(threshold)+str(len(tr))).encode()).hexdigest()[:16]
    bundle=models/"champion.joblib";joblib.dump({"index":index,"model_id":model_id,"threshold":threshold,"method":champion},bundle,compress=3)
    (models/"manifest.json").write_text(json.dumps({"model_id":model_id,"sha256":model_digest(bundle),"champion":champion,"data_sha256":SHA256,"threshold":threshold},indent=2))
    report["model_id"]=model_id
    (out/"benchmark.json").write_text(json.dumps(report,indent=2))
    make_plot(report,out)
    print(json.dumps(report,indent=2))
    return report

def make_plot(r,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names=list(r["test"]); x=np.arange(len(names));metrics=r["test"]
    fig,ax=plt.subplots(1,2,figsize=(11,4.3));a=ax[0]
    a.bar(x-.2,[metrics[m]["ndcg"] for m in names],.4,label="nDCG@10")
    a.bar(x+.2,[metrics[m]["recall"] for m in names],.4,label="Recall@10")
    a.set_xticks(x,names,rotation=25);a.set_ylim(0,1);a.set_title("Independent SciFact test retrieval");a.legend()
    b=ax[1];c=r["risk_coverage_curve"]
    b.plot([p["coverage"] for p in c],[p["precision"] for p in c],"o-",ms=3,label="Held-out diagnostic")
    s=r["selective"]
    if s["test_precision"] is not None:b.scatter([s["test_coverage"]],[s["test_precision"]],s=120,marker="*",label="Frozen threshold")
    b.set(xlabel="Coverage",ylabel="Evidence hit-rate@10",xlim=(0,1.03),ylim=(0,1.03),title="Selective retrieval");b.legend()
    fig.tight_layout();fig.savefig(out/"benchmark.png",dpi=160);plt.close(fig)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="cmd",required=True)
    d=sub.add_parser("download");d.add_argument("--out",type=Path,default=Path("data/scifact.zip"))
    b=sub.add_parser("benchmark");b.add_argument("--data",type=Path,default=Path("data/scifact.zip"));b.add_argument("--out",type=Path,default=Path("results"));b.add_argument("--models",type=Path,default=Path("models"))
    q=sub.add_parser("query");q.add_argument("--model",type=Path,required=True);q.add_argument("--manifest",type=Path,required=True);q.add_argument("query");q.add_argument("--top-k",type=int,default=5)
    a=p.parse_args()
    if a.cmd=="download":download(a.out)
    elif a.cmd=="benchmark":run(a.data,a.out,a.models)
    else:
        digest=json.loads(a.manifest.read_text())["sha256"]
        print(json.dumps(Engine.load(a.model,digest).search(a.query,a.top_k),indent=2))
if __name__=="__main__":main()
