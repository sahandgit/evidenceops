"""Atomic local champion promotion with validation-only gates and rollback."""
from __future__ import annotations
import json,os,threading
from pathlib import Path
from evidenceops.service import model_digest
_LOCK=threading.Lock()

def release_gate(report,baseline="bm25",min_delta=-.005,min_cal_coverage=.10):
    """Gate on model selection and calibration only, never test performance."""
    v=report["validation"]; chosen=report["champion"]; s=report["selective"]
    checks={"retrieval_ndcg":v[chosen]["ndcg"]>=v[baseline]["ndcg"]+min_delta,
            "calibration_coverage":s["calibration_coverage"]>=min_cal_coverage,
            "calibration_precision":s["calibration_precision"] is not None and s["calibration_precision"]>=s["target_validation_precision"]}
    return {"passed":all(checks.values()),"checks":checks}

class Registry:
    """Registry references trusted local artifacts; neither upload nor remote pickle is supported."""
    def __init__(self,root:Path):
        self.root=root.resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.pointer=self.root/"active.json"
    def current(self):
        return json.loads(self.pointer.read_text()) if self.pointer.exists() else {"active":None,"previous":None}
    def _write(self, state):
        temp=self.root/"active.tmp"
        with temp.open("w") as f:
            json.dump(state,f,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(temp,self.pointer)
    def promote(self,bundle:Path,manifest:dict,report:dict):
        if not release_gate(report)["passed"]:raise ValueError("Release gate failed")
        if report["model_id"]!=manifest["model_id"]:raise ValueError("Report-model mismatch")
        if model_digest(bundle)!=manifest["sha256"]:raise ValueError("Artifact checksum mismatch")
        ident=manifest["sha256"]
        if len(ident)!=64 or any(c not in "0123456789abcdef" for c in ident):raise ValueError("Invalid content identifier")
        with _LOCK:
            dest=self.root/(ident+".joblib")
            if dest.exists() and model_digest(dest)!=ident:raise ValueError("Existing artifact corrupted")
            if not dest.exists():
                import shutil
                tmp=dest.with_suffix(".tmp");shutil.copyfile(bundle,tmp);os.replace(tmp,dest)
            old=self.current()
            new={"active":{"filename":dest.name,"sha256":ident,"model_id":manifest["model_id"]},"previous":old["active"]}
            self._write(new)
        return new
    def rollback(self):
        with _LOCK:
            old=self.current()
            if not old["previous"]:raise ValueError("No prior champion")
            prior=old["previous"];p=self.root/prior["filename"]
            if model_digest(p)!=prior["sha256"]:raise ValueError("Rollback artifact damaged")
            new={"active":prior,"previous":old["active"]};self._write(new);return new
