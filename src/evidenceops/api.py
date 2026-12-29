"""FastAPI serving with validated contracts and privacy-aware metrics."""
from contextlib import asynccontextmanager
from pathlib import Path
import os,time
from fastapi import FastAPI
from pydantic import BaseModel, Field
from evidenceops.service import Engine,Telemetry

class Query(BaseModel):
    query:str=Field(min_length=3,max_length=2000)
    top_k:int=Field(default=5,ge=1,le=10)

def create_app(engine,telemetry):
    app=FastAPI(title="EvidenceOps",version="0.1.0")
    @app.get("/health")
    def health():return {"status":"ready","model_id":engine.model_id}
    @app.post("/retrieve")
    def retrieve(req:Query):
        start=time.perf_counter()
        out=engine.search(req.query,req.top_k)
        telemetry.log(engine.model_id,out["status"]=="evidence_retrieved",(time.perf_counter()-start)*1000,
                      out["cache_hit"],len(req.query),out["confidence_score"])
        return out
    @app.get("/metrics")
    def metrics():return telemetry.summary()
    return app

def production_app():
    path=Path(os.environ["EVIDENCEOPS_MODEL"])
    engine=Engine.load(path,os.environ["EVIDENCEOPS_SHA256"])
    return create_app(engine,Telemetry(os.getenv("EVIDENCEOPS_TELEMETRY","telemetry.db")))
