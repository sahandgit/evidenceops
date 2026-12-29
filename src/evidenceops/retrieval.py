"""Three complementary retrieval channels, hard-negative ranking and selective serving."""
from __future__ import annotations
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

def topk(scores, k):
    # Stable ties by corpus position, including all-zero queries.
    return np.lexsort((np.arange(len(scores)), -scores))[:min(k,len(scores))]

class Index:
    def __init__(self, docs, dim=64):
        if len(docs)<3: raise ValueError("Need at least three documents")
        self.docs=list(docs)
        self.ids=np.array([str(d["_id"]) for d in docs],dtype=object)
        if len(set(self.ids))!=len(self.ids): raise ValueError("Duplicate document ID")
        corpus=[d["title"]+" "+d["title"]+" "+d["text"] for d in docs]
        self.words=CountVectorizer(stop_words="english",min_df=1,max_features=40000,ngram_range=(1,2))
        counts=self.words.fit_transform(corpus).astype(np.float32).tocsr()
        lengths=np.asarray(counts.sum(axis=1)).ravel()
        df=np.asarray((counts>0).sum(axis=0)).ravel()
        idf=np.log1p((len(docs)-df+.5)/(df+.5))
        saturation=1.2*(.25+.75*lengths/max(lengths.mean(),1e-9))
        self.bm=counts.copy()
        self.bm.data=(self.bm.data*2.2/(self.bm.data+np.repeat(saturation,np.diff(counts.indptr))))*idf[self.bm.indices]
        self.tfidf=TfidfTransformer()
        wordvec=self.tfidf.fit_transform(counts)
        self.svd=TruncatedSVD(n_components=min(dim,wordvec.shape[1]-1,len(docs)-1),random_state=42,n_iter=5)
        self.latent=normalize(self.svd.fit_transform(wordvec)).astype(np.float32)
        self.chars=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,4),max_features=35000,min_df=1,dtype=np.float32)
        self.char_matrix=self.chars.fit_transform(corpus).tocsr()
        self.ranker=None
        self.cascade_threshold=float('inf')

    def bm25_scores(self, query):
        q=self.words.transform([query]).astype(np.float32)
        q.data[:]=1.
        return np.asarray((self.bm@q.T).toarray()).ravel(),q

    def features(self, query, pool=30, bm_query=None):
        bm,q=self.bm25_scores(query) if bm_query is None else bm_query
        char=np.asarray((self.char_matrix@self.chars.transform([query]).T).toarray()).ravel()
        vec=normalize(self.svd.transform(self.tfidf.transform(q)))[0]
        dense=self.latent@vec
        orders=[topk(bm,pool),topk(char,pool),topk(dense,pool)]
        idx=np.unique(np.concatenate(orders))
        rr=[]
        for order in orders:
            rank=np.zeros(len(self.docs),dtype=float)
            rank[order]=1/(60+np.arange(len(order))+1)
            rr.append(rank[idx])
        feats=np.column_stack((bm[idx]/max(float(bm.max()),1e-9),char[idx],dense[idx],*rr))
        return idx, feats, bm, char, dense

    @staticmethod
    def lexical_margin(bm):
        top=topk(bm,2)
        return float((bm[top[0]]-bm[top[1]])/max(bm[top[0]],1e-9))

    def rank(self, query, pool=30, method="learned"):
        if method in ("bm25","cascade"):
            bm,q=self.bm25_scores(query)
            path=method=="bm25" or self.lexical_margin(bm)>=self.cascade_threshold
            if path:
                selected=topk(bm,pool)
                return selected,bm[selected]
            # Reuse the lexical score on the expensive branch.
            method="learned"
            idx,x,*_=self.features(query,pool,(bm,q))
        elif method=="char":
            score=np.asarray((self.char_matrix@self.chars.transform([query]).T).toarray()).ravel()
            selected=topk(score,pool);return selected,score[selected]
        elif method=="latent":
            q=self.words.transform([query]).astype(np.float32);q.data[:]=1.
            score=self.latent@normalize(self.svd.transform(self.tfidf.transform(q)))[0]
            selected=topk(score,pool);return selected,score[selected]
        else:
            idx,x,*_=self.features(query,pool)
        if method=="rrf": scores=x[:,3:].sum(axis=1)
        elif method=="learned" and self.ranker is not None: scores=self.ranker.predict_proba(x)[:,1]
        else: raise ValueError(f"Unknown or untrained ranker: {method}")
        order=topk(scores,pool)
        return idx[order],scores[order]

    def choose_cascade(self,queries,qrels,pool=30,allowed_loss=.01):
        """Selection-only compute-budget tradeoff; no test labels used."""
        margins=[];cheap=[];full=[]
        for qid,relev in qrels.items():
            bm,_=self.bm25_scores(queries[qid])
            margins.append(self.lexical_margin(bm))
            cheap.append(quality(self.ids[topk(bm,pool)],relev,10)["ndcg"])
            idx,_=self.rank(queries[qid],pool,"learned")
            full.append(quality(self.ids[idx],relev,10)["ndcg"])
        margins,cheap,full=map(np.asarray,(margins,cheap,full))
        choices=[]
        for t in np.r_[np.unique(margins),np.inf]:
            use_cheap=margins>=t;score=np.where(use_cheap,cheap,full).mean()
            if score>=full.mean()-allowed_loss:choices.append((use_cheap.mean(),score,t))
        coverage,score,t=max(choices)
        self.cascade_threshold=float(t)
        return {"threshold":float(t) if np.isfinite(t) else None,"validation_fast_path":float(coverage),"validation_ndcg":float(score),"allowed_ndcg_loss":allowed_loss}

    def train(self, queries, qrels, pool=30, negatives=20):
        features,labels=[],[]
        for qid,relevant in qrels.items():
            idx,x,*_=self.features(queries[qid],pool)
            y=np.isin(self.ids[idx],list(relevant))
            order=topk(x[:,3:].sum(axis=1),len(idx))
            keep=np.r_[np.flatnonzero(y),order[~y[order]][:negatives]]
            features.extend(x[keep]);labels.extend(y[keep])
        if len(set(labels))<2: raise ValueError("Need positive and negative candidate labels")
        self.ranker=make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,class_weight="balanced",random_state=42))
        self.ranker.fit(features,labels)
        return len(labels)

def quality(retrieved,relevant,k=10):
    cut=list(retrieved)[:k]
    hit=np.array([int(z in relevant) for z in cut])
    dcg=float((hit/np.log2(np.arange(len(hit))+2)).sum())
    ideal=sum(1/np.log2(np.arange(min(k,len(relevant)))+2))
    return {"recall":float(hit.sum()/max(len(relevant),1)),"ndcg":dcg/ideal if ideal else 0.,
            "mrr":float(1/(np.flatnonzero(hit)[0]+1)) if hit.any() else 0.,"success":bool(hit.any())}

def confidence(scores):
    return float(scores[0]) if len(scores) else 0.

def gate_threshold(scores, hits, target=.9):
    """Select validation threshold to maximize coverage among empirical precision targets.
    No coverage guarantee: report held-out outcomes instead of claiming calibration theorem.
    """
    scores=np.asarray(scores); hits=np.asarray(hits,dtype=bool)
    if len(scores)!=len(hits) or len(scores)==0: raise ValueError("Invalid calibration set")
    choices=[]
    for t in np.unique(scores):
        accept=scores>=t
        if accept.sum()>=10 and hits[accept].mean()>=target: choices.append((accept.sum(),-t,t))
    return float(max(choices)[2]) if choices else float(np.nextafter(scores.max(),np.inf))
