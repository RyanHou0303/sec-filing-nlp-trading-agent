import os, re,json,glob
from datetime import datetime
from typing import List,Dict
import polars as pl
import torch
from pandas.io.parquet import to_parquet
from transformers import AutoTokenizer,AutoModelForSequenceClassification
PARSED_DIR ="/Users/bohanhou/PycharmProjects/SENTIMENTTEST/data/edgar/parsed"
OUT_DIR = "data/edgar/paragraph_scores"
FINBERT_MODEL = "yiyanghkust/finbert-tone"
BATCH_SIZE = 32
MIN_LEN = 50

UNCERTAINTY_KWS = (
    "uncertain", "uncertainty", "volatility", "risk", "risks",
    "variability", "unpredictable", "fluctuation", "fluctuations"
)
def month_from_acceptance(s:str)->str:
    if not s:
        return None
    s=s.replace("T"," ").replace("Z","")
    try:
        dt = datetime.fromisoformat(s.strip())
        return df.strftime("%Y-%m")
    except Exception:
        return s[:7]
def load_paragraph_rows() ->pl.DataFrame:
    rows:List[Dict]=[]
    for fp in glob.glob(f"{PARSED_DIR}/**/*.jsonl",recursive=True):
        with open(fp,"r",encoding="utf-8",errors="ignore") as f:
            for line in f:
                r=json.loads(line)
                print(r)
                para=r.get("paragraph","")

                if len(para)<MIN_LEN:
                    continue
                rows.append({
                    "cik": int(r["cik"]),
                    "ticker": r.get("ticker", None),
                    "accession": r["accession"],
                    "section": r["section"],  # "1A" or "7"
                    "acceptance_datetime": r["acceptance_datetime"],
                    "paragraph":para,
                    "char_len": int (r.get("char_len",len(para)))
                })
    if not rows:
        return pl.DataFrame(schema={
            "cik": pl.Int64, "ticker": pl.Utf8, "accession": pl.Utf8,
            "section": pl.Utf8, "acceptance_datetime": pl.Utf8,
            "paragraph": pl.Utf8, "char_len": pl.Int64
            })
    return pl.DataFrame(rows)
def finbert_score(text:List[str],tokenizer,model,device,bs=32):
    all_neg,all_neu,all_pos = [],[],[]
    model.eval()
    with torch.nograd():
        for i in range(0,len(text),bs):
            batch=texts[i:i+bs]
            enc=tokenizier(batch,padding=True,truncation=True,max_length=256,return_tensors="pt")
            enc = {k:v.to(device) for k,v in enc.items()}
            logits = model(**enc).logits
            probs=torch.softmax(logits,dim=-1).detach().cpu().numpy()
            for p in probs:
                neg, neu, pos = float(p[0]), float(p[1]), float(p[2])
                all_neg.append(neg);all_neu.append(neu); all_pos.append(pos)
    score =[p - n for p,n in zip(all_pos,all_neg)]
    return pl.DataFrame({
        "finbert_neg": all_neg,
        "finbert_neu": all_neu,
        "finbert_pos": all_pos,
        "score": score
    })

