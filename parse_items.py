
import os,re,json
import polars as pl
from bs4 import BeautifulSoup
CONF={
    "manifest":"/Users/bohanhou/PycharmProjects/SENTIMENTTEST/data/edgar/manifest.parquet",
    "raw_dir":"/Users/bohanhou/PycharmProjects/SENTIMENTTEST/data/edgar/raw",
    "parsed_dir":"/Users/bohanhou/PycharmProjects/SENTIMENTTEST/data/edgar/parsed",
    "items": ["1A","7"],
    "min_len": 50,
}
ITEM_PARTTERNS={
    "1A":re.compile(r"\bitem\s*1a\b.*risk factors",re.I),
    "7": re.compile(r"\bitem\s*7\b.*management(?:[’']s)? discussion",re.I)
}
NEXT_ITEM = re.compile(r"\bitem\s*[0-9]{1,2}[a-z]?\b", re.I)
def clean(s): return re.sub(r"\s+"," ",s).strip()
def extract_selections(html:str,items:list[str])->dict[str,str]:
    soup =BeautifulSoup(html,"lxml")
    text = "\n".join(soup.get_text("\n").splitlines())
    out,anchors={},[]
    for it in items:
        m = ITEM_PARTTERNS[it].search(text)
        if m: anchors.append((it,m.start()))
    anchors.sort(key=lambda x:x[1])
    for i,(it,s0) in enumerate(anchors):
        m_next=NEXT_ITEM.search(text,pos=s0+1)
        e0 = m_next.start() if (i < len(anchors) - 1 and m_next) else len(text)
        out[it] = clean(text[s0:e0])
    return out

def paragraphs(sec_text:str, min_len:int):
    parts = re.split(r"(?:\n{2,}|(?<=\.)\s{2,})", sec_text)
    for p in parts:
        p2 = clean(p)
        if len(p2) >= min_len:
            yield p2
def main():
    os.makedirs(CONF["parsed_dir"],exist_ok=True)
    man = pl.read_parquet(CONF["manifest"])
    for r in man.iter_rows(named=True):
        cik = int(r["cik"])
        acc = r["accession_number"].replace("-", "")
        in_path = os.path.join(CONF["raw_dir"], f"{cik:010d}", f"{acc}.html")
        if not os.path.exists(in_path):
            if not os.path.exists(in_path):
                continue
        html = open(in_path, "rb").read().decode("utf-8", errors="ignore")
        secs = extract_selections(html, CONF["items"])
        if not secs:
            continue
        out_dir = os.path.join(CONF["parsed_dir"], f"{cik:010d}")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{acc}.jsonl")
        with open(out_path, "w", encoding="utf-8") as fo:
            for it, txt in secs.items():
                for p in paragraphs(txt, CONF["min_len"]):
                    rec = {
                        "cik": cik,
                        "ticker": r["ticker"],
                        "accession": r["accession_number"],
                        "form": r["form"],
                        "filing_date": r["filing_date"],
                        "acceptance_datetime": r["acceptance_datetime"],
                        "section": it,
                        "paragraph": p,
                        "char_len": len(p),
                    }
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("Done: parsed JSONL in", CONF["parsed_dir"])

if __name__ == "__main__":
    main()
