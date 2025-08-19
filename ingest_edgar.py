import os,re,json,pathlib,argparse,datetime as dt
import polars as pl
from tqdm import tqdm
from sec_api import SECClient,normalize_ticker,cik_str
import yaml
CONF_PATH="/Users/bohanhou/PycharmProjects/SENTIMENTTEST/config.yaml"
def load_conf(path=CONF_PATH):
    with open(path,"r") as f:
        return yaml.safe_load(f)
def load_universe(csvpath:str)->list[str]:
    df = pl.read_csv(csvpath)
    if"ticker" not in df.columns:
        raise ValueError("Universe CSV must have a title")
    return [t.strip().upper() for t in df["ticker"].to_list() if t and isinstance(t,str)]
def fetch_ticker_map(clients:SECClient,url:str)->dict[str,int]:
    #fetch data
    data = clients.get_json(url,sleep=0.5)
    mapping = {}
    if isinstance(data,list):
        for row in data:
            mapping[row["ticker"].upper()] = int(row["cik_str"])
    else:
        for _,row in data.items():
            mapping[row["ticker"].upper()] = int(row["cik_str"])
        return mapping
def get_company_submission(client:SECClient,cik_int:int,base_submissions:str)->dict:
    url = f"{base_submissions}/CIK{cik_str(cik_int)}.json"
    return client.get_json(url)
def build_manifest_row(cik:int,ticker:str,company:str,form:str,filing_date:str,acceptance:str,accession:str,primary_doc:str,archives_base:str)->dict:
    accession_nodashes = accession.replace("-","")
    primary_url = f"{archives_base}/edgar/data/{int(cik)}/{accession_nodashes}/{primary_doc}"
    return{
        "cik":int(cik),
        "ticker":ticker,
        "company":company,
        "form":form,
        "filing_date":filing_date,
        "acceptance_datetime":acceptance,
        "accession_number":accession,
        "primary_doc":primary_doc,
        "primary_url":primary_url,
    }
def within(d:str,start:str,end:str)->bool:
    return(d>=start) and (d<=end)
def main():
    conf = load_conf()
    ua = conf["sec"]["user_agent"]
    base_sub = conf["sec"]["base_submissions"]
    base_arc = conf["sec"]["base_archives"]
    tickers_url = conf["sec"]["tickers_url"]
    forms = set(conf["universe"]["form"])
    start = conf["universe"]["start_date"]
    end = conf["universe"]["end_date"]
    uni_path = conf["universe"]["path"]
    raw_dir = conf["io"]["raw_dir"]
    manifest_path = conf["io"]["manifest_path"]
    os.makedirs(os.path.dirname(manifest_path),exist_ok=True)
    client = SECClient(ua)
    tickers = load_universe(uni_path)
    tmap=fetch_ticker_map(client,tickers_url)
    rows= []
    for t in tqdm(tickers,desc = "Tickers"):
        cik = tmap.get(t)
        if cik is None:
            print(f"[Warn] ticker not found in sec map:{t}")
            continue

        sub = get_company_submission(client,cik,base_sub)

        recent=sub.get("filings",{}).get("recent",{})
        for i in range(len(recent.get("form",[]))):
            form = recent["form"][i]
            if form not in forms:
                continue
            filing_date = recent["filingDate"][i]
            acceptance = recent["acceptanceDateTime"][i]
            accession = recent["accessionNumber"][i]
            primary_doc = recent["primaryDocument"][i]
            company = sub.get("name", "")
            if not within(filing_date, start, end):
                continue
            rows.append(
                build_manifest_row(cik, t, company, form, filing_date, acceptance, accession, primary_doc, base_arc))

    if not rows:
        print("No filings found for given universe/time range.")
        return
    man = pl.DataFrame(rows)
    man = man.unique(subset=["cik","accession_number"],keep="first")

    man.write_parquet(manifest_path)
    print(f"wrote manifest:{manifest_path}({man.height}rows")

    #download raw html

    for r in tqdm(man.iter_rows(named=True),desc="Downloading fillings"):
        cik = r["cik"]
        acc_nodash= r["accession_number"].replace("-","")
        out_path = os.path.join(raw_dir,f"{int(cik):010d}",f"{acc_nodash}.html")
        try:
            client.download_to(r["primary_url"], out_path, sleep=0.25)
        except Exception as e:
            print(f"[ERR] {r['primary_url']} -> {e}")



if __name__=="__main__":
    main()




