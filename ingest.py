"""Build the vector indexes for the 10-K Analyst demo.

Downloads each company's latest 10-K from SEC EDGAR, splits it into the standard
10-K Items, chunks it two ways (fixed windows vs. section-aware), embeds the chunks
with OpenAI, and saves a FAISS index per chunking strategy under ./index.

Usage:
    python ingest.py --tickers AAPL NVDA TSLA --email you@school.edu
    python ingest.py --local data/raw/AAPL.html --tickers AAPL   # use a file you downloaded
"""


import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
import requests
from bs4 import BeautifulSoup
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # OPENAI_API_KEY, EMBED_MODEL from .env

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "index"
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

MAX_CHARS = 3000      # ~750 tokens per chunk
FIXED_OVERLAP = 300   # chars of overlap for fixed windows

ITEM_TITLES = {
    "1": "Business", "1A": "Risk Factors", "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity", "2": "Properties", "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures", "5": "Market for Common Equity",
    "6": "[Reserved]", "7": "Management's Discussion and Analysis (MD&A)",
    "7A": "Market Risk Disclosures", "8": "Financial Statements",
    "9": "Changes in and Disagreements with Accountants", "9A": "Controls and Procedures",
    "9B": "Other Information", "9C": "Foreign Jurisdiction Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation", "12": "Security Ownership",
    "13": "Certain Relationships and Related Transactions", "14": "Principal Accountant Fees",
    "15": "Exhibits and Financial Statement Schedules", "16": "Form 10-K Summary",
}
ITEM_RE = re.compile(r"^item\s+(\d{1,2}[a-c]?)\b", re.IGNORECASE | re.MULTILINE)


# ---------------------------------------------------------------- download

def sec_get(url: str, email: str) -> requests.Response:
    # SEC asks for a descriptive User-Agent with contact info and <= 10 requests/second.
    resp = requests.get(url, headers={"User-Agent": f"10-K RAG demo {email}"}, timeout=60)
    resp.raise_for_status()
    time.sleep(0.2)
    return resp


def latest_10k(ticker: str, email: str) -> dict:
    tickers = sec_get("https://www.sec.gov/files/company_tickers.json", email).json()
    match = next((t for t in tickers.values() if t["ticker"].upper() == ticker.upper()), None)
    if not match:
        raise ValueError(f"Ticker {ticker} not found on EDGAR")
    cik = int(match["cik_str"])
    subs = sec_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", email).json()
    recent = subs["filings"]["recent"]
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            acc = recent["accessionNumber"][i].replace("-", "")
            doc = recent["primaryDocument"][i]
            return {
                "ticker": ticker.upper(),
                "name": subs["name"],
                "fiscal_year": recent["reportDate"][i][:4],
                "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}",
            }
    raise ValueError(f"No 10-K found for {ticker}")


# ---------------------------------------------------------------- parsing

def html_to_text(html: str) -> str:
    """Plain text with one paragraph per line. Table rows become '| a | b' lines."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        tag.decompose()  # hidden inline-XBRL header
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c and c not in {"$", "%", ")", "("}]
            if cells:
                rows.append("| " + " | ".join(cells))
        table.replace_with("\n" + "\n".join(rows) + "\n")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for tag in soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
        tag.append("\n")

    lines = []
    for line in soup.get_text().splitlines():
        line = re.sub(r"\s+", " ", line.replace("\xa0", " ")).strip()
        if line and not re.fullmatch(r"\d{1,3}", line):  # drop bare page numbers
            lines.append(line)
    return "\n".join(lines)


def split_items(text: str) -> list[dict]:
    """Find each 10-K Item. The table of contents also lists every Item, so for each
    Item we keep the heading followed by the longest stretch of text."""
    matches = [m for m in ITEM_RE.finditer(text) if m.group(1).upper() in ITEM_TITLES]
    if not matches:
        return [{"item": "", "title": "Full document", "start": 0, "end": len(text)}]

    best = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        key = m.group(1).upper()
        if key not in best or end - m.start() > best[key][1] - best[key][0]:
            best[key] = (m.start(), end)

    starts = sorted((start, key) for key, (start, _) in best.items())
    sections = []
    for i, (start, key) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        sections.append({"item": key, "title": ITEM_TITLES[key], "start": start, "end": end})
    return sections


# ---------------------------------------------------------------- chunking

def blocks_of(text: str) -> list[str]:
    """Paragraphs, with consecutive table rows grouped so tables stay together."""
    blocks, table = [], []
    for line in text.split("\n"):
        if line.startswith("| "):
            table.append(line)
            continue
        if table:
            blocks.append("\n".join(table))
            table = []
        blocks.append(line)
    if table:
        blocks.append("\n".join(table))
    return blocks


def split_long(block: str, max_chars: int) -> list[str]:
    """Split one oversized block: tables by rows, prose by sentences."""
    parts = block.split("\n") if block.startswith("| ") else re.split(r"(?<=[.!?])\s+", block)
    sep = "\n" if block.startswith("| ") else " "
    out, cur = [], ""
    for p in parts:
        while len(p) > max_chars:  # pathological: no sentence breaks
            out.append(p[:max_chars])
            p = p[max_chars:]
        if cur and len(cur) + len(p) + 1 > max_chars:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}{sep}{p}" if cur else p
    if cur:
        out.append(cur)
    return out


def section_chunks(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Pack whole paragraphs/tables into chunks; carry the last paragraph over as overlap."""
    chunks, cur = [], []
    for block in blocks_of(text):
        pieces = split_long(block, max_chars) if len(block) > max_chars else [block]
        for piece in pieces:
            if cur and sum(len(b) + 1 for b in cur) + len(piece) > max_chars:
                chunks.append("\n".join(cur))
                tail = cur[-1]
                cur = [tail] if len(tail) < max_chars // 4 and not tail.startswith("| ") else []
            cur.append(piece)
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def chunk_filing(text: str, filing: dict) -> dict[str, list[dict]]:
    sections = split_items(text)
    base = {"ticker": filing["ticker"], "company": filing["name"],
            "fiscal_year": filing["fiscal_year"], "url": filing["url"]}

    # Section-aware: chunk inside each Item and prefix a header with the metadata.
    section = []
    for s in sections:
        label = f"Item {s['item']}. {s['title']}" if s["item"] else s["title"]
        header = f"[{filing['name']} ({filing['ticker']}) 10-K FY{filing['fiscal_year']}: {label}]"
        for body in section_chunks(text[s["start"]:s["end"]]):
            section.append({**base, "item": s["item"], "section": label,
                            "text": body, "embed_text": f"{header}\n{body}"})

    # Fixed: blind character windows over the whole document, no header.
    fixed, step = [], MAX_CHARS - FIXED_OVERLAP
    for start in range(0, len(text), step):
        body = text[start:start + MAX_CHARS]
        s = next((s for s in sections if s["start"] <= start < s["end"]), sections[0])
        label = f"Item {s['item']}. {s['title']}" if s["item"] else s["title"]
        fixed.append({**base, "item": s["item"], "section": label,
                      "text": body, "embed_text": body})
    return {"section": section, "fixed": fixed}


# ---------------------------------------------------------------- embedding

def embed(texts: list[str], batch: int = 100) -> np.ndarray:
    client = OpenAI()
    vecs = []
    for i in range(0, len(texts), batch):
        for attempt in range(5):
            try:
                resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + batch])
                break
            except Exception as e:  # rate limit / transient
                if attempt == 4:
                    raise
                print(f"  retrying embeddings ({e.__class__.__name__})")
                time.sleep(2 ** attempt)
        vecs.extend(d.embedding for d in resp.data)
        print(f"  embedded {min(i + batch, len(texts))}/{len(texts)}")
    arr = np.array(vecs, dtype="float32")
    faiss.normalize_L2(arr)  # cosine similarity via inner product
    return arr


def save_index(strategy: str, chunks: list[dict], embed_fn=embed) -> None:
    out = INDEX_DIR / strategy
    out.mkdir(parents=True, exist_ok=True)
    vecs = embed_fn([c["embed_text"] for c in chunks])
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(out / "faiss.index"))
    records = [{k: v for k, v in c.items() if k != "embed_text"} for c in chunks]
    (out / "chunks.json").write_text(json.dumps(records))
    print(f"Saved {strategy} index: {len(chunks)} chunks")


# ---------------------------------------------------------------- main

def main(argv=None, embed_fn=embed):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=["AAPL", "NVDA", "TSLA"])
    ap.add_argument("--email", help="Contact email for the SEC User-Agent header (required to download)")
    ap.add_argument("--local", nargs="*", default=[],
                    help="Local 10-K HTML files, one per ticker in the same order (skips downloading)")
    ap.add_argument("--fiscal-years", nargs="*", default=[], help="Fiscal years for --local files")
    args = ap.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks = {"section": [], "fixed": []}
    filings = []
    for i, ticker in enumerate(args.tickers):
        if i < len(args.local):
            html = Path(args.local[i]).read_text(errors="ignore")
            fy = args.fiscal_years[i] if i < len(args.fiscal_years) else "?"
            filing = {"ticker": ticker.upper(), "name": ticker.upper(), "fiscal_year": fy, "url": str(args.local[i])}
        else:
            if not args.email:
                ap.error("--email is required to download from SEC EDGAR")
            filing = latest_10k(ticker, args.email)
            cache = RAW_DIR / f"{filing['ticker']}_{filing['fiscal_year']}.html"
            if not cache.exists():
                print(f"Downloading {filing['name']} 10-K FY{filing['fiscal_year']}")
                cache.write_text(sec_get(filing["url"], args.email).text)
            html = cache.read_text()

        text = html_to_text(html)
        chunks = chunk_filing(text, filing)
        items = sorted({c["item"] for c in chunks["section"]}, key=lambda k: (int(re.sub(r"\D", "", k) or 0), k))
        print(f"{filing['ticker']}: {len(text):,} chars, items found: {', '.join(items) or 'none'}, "
              f"{len(chunks['section'])} section chunks, {len(chunks['fixed'])} fixed chunks")
        for k in all_chunks:
            all_chunks[k].extend(chunks[k])
        filings.append(filing)

    for strategy, chunks in all_chunks.items():
        save_index(strategy, chunks, embed_fn)
    meta = {"embed_model": EMBED_MODEL, "filings": filings,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (INDEX_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print("Done. Run: streamlit run app.py")


if __name__ == "__main__":
    main()
