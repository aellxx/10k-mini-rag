# 📊 10-K Analyst

A retrieval-augmented generation (RAG) demo. Upload 10-Ks (or any PDF, HTML or text document), ask a question, and it answers only from your documents, with numbered citations.

**Stack:** OpenAI embeddings (`text-embedding-3-small`) + GPT (`gpt-4o-mini`), FAISS (local vector store), Streamlit.

## Two modes
- **Upload files (default):** drop in PDFs, HTML, TXT or MD. Each file is chunked and embedded in memory (cached, so it only happens once per file). Nothing is written to disk.
- **Preloaded 10-Ks (optional):** run `ingest.py` once to download filings from SEC EDGAR and save FAISS indexes, so the app is ready to demo with no uploads.

## Features
- **Section-aware chunking:** splits each 10-K into its standard Items (1 Business, 1A Risk Factors, 7 MD&A…), keeps paragraphs and tables whole, and prefixes each chunk with company, year and section before embedding.
- **Fixed-window chunking** as a baseline, plus a **side-by-side tab** comparing what each index retrieves for the same query.
- **Query rewriting:** turns "What are their goals?" into an "Identify …" query with 10-K vocabulary, which retrieves better.
- **Comparisons:** select several companies and it retrieves the top excerpts from *each*, so answers stay balanced.
- **Filters:** by company and by 10-K Item.

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
streamlit run app.py          # upload mode works right away

# Optional: preload 10-Ks (downloads from SEC EDGAR; costs a few cents to embed)
python ingest.py --tickers AAPL NVDA TSLA --email you@school.edu
```

The SEC asks for a contact email in the User-Agent header, which is what `--email` is for.
If downloading doesn't work, save the 10-K HTML from EDGAR yourself and run:

```bash
python ingest.py --tickers AAPL --local AAPL_10k.htm --fiscal-years 2025
```

Optional environment variables: `CHAT_MODEL` (default `gpt-4o-mini`), `EMBED_MODEL` (default `text-embedding-3-small`; the app uses whatever model built the index).

## Deploy (Streamlit Community Cloud)
1. Upload mode needs nothing extra. For preloaded mode, run `ingest.py` locally and **commit the `index/` folder** (a few MB), because the cloud app can't keep files it writes.
2. Push to GitHub, create the app on share.streamlit.io, and add `OPENAI_API_KEY` under **Settings → Secrets**:
   ```toml
   OPENAI_API_KEY = "sk-..."
   ```
3. Never commit your key. `.streamlit/secrets.toml` is in `.gitignore`.

## Files
| File | What it does |
|---|---|
| `ingest.py` | Download → HTML to text → split into Items → chunk two ways → embed → save FAISS indexes |
| `app.py` | Streamlit UI: upload → chunk + embed in memory (or load preloaded indexes) → query rewrite → FAISS search with filters → streamed GPT answer with citations |
| `index/` | `section/` and `fixed/` indexes (`faiss.index` + `chunks.json`) and `meta.json` |

## Notes
- Executive officer changes usually appear in 10-K Item 1 ("Information about our Executive Officers") or Item 10, but many companies incorporate Item 10 from their proxy statement, and mid-year changes are filed in 8-K Item 5.02. The app will say when the excerpts don't cover it.
- Scanned PDFs (images only) have no text to extract and aren't supported. HTML 10-Ks from EDGAR give the cleanest results, especially for tables.
- Section detection is heuristic: some filings format headings unusually. `ingest.py` prints which Items it found for each company.
