"""Document Analyst: upload any documents (or use preloaded 10-Ks) and ask questions, answered with citations."""

import io
import json
import os
import sys
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
from openai import OpenAI

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from ingest import chunk_filing, html_to_text  # noqa: E402

INDEX_DIR = ROOT / "index"
STRATEGY_NAMES = {"section": "Section-aware", "fixed": "Fixed windows"}

EXAMPLES = [
    "What are the key strategic goals?",
    "Who are the executive officers, and were there any changes?",
    "Summarize the biggest risk factors.",
    "How did revenue change and what drove it?",
]

REWRITE_PROMPT = """Rewrite the user's question as a retrieval query for vector search over business
documents such as 10-K filings. Phrase it as an instruction starting with "Identify", and include
specific keywords and synonyms likely to appear in the documents. Return only the query, one sentence."""

ANSWER_PROMPT = """You are a research analyst assistant. Answer the question using ONLY the numbered
document excerpts below. Cite the excerpt number in brackets after each claim, like [2].
If the excerpts don't contain the answer, say what is missing instead of guessing.
When several documents or companies are involved, organize the answer by document. Be concise and specific."""

# ---- "How can we help?" opportunity brief. Works on any document: 10-K, annual report, RFP, spec,
# press release, pitch deck, research paper.

FIRM_CAPABILITIES = [
    "Embedded Systems", "Vision Systems", "Connectivity", "IoT", "UI / UX", "Wearable Technology",
    "Medical and Consumer Electronics", "Machine Learning / AI", "Industrial Design", "System Architecture",
    "Firmware Development", "Human-Centered Design", "PCB Layout", "Analog Circuit Design",
]
CAPABILITIES_TEXT = ", ".join(FIRM_CAPABILITIES[:-1]) + ", and " + FIRM_CAPABILITIES[-1]

OPPORTUNITY_QUESTION = ("As a company that specializes in {capabilities}, "
                        "how can we help {company} achieve their goals?")

# The question is mostly about *us*, so searching with it finds little. These queries look for the
# organization's needs instead, worded generically so they match any kind of document.
OPPORTUNITY_QUERIES = [
    "Identify the organization's goals, strategy, priorities, mission and growth plans.",
    "Identify products, services, platforms, roadmap and new initiatives.",
    "Identify research and development, engineering work, technology investments and innovation.",
    "Identify hardware, devices, sensors, electronics, software and connected systems.",
    "Identify manufacturing, operations, supply chain, suppliers and partners.",
    "Identify challenges, risks, problems, requirements and unmet needs.",
    "Identify regulatory, safety, quality, certification and compliance requirements.",
]

OPPORTUNITY_PROMPT = """You are a business development strategist at an engineering services firm.
Our firm's capabilities: {capabilities}.

The excerpts can come from any kind of document: an annual report or 10-K, an RFP, a product spec,
a press release, a pitch deck, a research paper. Using ONLY the numbered excerpts as evidence about
the organization, write an opportunity brief. If the excerpts come from several organizations,
write one brief per organization. Each brief has:
1. **Goals**: the organization's goals, priorities or stated needs, each with a citation like [2].
   For an RFP or spec, these are its requirements.
2. **Where we can help**: 3 to 5 specific opportunities. For each, name the goal, challenge or
   requirement it addresses (cite the excerpt), which of our capabilities apply, and what we would do.
3. **Conversation starters**: 2 questions to ask the organization that would confirm the need.

Rules: our capabilities are given, never attribute them to the documents. Only propose a capability
where the excerpts show a real need, and don't force every capability in. Label any inference as an
inference. If the excerpts are too thin to support an opportunity, say what is missing."""


def setting(name: str, default: str | None = None) -> str | None:
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # no secrets.toml
        pass
    return os.getenv(name, default)


CHAT_MODEL = setting("CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = setting("EMBED_MODEL", "text-embedding-3-small")


# ---------------------------------------------------------------- OpenAI

@st.cache_resource
def client() -> OpenAI:
    return OpenAI(api_key=setting("OPENAI_API_KEY"))


def embed_texts(texts: list[str], model: str, batch: int = 100) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), batch):
        resp = client().embeddings.create(model=model, input=texts[i:i + batch])
        vecs.extend(d.embedding for d in resp.data)
    arr = np.array(vecs, dtype="float32")
    faiss.normalize_L2(arr)  # cosine similarity via inner product
    return arr


@st.cache_data(show_spinner=False)
def embed_query(text: str, model: str) -> np.ndarray:
    return embed_texts([text], model)


@st.cache_data(show_spinner=False)
def rewrite_query(question: str) -> str:
    resp = client().chat.completions.create(
        model=CHAT_MODEL, temperature=0,
        messages=[{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": question}],
    )
    return resp.choices[0].message.content.strip()


# ---------------------------------------------------------------- documents

def read_upload(name: str, data: bytes) -> str:
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        pages = PdfReader(io.BytesIO(data)).pages
        lines = (line.strip() for p in pages for line in (p.extract_text() or "").splitlines())
        return "\n".join(line for line in lines if line)
    raw = data.decode("utf-8", errors="ignore")
    if ext in (".htm", ".html"):
        return html_to_text(raw)
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


@st.cache_data(show_spinner=False, max_entries=30)
def process_upload(name: str, data: bytes, model: str) -> dict | None:
    """Chunk one uploaded file both ways and embed it. Cached, so re-runs don't re-embed."""
    text = read_upload(name, data)
    if not text.strip():
        return None
    label = Path(name).stem
    filing = {"ticker": label, "name": label, "fiscal_year": "", "url": name, "source": name}
    out = {}
    for strategy, chunks in chunk_filing(text, filing).items():
        out[strategy] = {
            "chunks": [{k: v for k, v in c.items() if k != "embed_text"} for c in chunks],
            "vecs": embed_texts([c["embed_text"] for c in chunks], model),
        }
    return out


def build_corpus(processed: list[dict]) -> dict:
    """Merge per-file chunks into one FAISS index per chunking strategy."""
    corpus = {}
    for strategy in STRATEGY_NAMES:
        chunks = [c for p in processed for c in p[strategy]["chunks"]]
        vecs = np.vstack([p[strategy]["vecs"] for p in processed])
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        corpus[strategy] = (index, chunks)
    return corpus


@st.cache_resource
def load_preloaded() -> tuple[dict, dict]:
    meta = json.loads((INDEX_DIR / "meta.json").read_text())
    corpus = {}
    for strategy in STRATEGY_NAMES:
        path = INDEX_DIR / strategy
        if (path / "faiss.index").exists():
            corpus[strategy] = (faiss.read_index(str(path / "faiss.index")),
                                json.loads((path / "chunks.json").read_text()))
    return corpus, meta


# ---------------------------------------------------------------- RAG

def retrieve(corpus: dict, strategy: str, query: str, model: str,
             docs: list[str], items: list[str], k: int) -> list[dict]:
    """Top-k chunks. With several documents, take top-k from each so comparisons stay balanced."""
    index, chunks = corpus[strategy]
    scores, ids = index.search(embed_query(query, model), index.ntotal)
    per_doc = len(docs) > 1
    taken, results = {}, []
    for score, i in zip(scores[0], ids[0]):
        c = chunks[i]
        if c["ticker"] not in docs or (items and c["item"] not in items):
            continue
        bucket = c["ticker"] if per_doc else "all"
        if taken.get(bucket, 0) >= k:
            continue
        taken[bucket] = taken.get(bucket, 0) + 1
        results.append({**c, "score": float(score)})
        if len(results) >= k * (len(docs) if per_doc else 1):
            break
    return results


def retrieve_many(corpus: dict, strategy: str, queries: list[str], model: str,
                  docs: list[str], items: list[str], k: int) -> list[dict]:
    """Run several queries, drop duplicate chunks, keep the best 2k per document."""
    best: dict[tuple, dict] = {}
    for q in queries:
        for r in retrieve(corpus, strategy, q, model, docs, items, k):
            key = (r["ticker"], r["section"], r["text"])
            if key not in best or r["score"] > best[key]["score"]:
                best[key] = r
    results = []
    for d in docs:
        mine = sorted((r for r in best.values() if r["ticker"] == d), key=lambda r: -r["score"])
        results += mine[: 2 * k]
    return results


def source_label(s: dict) -> str:
    return s.get("source") or f"{s['ticker']} 10-K FY{s['fiscal_year']}"


def stream_answer(question: str, sources: list[dict], system: str = ANSWER_PROMPT):
    excerpts = "\n\n".join(f"[{n}] {source_label(s)}, {s['section']}\n{s['text']}"
                           for n, s in enumerate(sources, 1))
    stream = client().chat.completions.create(
        model=CHAT_MODEL, temperature=0.2, stream=True,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}"}],
    )
    for event in stream:
        if event.choices and event.choices[0].delta.content:
            yield event.choices[0].delta.content


def show_sources(sources: list[dict], preview: int | None = None) -> None:
    for n, s in enumerate(sources, 1):
        with st.expander(f"[{n}] {source_label(s)} · {s['section']} · similarity {s['score']:.2f}"):
            st.text(s["text"] if preview is None else s["text"][:preview] + "…")


# ---------------------------------------------------------------- UI

st.set_page_config(page_title="Document Analyst", page_icon="📊", layout="wide")
st.title("📊 Document Analyst")
st.caption("Upload any documents (10-Ks, annual reports, RFPs, specs, articles), then ask questions. Answers come only from your documents, with citations. "
           "Built with OpenAI embeddings + GPT, FAISS and Streamlit.")

if not setting("OPENAI_API_KEY"):
    st.error("Set OPENAI_API_KEY as an environment variable or in .streamlit/secrets.toml.")
    st.stop()

has_preloaded = (INDEX_DIR / "meta.json").exists()
with st.sidebar:
    st.header("Documents")
    modes = ["Upload files"] + (["Preloaded 10-Ks"] if has_preloaded else [])
    mode = st.radio("Source", modes, label_visibility="collapsed")

if mode == "Upload files":
    files = st.file_uploader("Upload documents (PDF, HTML, TXT, MD)",
                             type=["pdf", "htm", "html", "txt", "md"], accept_multiple_files=True)
    if not files:
        st.info("Upload a document to start. Tip: any company's 10-K can be downloaded from "
                "[SEC EDGAR](https://www.sec.gov/edgar/search/) as HTML or PDF.")
        st.stop()
    processed = []
    for f in files:
        with st.spinner(f"Reading and embedding {f.name}..."):
            result = process_upload(f.name, f.getvalue(), EMBED_MODEL)
        if result is None:
            st.warning(f"No text found in {f.name} (scanned PDFs aren't supported).")
            continue
        processed.append(result)
        n_items = len({c["item"] for c in result["section"]["chunks"] if c["item"]})
        n_chunks = len(result["section"]["chunks"])
        st.caption(f"✅ {f.name}: {n_chunks} chunk{'s' * (n_chunks != 1)}"
                   + (f", {n_items} 10-K Items detected" if n_items else ""))
    if not processed:
        st.stop()
    corpus, model = build_corpus(processed), EMBED_MODEL
else:
    corpus, meta = load_preloaded()
    model = meta["embed_model"]

all_chunks = next(iter(corpus.values()))[1]
doc_names = list(dict.fromkeys(c["ticker"] for c in all_chunks))
labels = {c["ticker"]: source_label(c) for c in all_chunks}
strategies = list(corpus)

with st.sidebar:
    docs = st.multiselect("Search in", doc_names, default=doc_names, format_func=labels.get)
    st.header("Retrieval")
    strategy = st.radio("Chunking", strategies, format_func=STRATEGY_NAMES.get,
                        help="Section-aware chunks follow 10-K Items and keep paragraphs and tables whole. "
                             "Fixed windows cut every 3,000 characters.")
    all_items = sorted({c["item"] for c in all_chunks if c["item"]},
                       key=lambda k: (int("".join(ch for ch in k if ch.isdigit())), k))
    items = st.multiselect("Only these 10-K Items (optional)", all_items) if all_items else []
    k = st.slider("Excerpts per document", 2, 10, 4)
    use_rewrite = st.toggle("Rewrite query for retrieval", value=True,
                            help='Turns "What are their goals?" into an "Identify ..." query with document keywords.')
    st.divider()
    st.caption(f"Chat: `{CHAT_MODEL}` · Embeddings: `{model}`")


def pick(example: str) -> None:
    st.session_state.question = example
    st.session_state.run = True


for col, ex in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    col.button(ex, on_click=pick, args=(ex,), use_container_width=True)

question = st.text_input("Ask about your documents", key="question",
                         placeholder="e.g. What does the company say about export controls?")
run = st.button("Ask", type="primary") or st.session_state.pop("run", False)

if run and question and docs:
    query = rewrite_query(question) if use_rewrite else question
    if use_rewrite:
        st.caption(f"🔎 Retrieval query: *{query}*")

    tab_answer, tab_compare = st.tabs(["Answer", "Fixed vs. section-aware retrieval"])
    with tab_answer:
        with st.spinner("Searching documents..."):
            sources = retrieve(corpus, strategy, query, model, docs, items, k)
        if not sources:
            st.warning("No excerpts matched those filters.")
        else:
            st.write_stream(stream_answer(question, sources))
            st.subheader("Sources")
            show_sources(sources)

    with tab_compare:
        if len(strategies) < 2:
            st.info("Build both indexes with ingest.py to compare chunking strategies.")
        else:
            st.caption("Same query, top excerpts from each index. Look at where chunks start and end, "
                       "and whether tables and section context survive.")
            for col, strat in zip(st.columns(2), ("fixed", "section")):
                with col:
                    st.markdown(f"**{STRATEGY_NAMES[strat]}**")
                    show_sources(retrieve(corpus, strat, query, model, docs, items, k), preview=600)
elif run and not docs:
    st.warning("Pick at least one document.")

st.divider()
st.subheader("🤝 How can we help them?")
company_col, brief_col = st.columns([3, 2], vertical_alignment="bottom")
company = company_col.text_input(
    "Company or organization", placeholder="Leave blank to use the one(s) the documents describe",
    help="Fills in {company} in: " + OPPORTUNITY_QUESTION.format(capabilities="…", company="{company}"))
brief = brief_col.button("Write opportunity brief", use_container_width=True,
                         help="Matches the documents' goals and needs to our capabilities: " + CAPABILITIES_TEXT)

if brief and docs:
    who = company.strip() or "the organization(s) described in these documents"
    brief_question = OPPORTUNITY_QUESTION.format(capabilities=CAPABILITIES_TEXT, company=who)
    st.caption(f"💬 *{brief_question}*")
    with st.spinner(f"Searching documents with {len(OPPORTUNITY_QUERIES)} queries..."):
        sources = retrieve_many(corpus, strategy, OPPORTUNITY_QUERIES, model, docs, items, k)
    if not sources:
        st.warning("No excerpts matched those filters.")
    else:
        st.write_stream(stream_answer(brief_question, sources,
                                      system=OPPORTUNITY_PROMPT.format(capabilities=CAPABILITIES_TEXT)))
        st.subheader("Sources")
        show_sources(sources)
elif brief:
    st.warning("Pick at least one document.")
