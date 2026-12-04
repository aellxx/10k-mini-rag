"""10-K Analyst: ask questions about public 10-K filings, answered with citations."""

import json
import os
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # OPENAI_API_KEY etc. from .env; real env vars take precedence

INDEX_DIR = Path(__file__).parent / "index"

EXAMPLES = [
    "What are the company's key strategic goals?",
    "Who are the executive officers, and were there any changes?",
    "Compare the biggest risk factors.",
    "How did revenue change and what drove it?",
]

REWRITE_PROMPT = """Rewrite the user's question as a retrieval query for vector search over 10-K filings.
Phrase it as an instruction starting with "Identify", and include specific keywords and synonyms
that are likely to appear in a 10-K. Return only the query, one sentence."""

ANSWER_PROMPT = """You are a financial analyst assistant. Answer the question using ONLY the numbered
excerpts from 10-K filings below. Cite the excerpt number in brackets after each claim, like [2].
If the excerpts don't contain the answer, say what is missing instead of guessing.
When several companies are involved, organize the answer by company. Be concise and specific."""


def setting(name: str, default: str | None = None) -> str | None:
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # no secrets.toml
        pass
    return os.getenv(name, default)


CHAT_MODEL = setting("CHAT_MODEL", "gpt-4o-mini")


# ---------------------------------------------------------------- data + models

@st.cache_resource
def load_meta() -> dict:
    return json.loads((INDEX_DIR / "meta.json").read_text())


@st.cache_resource
def load_index(strategy: str):
    index = faiss.read_index(str(INDEX_DIR / strategy / "faiss.index"))
    chunks = json.loads((INDEX_DIR / strategy / "chunks.json").read_text())
    return index, chunks


@st.cache_resource
def client() -> OpenAI:
    return OpenAI(api_key=setting("OPENAI_API_KEY"))


@st.cache_data(show_spinner=False)
def embed_query(text: str, model: str) -> np.ndarray:
    vec = np.array([client().embeddings.create(model=model, input=[text]).data[0].embedding], dtype="float32")
    faiss.normalize_L2(vec)
    return vec


@st.cache_data(show_spinner=False)
def rewrite_query(question: str) -> str:
    resp = client().chat.completions.create(
        model=CHAT_MODEL, temperature=0,
        messages=[{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": question}],
    )
    return resp.choices[0].message.content.strip()


def retrieve(query: str, strategy: str, tickers: list[str], items: list[str], k: int) -> list[dict]:
    """Top-k chunks. With several companies, take top-k from each so comparisons stay balanced."""
    index, chunks = load_index(strategy)
    scores, ids = index.search(embed_query(query, load_meta()["embed_model"]), index.ntotal)
    per_company = len(tickers) > 1
    taken, results = {}, []
    for score, i in zip(scores[0], ids[0]):
        c = chunks[i]
        if c["ticker"] not in tickers or (items and c["item"] not in items):
            continue
        bucket = c["ticker"] if per_company else "all"
        if taken.get(bucket, 0) >= k:
            continue
        taken[bucket] = taken.get(bucket, 0) + 1
        results.append({**c, "score": float(score)})
        if len(results) >= k * (len(tickers) if per_company else 1):
            break
    return results


def stream_answer(question: str, sources: list[dict]):
    excerpts = "\n\n".join(
        f"[{n}] {s['ticker']} 10-K FY{s['fiscal_year']}, {s['section']}\n{s['text']}"
        for n, s in enumerate(sources, 1)
    )
    stream = client().chat.completions.create(
        model=CHAT_MODEL, temperature=0.2, stream=True,
        messages=[
            {"role": "system", "content": ANSWER_PROMPT},
            {"role": "user", "content": f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}"},
        ],
    )
    for event in stream:
        if event.choices and event.choices[0].delta.content:
            yield event.choices[0].delta.content


def show_sources(sources: list[dict], preview: int | None = None) -> None:
    for n, s in enumerate(sources, 1):
        with st.expander(f"[{n}] {s['ticker']} · {s['section']} · similarity {s['score']:.2f}"):
            text = s["text"] if preview is None else s["text"][:preview] + "…"
            st.text(text)


# ---------------------------------------------------------------- UI

st.set_page_config(page_title="10-K Analyst", page_icon="📊", layout="wide")
st.title("📊 10-K Analyst")
st.caption("Retrieval-augmented answers from public SEC 10-K filings, with citations. "
           "Built with OpenAI embeddings + GPT, FAISS and Streamlit.")

if not (INDEX_DIR / "meta.json").exists():
    st.error("No index found. Run `python ingest.py --email you@school.edu` first.")
    st.stop()
if not setting("OPENAI_API_KEY"):
    st.error("Set OPENAI_API_KEY in .env, as an environment variable, or in .streamlit/secrets.toml.")
    st.stop()

meta = load_meta()
filings = {f["ticker"]: f for f in meta["filings"]}
strategies = [s for s in ("section", "fixed") if (INDEX_DIR / s / "faiss.index").exists()]

with st.sidebar:
    st.header("Settings")
    tickers = st.multiselect("Companies", list(filings), default=list(filings),
                             format_func=lambda t: f"{t} (FY{filings[t]['fiscal_year']})")
    strategy = st.radio("Chunking", strategies,
                        format_func={"section": "Section-aware", "fixed": "Fixed windows"}.get,
                        help="Section-aware chunks follow 10-K Items and keep paragraphs and tables whole. "
                             "Fixed windows cut every 3,000 characters.")
    all_items = sorted({c["item"] for c in load_index(strategies[0])[1] if c["item"]},
                       key=lambda k: (int("".join(ch for ch in k if ch.isdigit())), k))
    items = st.multiselect("Only these 10-K Items (optional)", all_items)
    k = st.slider("Excerpts per company", 2, 10, 4)
    use_rewrite = st.toggle("Rewrite query for retrieval", value=True,
                            help='Turns "What are their goals?" into an "Identify ..." query with 10-K keywords.')
    st.divider()
    st.caption(f"Chat: `{CHAT_MODEL}` · Embeddings: `{meta['embed_model']}`")
    for f in meta["filings"]:
        st.caption(f"[{f['ticker']} 10-K FY{f['fiscal_year']}]({f['url']})")


def pick(example: str) -> None:
    st.session_state.question = example
    st.session_state.run = True


cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    col.button(ex, on_click=pick, args=(ex,), use_container_width=True)

question = st.text_input("Ask about the filings", key="question",
                         placeholder="e.g. What does Nvidia say about export controls?")
run = st.button("Ask", type="primary") or st.session_state.pop("run", False)

if run and question and tickers:
    query = rewrite_query(question) if use_rewrite else question
    if use_rewrite:
        st.caption(f"🔎 Retrieval query: *{query}*")

    tab_answer, tab_compare = st.tabs(["Answer", "Fixed vs. section-aware retrieval"])
    with tab_answer:
        with st.spinner("Searching filings..."):
            sources = retrieve(query, strategy, tickers, items, k)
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
            left, right = st.columns(2)
            for col, strat, label in ((left, "fixed", "Fixed windows"), (right, "section", "Section-aware")):
                with col:
                    st.markdown(f"**{label}**")
                    show_sources(retrieve(query, strat, tickers, items, k), preview=600)
elif run and not tickers:
    st.warning("Pick at least one company.")
