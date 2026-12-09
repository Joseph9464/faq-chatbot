"""Read-only portfolio app for Streamlit Community Cloud."""
import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["LANGSMITH_TRACING"] = "false"

from src.documents import Chunk
from src.retrieval import Retriever
from src.workflow import Workflow

NAME = "operations-handbook.md"
SOURCE = (ROOT / "demo" / NAME).read_text(encoding="utf-8")
METRICS = json.loads((ROOT / "evaluation" / "summary.json").read_text(encoding="utf-8"))

class PublicRetriever:
    def __init__(self):
        self.engine = Retriever()
        self.chunks = [
            Chunk(str(i), "demo-handbook", NAME, {"type": "line", "start_line": i, "end_line": i}, line)
            for i, line in enumerate(SOURCE.splitlines(), 1)
            if line.strip() and not line.startswith("#")
        ]

    def search(self, workspace, query, method="bm25", k=5):
        if workspace != "public-demo" or method != "bm25":
            raise ValueError("Only BM25 on the fixed demo corpus is allowed.")
        return self.engine.rank(query, self.chunks, "bm25", k, scope="public-demo")

@st.cache_resource
def workflow():
    # The explicit documents route never invokes the SQL agent.
    return Workflow(PublicRetriever(), None, min_evidence_overlap=0.5)

st.set_page_config(page_title="Enterprise Agentic AI Platform", page_icon="📚", layout="wide")
st.title("Enterprise Agentic AI Platform")
st.caption("Research prototype · Obafèmi Joseph ALLAGBE · MSc ACSYON, University of Limoges")
st.markdown("[Source code and full platform](https://github.com/Joseph9464/faq-chatbot) · [Evaluation methodology](https://github.com/Joseph9464/faq-chatbot/blob/main/docs/benchmark.md)")
st.info("Read-only demo using the original BM25 retrieval and LangGraph workflow on a fictional handbook. No LLM generation, uploads or SQL execution. Do not enter personal or confidential information.")
demo, evaluation = st.tabs(["Interactive assistant", "Scientific evaluation"])
with demo:
    examples = [
        "How soon must a suspected security incident be reported?",
        "How often do managers review privileged access?",
        "What is the document recovery time objective?",
        "How long is access for contractors valid?",
        "What is the capital of Japan?",
        "Custom question",
    ]
    example = st.selectbox("Choose a question", examples)
    question = st.text_input("Your question", max_chars=300) if example == "Custom question" else example
    if st.button("Run workflow", type="primary") and question.strip():
        with st.spinner("Retrieving and verifying evidence..."):
            result = workflow().run("public-demo", question, mode="extractive", method="bm25", route="documents")
        st.caption("Status: " + result["status"])
        st.write(result.get("answer") or result.get("message") or "No supporting evidence.")
        st.subheader("Source citations")
        for c in result.get("citations", []):
            st.write(c.get("filename", NAME), c.get("locator", {}))
            st.text(c.get("quote", ""))
        if not result.get("citations"):
            st.caption("No supporting source returned.")
        st.subheader("Agent workflow trace")
        st.dataframe(result.get("trace", []), hide_index=True)
    with st.expander("Inspect the fictional source document"):
        st.code(SOURCE, language="markdown")
with evaluation:
    st.subheader("Published holdout benchmark")
    a,b,c = st.columns(3)
    a.metric("Questions", METRICS["test_queries"])
    b.metric("Answerable questions", METRICS["answerable_queries"])
    c.metric("BM25 Recall@5", f'{METRICS["methods"]["bm25"]["recall_at_k"]:.2%}')
    rows = []
    for name, m in METRICS["methods"].items():
        rows.append({"Method":name, "Recall@5":f'{m["recall_at_k"]:.2%}', "nDCG@5":round(m["ndcg_at_k"],3), "Answerable token F1":round(m["answerable_token_f1"],3)})
    st.dataframe(rows, hide_index=True)
    st.warning("Retrieval recall is not answer accuracy. Answerable exact match was zero for all methods. Dense and reranking models were small models trained from random initialization. This public demonstration uses a different, small fictional corpus.")
