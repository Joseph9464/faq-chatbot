"""Read-only public demo of the project's original BM25 + LangGraph pipeline."""
import json
from pathlib import Path
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from src.documents import Chunk
from src.retrieval import Retriever
from src.workflow import Workflow

ROOT = Path(__file__).resolve().parents[1]
NAME = "operations-handbook.md"
SOURCE = (ROOT / "demo" / NAME).read_text(encoding="utf-8")
CHUNKS = []
for number, line in enumerate(SOURCE.splitlines(), 1):
    if line.strip() and not line.startswith("#"):
        CHUNKS.append(Chunk(str(number), "demo-handbook", NAME, {"type": "line", "start_line": number, "end_line": number}, line))
BENCHMARK = json.loads((ROOT / "evaluation" / "summary.json").read_text(encoding="utf-8"))
ENGINE = Retriever()


class PublicRetriever:
    def search(self, workspace, query, method="bm25", k=5):
        if workspace != "public-demo" or method != "bm25":
            raise ValueError("Only fixed demo corpus and BM25 are enabled.")
        return ENGINE.rank(query, CHUNKS, "bm25", k, scope="public-demo")


# The documents-only route never calls the SQL agent.
WORKFLOW = Workflow(PublicRetriever(), None, min_evidence_overlap=0.5)
GATE = BoundedSemaphore(2)
app = FastAPI(title="Enterprise Agentic AI | Public demo", docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/api/health")
def health():
    return {"status": "ok", "mode": "read-only extractive BM25", "corpus_chunks": len(CHUNKS)}


@app.get("/api/ask")
def ask(question: str = Query(min_length=1, max_length=300)):
    if not GATE.acquire(blocking=False):
        raise HTTPException(429, "Demo busy. Please retry.")
    try:
        result = WORKFLOW.run("public-demo", question, mode="extractive", method="bm25", route="documents")
        return {key: result[key] for key in ("status", "answer", "citations", "trace", "message") if key in result}
    finally:
        GATE.release()


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Enterprise Agentic AI | Research demo</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#17283d;font:16px/1.6 system-ui,sans-serif}
main{max-width:1000px;margin:auto;padding:40px 22px}header{background:#142c46;color:white;padding:28px;border-radius:14px}h1{font-size:clamp(25px,4vw,36px);line-height:1.2;margin:8px 0}h2{font-size:20px;margin-top:0}p{margin:10px 0}.eyebrow{font-size:12px;letter-spacing:2px;text-transform:uppercase;color:#b1d5e0}a{color:#176080}header a{color:#a7e4f0}section{background:white;border:1px solid #dfe6ee;border-radius:12px;padding:22px;margin-top:18px}.small{color:#53677d;font-size:13px}.examples{display:flex;gap:8px;flex-wrap:wrap}button{font:inherit;cursor:pointer;border:1px solid #adc3d2;background:#edf5f8;border-radius:8px;color:#183d53;padding:8px 12px}button.primary{background:#166a79;color:white;border:0}form{display:flex;gap:8px;margin:15px 0}input{font:inherit;min-width:0;flex:1;padding:12px;border:1px solid #aebdcb;border-radius:8px}#answer{white-space:pre-wrap;padding:16px;border-left:4px solid #167783;background:#eef7f7;margin:12px 0}#trace{padding-left:22px}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:9px;border-bottom:1px solid #dfe6ee}footer{margin-top:24px;color:#53677d;font-size:13px}
</style></head><body><main>
<header><div class="eyebrow">Applied mathematics · AI engineering</div><h1>Enterprise Agentic AI Platform</h1><p>Document intelligence and traceable evidence retrieval</p><p>Obafèmi Joseph ALLAGBE · MSc ACSYON · University of Limoges</p><a href="https://github.com/Joseph9464/faq-chatbot">Full project &amp; source code ↗</a></header>
<section><h2>Interactive research demonstration</h2><p class="small">Read-only demo using a fictional operations handbook, real BM25 retrieval and the original LangGraph workflow. No LLM generation, uploads, private data or SQL execution are enabled here. Do not enter personal or confidential information.</p>
<div class="examples"><button data-question="How soon must a suspected security incident be reported?">Incident reporting</button><button data-question="How long must knowledge base articles be retained?">Retention policy</button><button data-question="How often do managers review privileged access?">Access reviews</button><button data-question="What is the document recovery time objective?">Disaster recovery</button></div>
<form id="ask"><input id="question" aria-label="Question" maxlength="300" required placeholder="Ask a question about the fictional handbook"><button class="primary" type="submit">Ask</button></form>
<div id="answer" role="status" aria-live="polite">Choose a sample question to run the workflow.</div><h3>Source citations</h3><div id="citations" class="small">No answer yet.</div><h3>Workflow trace</h3><ol id="trace" class="small"></ol></section>
<section><h2>Scientific evaluation</h2><p>Published SQuAD 2.0 holdout benchmark: 108 questions (48 answerable), 607 passages. Recall@5 measures retrieval, not answer correctness.</p><table><thead><tr><th>Method</th><th>Recall@5</th><th>nDCG@5</th></tr></thead><tbody><tr><td>BM25</td><td>93.75%</td><td>0.880</td></tr><tr><td>Dense</td><td>43.75%</td><td>0.335</td></tr><tr><td>Hybrid</td><td>91.67%</td><td>0.733</td></tr><tr><td>Hybrid + reranking</td><td>25.00%</td><td>0.165</td></tr></tbody></table><p class="small">Answerable exact match was 0%; best token F1 was 0.126. The public demo uses a different, small fictional corpus. <a href="https://github.com/Joseph9464/faq-chatbot/blob/main/docs/benchmark.md">Read the complete evaluation and limitations</a>.</p></section>
<footer>Research prototype · Read-only public demo · No uploaded or stored user documents</footer>
</main><script>
const q=document.querySelector('#question'), answer=document.querySelector('#answer'), cites=document.querySelector('#citations'), trace=document.querySelector('#trace');
async function ask(){answer.textContent='Running the workflow…';cites.textContent='';trace.replaceChildren();try{const r=await fetch('/api/ask?'+new URLSearchParams({question:q.value}));const d=await r.json();if(!r.ok)throw Error('Request unavailable. Please retry.');answer.textContent=d.answer||d.message||'Insufficient evidence.';for(const c of d.citations||[]){const p=document.createElement('p');p.textContent=c.filename+' · line '+c.locator.start_line+' — '+c.quote;cites.append(p)}if(!cites.children.length)cites.textContent='No supporting source returned.';for(const t of d.trace||[]){const li=document.createElement('li');li.textContent=t.agent+' — '+t.status+' ('+t.duration_ms+' ms)';trace.append(li)}}catch(e){answer.textContent=e.message}}
document.querySelector('#ask').addEventListener('submit',e=>{e.preventDefault();ask()});document.querySelectorAll('[data-question]').forEach(b=>b.addEventListener('click',()=>{q.value=b.dataset.question;ask()}));
</script></body></html>"""
