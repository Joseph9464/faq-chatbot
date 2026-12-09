"""A bounded LangGraph workflow for workspace documents and approved demo SQL."""

import logging
import operator
import sqlite3
from collections.abc import Callable
from time import perf_counter
from typing import Annotated, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from .sql_analysis import DemoSQL, UnsupportedAnalysis, looks_like_sql_analysis, parse_analysis
from .synthesis import (
    ABSTENTION,
    GenerationRejected,
    OllamaGenerator,
    disallowed_request,
    extract_answer,
    verify_citations,
)

logger = logging.getLogger("uvicorn.error.enterprise_ai.workflow")


class AgentState(TypedDict, total=False):
    workspace: str
    question: str
    route_hint: str
    approved: bool
    requested_mode: str
    mode: str
    method: str
    hits: list[dict]
    status: str
    route: str
    answer: str
    citations: list[dict]
    trace: Annotated[list[dict], operator.add]
    sql: dict
    message: str
    model: str
    approval_summary: str


def _next_agent(state: AgentState) -> str:
    if state["status"] != "pending":
        return END
    return "sql_analysis" if state["route"] == "sql" else "retrieval"


def _after_retrieval(state: AgentState) -> str:
    return "synthesis" if state["status"] == "pending" else END


def _after_sql(state: AgentState) -> str:
    return "verification" if state["status"] == "completed" else END


def _traced(agent: str, handler: Callable[[AgentState], tuple[dict, str]]) -> Callable:
    def run(state: AgentState) -> dict:
        start = perf_counter()
        updates, outcome = handler(state)
        duration_ms = round((perf_counter() - start) * 1000, 3)
        logger.info("agent=%s status=%s duration_ms=%.3f", agent, outcome, duration_ms)
        return {
            **updates,
            "trace": [{"agent": agent, "status": outcome, "duration_ms": duration_ms}],
        }

    return run


class Workflow:
    """Use a fixed acyclic graph and a recursion limit to bound every execution."""

    def __init__(
        self,
        retriever,
        sql: DemoSQL,
        ollama_url: str | None = None,
        ollama_model: str | None = None,
        *,
        min_evidence_overlap: float = 0.25,
        generation_timeout: float = 45.0,
    ):
        if bool(ollama_url) != bool(ollama_model):
            raise ValueError("Configure both an Ollama URL and an Ollama model.")
        if not 0 <= min_evidence_overlap <= 1:
            raise ValueError("The evidence overlap threshold must be between zero and one.")
        self.retriever = retriever
        self.sql = sql
        self.min_evidence_overlap = min_evidence_overlap
        self.generator = (
            OllamaGenerator(ollama_url, ollama_model, generation_timeout)
            if ollama_url and ollama_model
            else None
        )
        graph = StateGraph(AgentState)
        graph.add_node("router", _traced("Query Router", self._router))
        graph.add_node("retrieval", _traced("Document Retrieval Agent", self._retrieval))
        graph.add_node("sql_analysis", _traced("SQL Analysis Agent", self._sql))
        graph.add_node("synthesis", _traced("Reasoning and Synthesis Agent", self._synthesis))
        graph.add_node("verification", _traced("Answer Verification Agent", self._verification))
        graph.add_edge(START, "router")
        graph.add_conditional_edges("router", _next_agent, ["sql_analysis", "retrieval", END])
        graph.add_conditional_edges("retrieval", _after_retrieval, ["synthesis", END])
        graph.add_conditional_edges("sql_analysis", _after_sql, ["verification", END])
        graph.add_edge("synthesis", "verification")
        graph.add_edge("verification", END)
        self.graph = graph.compile()

    def run(
        self,
        workspace: str,
        question: str,
        mode: str = "extractive",
        approved: bool = False,
        method: str = "hybrid",
        route: str = "auto",
    ) -> dict:
        if mode not in {"extractive", "generative"} or route not in {"auto", "documents", "sql"}:
            raise ValueError("Unsupported workflow mode or route.")
        if not question.strip() or len(question) > 4000:
            raise ValueError("The question must contain between 1 and 4,000 characters.")
        try:
            with tracing_context(enabled=False):
                state = self.graph.invoke(
                    {
                        "workspace": workspace,
                        "question": question.strip(),
                        "requested_mode": mode,
                        "mode": "extractive",
                        "route_hint": route,
                        "approved": approved,
                        "status": "pending",
                        "method": method,
                        "answer": "",
                        "citations": [],
                        "trace": [],
                    },
                    config={"recursion_limit": 8},
                )
        except GraphRecursionError:
            logger.error("workflow reached the configured step limit")
            return {
                "status": "failed",
                "route": "documents" if route == "auto" else route,
                "mode": "extractive",
                "requested_mode": mode,
                "answer": "",
                "citations": [],
                "trace": [],
                "message": "The workflow reached its configured step limit.",
            }
        fields = (
            "status",
            "route",
            "answer",
            "citations",
            "trace",
            "mode",
            "requested_mode",
            "sql",
            "message",
            "model",
            "approval_summary",
        )
        return {field: state[field] for field in fields if field in state}

    @staticmethod
    def _router(state: AgentState) -> tuple[dict, str]:
        route = state["route_hint"]
        if route == "auto":
            route = "sql" if looks_like_sql_analysis(state["question"]) else "documents"
        updates = {"route": route, "mode": "structured" if route == "sql" else "extractive"}
        if disallowed_request(state["question"]):
            return {
                **updates,
                "status": "abstained",
                "message": "This request is outside the permitted workflow.",
            }, "blocked"
        return updates, "routed"

    def _retrieval(self, state: AgentState) -> tuple[dict, str]:
        try:
            hits = self.retriever.search(
                state["workspace"], state["question"], method=state["method"], k=5
            )
        except (RuntimeError, ValueError, OSError, sqlite3.Error) as error:
            logger.warning("document retrieval failed error_type=%s", type(error).__name__)
            return {
                "status": "failed",
                "message": "The requested document search is unavailable.",
            }, "failed"
        return {"hits": hits}, "retrieved" if hits else "no_matches"

    def _sql(self, state: AgentState) -> tuple[dict, str]:
        try:
            intent = parse_analysis(state["question"])
        except UnsupportedAnalysis as error:
            return {"status": "abstained", "message": str(error)}, "unsupported"
        if not state["approved"]:
            return {
                "status": "approval_required",
                "approval_summary": intent.description,
                "message": "Approve this read-only analysis on the synthetic sales database to proceed.",
            }, "approval_required"
        try:
            result = self.sql.analyze(intent)
        except sqlite3.Error as error:
            logger.warning("demo SQL failed error_type=%s", type(error).__name__)
            return {
                "status": "failed",
                "message": "The synthetic sales analysis is unavailable.",
            }, "failed"
        return {"status": "completed", "sql": result, "answer": result["analysis"]}, "executed"

    def _synthesis(self, state: AgentState) -> tuple[dict, str]:
        question, hits = state["question"], state["hits"]
        extractive = extract_answer(question, hits, self.min_evidence_overlap)
        if state["requested_mode"] == "extractive" or extractive["status"] == "abstained":
            return extractive, extractive["status"]
        if self.generator:
            try:
                generated = self.generator.generate(question, hits, self.min_evidence_overlap)
                if generated is not None:
                    return {
                        **generated,
                        "mode": "generative",
                        "model": self.generator.model,
                    }, generated["status"]
            except GenerationRejected as error:
                logger.warning("generative synthesis rejected error_type=%s", type(error).__name__)
        message = (
            "Generative mode was unavailable or failed evidence checks. Showing an extracted quote."
        )
        return {**extractive, "message": message}, "extractive_fallback"

    @staticmethod
    def _verification(state: AgentState) -> tuple[dict, str]:
        if state["route"] == "sql":
            result = state["sql"]
            valid = (
                state["approved"]
                and state["answer"] == result["analysis"]
                and all(len(row) == len(result["columns"]) for row in result["rows"])
            )
        else:
            valid = verify_citations(state, state["hits"])
            if valid and state["mode"] == "extractive" and state["status"] == "completed":
                valid = state["answer"] == state["citations"][0]["quote"]
        if valid:
            return {}, "verified" if state["status"] == "completed" else "abstention_verified"
        return {
            "status": "abstained",
            "answer": "",
            "citations": [],
            "sql": {},
            "message": ABSTENTION,
        }, "rejected"
