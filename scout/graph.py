from datetime import datetime, timezone
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, END, StateGraph
from langgraph.types import interrupt

from .analysis import extract, report
from .source import make_tool, norm


class State(TypedDict, total=False):
    original: dict
    role: str
    location: str
    seniority: str
    workplace: str
    currency: str
    as_of: str
    questions: dict[str, str]
    history: list[dict]
    target: int
    days: int
    searches: list[dict]
    rows: list[dict]
    warnings: list[str]
    skills: dict[str, list[str]]
    brief: dict


VAGUE = {
    "",
    "unknown",
    "any",
    "anything",
    "not sure",
    "idk",
    "unsure",
    "no idea",
    "anywhere",
}
STATES = {"texas", "california", "washington", "georgia"}


def intake(s):
    q = {}
    vague_role = (
        norm(s["role"]).removeprefix("any kind of ").removeprefix("any type of ")
    )
    if vague_role in VAGUE | {
        "engineer",
        "manager",
        "analyst",
        "developer",
        "designer",
        "lead",
        "specialist",
    }:
        q["role"] = (
            "Which specific occupation should the search cover (for example, Software Engineer)?"
        )
    explicit_scope = norm(s["original"]["location"]).startswith("all of ")
    if norm(s["location"]) in VAGUE or (
        norm(s["location"]) in STATES
        and not explicit_scope
        and not any(
            x["field"] == "location" and norm(x["answer"]).startswith("all of ")
            for x in s["history"]
        )
    ):
        q["location"] = (
            "Which city or country should we use? For a whole state, enter 'all of Texas' or its equivalent."
        )
    return {"questions": q}


def clarify(s):
    answers = interrupt(s["questions"])
    changes, history = {}, list(s["history"])
    for field, question in s["questions"].items():
        answer = str(
            answers.get(field, "") if isinstance(answers, dict) else ""
        ).strip()
        history.append({"field": field, "question": question, "answer": answer})
        changes[field] = (
            answer[7:]
            if field == "location" and answer.lower().startswith("all of ")
            else answer
        )
    return {**changes, "history": history}


def initial(role, location, seniority="", workplace="", currency="USD"):
    request = dict(
        role=role.strip(),
        location=location.strip(),
        seniority=seniority.strip(),
        workplace=workplace,
        currency=currency.strip().upper() or "USD",
    )
    resolved = request["location"]
    if resolved.lower().startswith("all of "):
        resolved = resolved[7:].strip()
    return {
        **request,
        "location": resolved,
        "original": request,
        "as_of": datetime.now(timezone.utc).date().isoformat(),
        "history": [],
        "searches": [],
        "warnings": [],
        "rows": [],
        "target": 12,
    }


def route_intake(state):
    return "clarify" if state["questions"] else "plan"


def route_evidence(state):
    below_target = len(state["rows"]) < state["target"]
    attempts_remaining = len(state["searches"]) < 3
    return "plan" if below_target and attempts_remaining else "analyse"


def build(model=None):
    load_dotenv()
    if model is None:
        if os.getenv("LLM_PROVIDER", "google") == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            model = ChatGoogleGenerativeAI(
                model=os.getenv("GOOGLE_MODEL", "gemini-3.1-flash-lite"),
                timeout=90,
                max_retries=1,
            )
        else:
            model = ChatOllama(
                model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
                base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
                temperature=0,
                num_ctx=8192,
                client_kwargs={"timeout": 180},
            )

    def plan(s):
        return {"days": (90, 180, 365)[len(s["searches"])]}

    def fetch(s):
        tool = make_tool(s)
        warnings = list(s["warnings"])
        choice = "model"
        instruction = (
            f"Use search_jobs for the occupation {s['role']!r} in {s['location']!r}. "
            f"Target {s['target']} postings in {s['days']} days. Prior searches: {s['searches']}. "
            "Choose a close alternate title or use the occupation verbatim. Call the tool exactly once."
        )
        for attempt in range(2):
            try:
                response = model.bind_tools([tool]).invoke(instruction)
                call = next(
                    c
                    for c in response.tool_calls
                    if c["name"] == tool.name
                    and isinstance(c["args"].get("title_variant"), str)
                )
                args = {"title_variant": call["args"]["title_variant"]}
                break
            except Exception as exc:
                if attempt == 1:
                    warnings.append(
                        f"Exact-title tool fallback ({type(exc).__name__})."
                    )
                    choice = "exact-title fallback"
                    args = {"title_variant": s["role"]}
        result = tool.invoke(args)
        merged = {r["url"]: r for r in s["rows"] + result["postings"]}
        log = {
            "attempt": len(s["searches"]) + 1,
            "titles": result["titles"],
            "location": s["location"],
            "days": s["days"],
            "matched": len(result["postings"]),
            "cumulative": len(merged),
            "tool_choice": choice,
        }
        return {
            "rows": list(merged.values()),
            "searches": s["searches"] + [log],
            "warnings": warnings + result["errors"],
        }

    def analyse(s):
        skills, errors = extract(model, s["rows"])
        return {"skills": skills, "warnings": s["warnings"] + errors}

    flow = StateGraph(State)

    def compose(s):
        return {"brief": report(s, s["skills"], []).model_dump(mode="json")}

    for name, fn in [
        ("intake", intake),
        ("clarify", clarify),
        ("plan", plan),
        ("fetch", fetch),
        ("analyse", analyse),
        ("compose", compose),
    ]:
        flow.add_node(name, fn)
    flow.add_edge(START, "intake")
    flow.add_conditional_edges("intake", route_intake, ["clarify", "plan"])
    flow.add_edge("clarify", "intake")
    flow.add_edge("plan", "fetch")
    flow.add_conditional_edges("fetch", route_evidence, ["plan", "analyse"])
    flow.add_edge("analyse", "compose")
    flow.add_edge("compose", END)
    return flow.compile(checkpointer=InMemorySaver())
