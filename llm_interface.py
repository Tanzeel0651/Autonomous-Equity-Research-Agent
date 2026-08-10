import os
import json
from typing import List

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from anthropic import Anthropic
from pydantic import BaseModel, Field

from data_layer.sec_client import SECClientInput, SECClient
from data_layer.news import NewsInput, News
from data_layer.y_finance import YFinanceInput, YFinance

MODEL = "claude-opus-4-8"

client = Anthropic()
sec_client = SECClient()
yfinance = YFinance()
news = News()


TOOLS = [
    {
        "name": "sec",
        "description": "Fetch recent SEC filings (10-K, 10-Q, etc.) for a company by ticker.",
        "input_model": SECClientInput,
        "run": sec_client.run,
    },
    {
        "name": "yfinance",
        "description": "Fetch Yahoo Finance data (current price, history, analyst targets, financials) for a ticker.",
        "input_model": YFinanceInput,
        "run": yfinance.run,
    },
    {
        "name": "news",
        "description": "Search recent news articles for a search term via NewsAPI.",
        "input_model": NewsInput,
        "run": news.run,
    },
]

# Reference doc handed to the planner so it knows valid tool names + input fields.
tool_registry = [
    {
        "name": tool["name"],
        "description": tool["description"],
        "input_schema": tool["input_model"].model_json_schema(),
    }
    for tool in TOOLS
]

tools_by_name = {tool["name"]: tool for tool in TOOLS}


# --------------------------------------------------------------------------- #
# Structured schemas the model must fill in (plan + verification verdict).
# --------------------------------------------------------------------------- #
class PlanStep(BaseModel):
    item: str = Field(..., description="What this step accomplishes, in plain language.")
    tool: str = Field(..., description="Which tool to use: one of 'sec', 'yfinance', 'news'.")
    tool_input: str = Field(
        ...,
        description="A JSON object string of arguments for the tool, matching its input schema.",
    )


class ResearchPlan(BaseModel):
    steps: List[PlanStep] = Field(..., description="Ordered checklist of data-gathering steps.")


class Verification(BaseModel):
    supported: bool = Field(
        ...,
        description="True only if EVERY factual claim and number in the draft is supported by the evidence.",
    )
    issues: List[str] = Field(
        default_factory=list,
        description="Specific claims that are unsupported, fabricated, or contradict the evidence.",
    )
    feedback: str = Field("", description="Concise guidance for revising the answer; empty if fully supported.")


# --------------------------------------------------------------------------- #
# Trace: everything printed is also captured so a run can be saved to disk.
# --------------------------------------------------------------------------- #
TRANSCRIPT = []


def log(msg=""):
    print(msg)
    TRANSCRIPT.append(str(msg))


def _preview(text, limit=400):
    text = str(text).strip()
    return text if len(text) <= limit else text[:limit] + " …[truncated]"


def _indent(text, prefix="   "):
    return "\n".join(prefix + line for line in str(text).strip().splitlines())


def _parsed(response):
    """messages.parse() attaches the validated object to the text block's parsed_output."""
    for block in response.content:
        parsed = getattr(block, "parsed_output", None)
        if parsed is not None:
            return parsed
    return None


def serialize_tool_result(result):
    """Turn a tool's (pydantic) return value into a JSON string."""
    if result is None:
        return "null"
    if isinstance(result, BaseModel):
        return result.model_dump_json()
    if isinstance(result, list):
        return json.dumps(
            [r.model_dump() if isinstance(r, BaseModel) else r for r in result],
            default=str,
        )
    return json.dumps(result, default=str)


def execute_tool(name, tool_input):
    """Run one tool by name with a dict of args. Returns (content_str, is_error)."""
    tool = tools_by_name.get(name)
    if tool is None:
        return f"Unknown tool: {name}", True
    try:
        input_data = tool["input_model"].model_validate(tool_input)
        result = tool["run"](input_data)
        return serialize_tool_result(result), False
    except Exception as e:
        return f"Error running tool {name}: {e}", True


# --------------------------------------------------------------------------- #
# Step 1: PLAN — turn the request into a Python-owned checklist.
# --------------------------------------------------------------------------- #
def build_plan(query):
    system = (
        "You are the planner for an equity-research agent. Break the user's request into a "
        "short, ordered checklist of concrete data-gathering steps. Each step uses exactly ONE "
        "tool and supplies its arguments as a JSON object string matching that tool's input "
        "schema. Only include steps that GATHER data — no analysis or synthesis steps. "
        "Available tools:\n" + json.dumps(tool_registry, indent=2)
    )
    response = client.messages.parse(
        model=MODEL,
        max_tokens=2000,
        system=system,
        messages=[{"role": "user", "content": query}],
        output_format=ResearchPlan,
    )
    return _parsed(response)


# --------------------------------------------------------------------------- #
# Step 2: EXECUTE — Python drives each open checklist item itself.
# --------------------------------------------------------------------------- #
def execute_plan(plan):
    checklist = [
        {"item": s.item, "tool": s.tool, "input": s.tool_input, "status": "pending", "result": None}
        for s in plan.steps
    ]

    log("\n📋 PLAN")
    for i, step in enumerate(checklist, 1):
        log(f"  {i}. [{step['status']}] {step['item']}  →  {step['tool']}({step['input']})")

    log("\n⚙️  EXECUTING")
    for i, step in enumerate(checklist, 1):
        if step["status"] != "pending":
            continue
        try:
            tool_input = json.loads(step["input"]) if step["input"] else {}
        except json.JSONDecodeError as e:
            step["status"] = "error"
            step["result"] = f"Invalid tool_input JSON: {e}"
            log(f"  {i}. ❌ {step['item']} — {step['result']}")
            continue

        content, is_error = execute_tool(step["tool"], tool_input)
        step["status"] = "error" if is_error else "done"
        step["result"] = content
        icon = "❌" if is_error else "✅"
        log(f"  {i}. {icon} {step['item']}  →  {step['tool']}({step['input']})")
        log(f"       ↳ {_preview(content)}")

    return checklist


def format_evidence(checklist):
    parts = []
    for step in checklist:
        parts.append(
            f"### {step['item']}\n(tool: {step['tool']}, status: {step['status']})\n{step['result']}"
        )
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# Step 3: SYNTHESIZE — write the answer from the collected evidence only.
# --------------------------------------------------------------------------- #
def synthesize(query, evidence, feedback=None):
    system = (
        "You are an equity-research analyst. Answer the user's request using ONLY the evidence "
        "provided below. Never invent numbers or facts that are not in the evidence. If a required "
        "data point is missing, say so explicitly. Show any calculations you perform."
    )
    user = f"Request:\n{query}\n\nEvidence collected:\n{evidence}"
    if feedback:
        user += (
            "\n\nA fact-checker flagged problems with your previous draft. "
            f"Revise to fix them:\n{feedback}"
        )

    response = client.messages.create(
        model=MODEL,
        max_tokens=4000,
        thinking={"type": "adaptive", "display": "summarized"},
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    for block in response.content:
        if block.type == "thinking" and block.thinking.strip():
            log(f"\n🧠 Reasoning:\n{_indent(block.thinking)}")
    return "\n".join(block.text for block in response.content if block.type == "text")


# --------------------------------------------------------------------------- #
# Step 4: VERIFY — separate call checks the draft's claims against the evidence.
# --------------------------------------------------------------------------- #
def verify(query, draft, evidence):
    system = (
        "You are a fact-checker. Check every factual claim and number in the draft answer against "
        "the evidence. Set supported=false if ANY claim is unsupported, fabricated, or contradicts "
        "the evidence. List each problem in 'issues' and give concise 'feedback' for revision."
    )
    user = f"Request:\n{query}\n\nEvidence:\n{evidence}\n\nDraft answer:\n{draft}"
    response = client.messages.parse(
        model=MODEL,
        max_tokens=2000,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=Verification,
    )
    return _parsed(response)


# --------------------------------------------------------------------------- #
# Orchestrator: plan -> execute -> (synthesize -> verify -> revise)*
# --------------------------------------------------------------------------- #
def research(query, max_revisions=2):
    log("=" * 72)
    log(f" RESEARCH: {query}")
    log("=" * 72)

    plan = build_plan(query)
    if plan is None or not plan.steps:
        log("Planner returned no steps.")
        return ""

    checklist = execute_plan(plan)
    evidence = format_evidence(checklist)

    feedback = None
    draft = ""
    for attempt in range(1, max_revisions + 2):  # 1 initial draft + up to max_revisions revisions
        log(f"\n✍️  SYNTHESIS (attempt {attempt})")
        draft = synthesize(query, evidence, feedback)

        log("\n🔍 VERIFICATION")
        verdict = verify(query, draft, evidence)
        if verdict is None:
            log("  verifier returned nothing; accepting draft.")
            break
        if verdict.supported:
            log("  ✅ all claims supported by the collected evidence.")
            break

        log("  ⚠️  unsupported claims found:")
        for issue in verdict.issues:
            log(f"    - {issue}")
        if attempt > max_revisions:
            log("  reached max revisions; returning best-effort draft.")
            break
        feedback = verdict.feedback or "; ".join(verdict.issues)
        log(f"  ↻ revising with feedback: {_preview(feedback, 200)}")

    return draft


if __name__ == "__main__":
    query = (
        "For Apple (AAPL): use yfinance to get the current price and analyst price targets, "
        "use sec to fetch its most recent 10-K and 10-Q filing metadata, and use news to find "
        "recent articles about Apple. Then compute the percentage upside/downside from the "
        "current price to the mean analyst target, and write a short 3-4 sentence thesis that "
        "combines the price-vs-target gap, the availability of the latest filings, and the news."
    )
    answer = research(query)

    log("\n" + "=" * 72)
    log(" FINAL ANSWER")
    log("=" * 72)
    log(answer)

    os.makedirs("docs", exist_ok=True)
    with open("docs/sample_run.md", "w", encoding="utf-8") as f:
        f.write("# Sample run\n\n")
        f.write("_Auto-generated by `python llm_interface.py`._\n\n")
        f.write("```\n" + "\n".join(TRANSCRIPT) + "\n```\n")
    print("\n(trace written to docs/sample_run.md)")
