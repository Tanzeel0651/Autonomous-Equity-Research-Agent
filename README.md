# Autonomous Equity Research Agent

An LLM agent that researches a stock the way a junior analyst would: given a
ticker, it plans what data it needs, pulls it from live sources (SEC filings,
market data, news), synthesizes findings into an answer, and fact-checks its
own answer against the data before returning it.

This project exists to build hands-on experience with **agent orchestration**
(planning, tool execution, reflection/verification loops) specifically — as
opposed to single-shot RAG or classification pipelines. The orchestration loop
is Python-owned: the code decides the plan, drives each tool call, and runs the
verification pass — the model fills in the reasoning, not the control flow.

## How it works

```
data_layer/
├── sec_client.py   SEC EDGAR: ticker → CIK → recent filings (10-K, 10-Q, ...)
├── y_finance.py    Yahoo Finance: price, analyst targets, history, financials
└── news.py         NewsAPI: recent articles for a search term

llm_interface.py    Orchestrates a 4-stage research loop over those data sources.
```

Each data source follows the same shape — a Pydantic `Input` model, a Pydantic
`Output` model, and a `.run(input) -> output` method — so `llm_interface.py`
can turn each one into a tool schema automatically (via
`input_model.model_json_schema()`). Adding a fourth data source means adding one
entry to the `TOOLS` list; nothing else changes.

The loop `research(query)` runs four explicit stages:

1. **Plan** — an LLM call returns a structured checklist (`ResearchPlan`, a list
   of `{item, tool, tool_input}` steps). The checklist is a plain Python data
   structure the code owns, not free text buried in the model's reply.
2. **Execute** — Python iterates the checklist itself, validates each step's args
   against the tool's Pydantic schema, calls the tool, and records `status` +
   `result` per item. Tool failures are captured (not crashes) so the loop
   continues.
3. **Synthesize** — an LLM call writes the answer using **only** the collected
   evidence, with instructions not to invent numbers.
4. **Verify** — a separate LLM call (`Verification`) fact-checks every claim in
   the draft against the evidence. If anything is unsupported, its feedback is
   fed back into another synthesis pass (up to `max_revisions`).

Every stage prints a readable trace — the plan, each tool call and a preview of
its result, the model's reasoning, and the verification verdict — so you can
watch the loop work rather than just seeing the final answer. The full trace is
also saved to [`docs/sample_run.md`](docs/sample_run.md) on each run.

### Example run

```python
from llm_interface import research

answer = research(
    "For Apple (AAPL): use yfinance to get the current price and analyst "
    "price targets, use sec to fetch its most recent 10-K and 10-Q filing "
    "metadata, and use news to find recent articles about Apple. Then "
    "compute the percentage upside/downside from the current price to the "
    "mean analyst target, and write a short 3-4 sentence thesis."
)
print(answer)
```

See [`docs/sample_run.md`](docs/sample_run.md) for a full captured run of this
query — plan, tool calls, synthesis, and verification.

## Setup

```bash
git clone https://github.com/Tanzeel0651/Autonomous-Equity-Research-Agent.git
cd Autonomous-Equity-Research-Agent
pip install -r requirements.txt
cp .env.example .env   # then fill in your keys
```

`.env` (loaded automatically via `python-dotenv`) holds three values — see
[`.env.example`](.env.example):

| Variable | Used by | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | the `anthropic` SDK | read automatically |
| `NEWS_API_KEY` | `data_layer/news.py` | from [newsapi.org](https://newsapi.org/account) |
| `SEC_USER_AGENT` | `data_layer/sec_client.py` | SEC EDGAR [requires](https://www.sec.gov/os/webmaster-faq#developers) a descriptive `User-Agent` with real contact info, e.g. `"Your Name your-email@example.com"` |

## Run it

```bash
python llm_interface.py
```

## Roadmap

- [x] **Explicit planning step** — the request is decomposed into a structured
      `ResearchPlan` checklist that Python owns and drives, giving the loop a
      real termination condition instead of relying on the model to stop.
- [x] **Reflection / self-critique** — a separate verification call checks the
      draft's claims against the collected evidence and loops back with feedback
      when something is unsupported.
- [ ] **Citations in the final report** — trace each claim in the output back to
      the specific tool call that supports it.
- [ ] **Airflow orchestration** — wrap the loop in a DAG that watches a ticker
      watchlist for new filings and triggers a fresh research run automatically,
      storing results over time instead of running ad hoc.
