# Autonomous Equity Research Agent

An LLM agent that researches a stock the way a junior analyst would: given a
ticker, it decides for itself which data it needs, pulls it from live
sources (SEC filings, market data, news), and synthesizes findings into an
answer — via a real tool-calling loop, not a fixed pipeline.

This project exists to build hands-on experience with **agent orchestration**
(planning, tool-calling, multi-turn loops) specifically — as opposed to
single-shot RAG or classification pipelines.

## How it works

```
data_layer/
├── sec_client.py   SEC EDGAR: ticker → CIK → recent filings (10-K, 10-Q, ...)
├── y_finance.py    Yahoo Finance: price, analyst targets, history, financials
└── news.py         NewsAPI: recent articles for a search term

llm_interface.py    Wraps the three data sources as Claude tool-use tools and
                     runs the agent loop: the model is given a research prompt,
                     decides which tool(s) to call, receives the results back
                     in-context, and keeps calling tools across turns until it
                     has enough information to answer — up to `max_turns`.
```

Each data source follows the same shape: a Pydantic `Input` model, a Pydantic
`Output` model, and a `.run(input) -> output` method. `llm_interface.py`
turns each one into a Claude tool definition (via
`input_model.model_json_schema()`) and dispatches `tool_use` blocks back to
the right client automatically — adding a fourth data source means adding one
entry to the `TOOLS` list, nothing else changes.

### Example run

```python
from llm_interface import agent

answer = agent(
    "For Apple (AAPL): use yfinance to get the current price and analyst "
    "price targets, use sec to fetch its most recent 10-K and 10-Q filing "
    "metadata, and use news to find recent articles about Apple. Then "
    "compute the percentage upside/downside from the current price to the "
    "mean analyst target, and write a short 3-4 sentence thesis."
)
print(answer)
```

`agent()` prints a readable trace of each turn as it runs — the model's
reasoning, which tool it calls and with what arguments, and a preview of each
tool's result — so you can watch the loop reason through the request rather
than just seeing the final answer.

## Setup

```bash
git clone https://github.com/Tanzeel0651/Autonomous-Equity-Research-Agent.git
cd Autonomous-Equity-Research-Agent
pip install -r requirements.txt
```

Set your API keys as environment variables rather than hardcoding them:
```bash
export ANTHROPIC_API_KEY=your_key_here
```
> **Note:** `data_layer/news.py` currently has a NewsAPI key hardcoded in
> source. If you're working from this repo, rotate that key on NewsAPI's
> dashboard and switch it to reading from an environment variable
> (`os.environ["NEWSAPI_KEY"]`) before using it further.

SEC EDGAR requires a descriptive `User-Agent` header on every request
(their [access policy](https://www.sec.gov/os/webmaster-faq#developers)) —
update `SECClient.USER_AGENT` in `data_layer/sec_client.py` to your own
name/contact info rather than the placeholder.

## Run it

```bash
python llm_interface.py
```

## Roadmap

The tool-calling loop above is the foundation; the parts that make this a
genuinely *agentic* system (rather than "an LLM with function calling") are
still in progress:

- [ ] **Explicit planning step** — currently the model improvises its research
      plan inline within a single prompt. Splitting this into its own
      structured checklist (a distinct plan → act → observe cycle per item)
      makes the reasoning inspectable and gives the loop a real termination
      condition instead of relying on the model to just stop.
- [ ] **Reflection / self-critique** — before finalizing an answer, have the
      model check its own draft claims against the tool outputs it actually
      collected, and loop back for more evidence if something's unsupported.
- [ ] **Airflow orchestration** — wrap the agent loop in a DAG that watches a
      ticker watchlist for new filings and triggers a fresh research run
      automatically, storing results over time instead of running ad hoc.
- [ ] **Citations in the final report** — trace each claim in the output back
      to the specific tool call that supports it.

## Known issues

- `llm_interface.py`'s `if __name__ == "__main__"` guard is missing its
  trailing colon and won't run until that's fixed.
- The NewsAPI key in `data_layer/news.py` needs to move out of source (see
  Setup above).
