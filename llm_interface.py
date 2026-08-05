from data_layer.sec_client import SECClientInput, SECClient
from data_layer.news import NewsInput, News
from data_layer.y_finance import YFinanceInput, YFinance

from anthropic import Anthropic
from pydantic import BaseModel
import json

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

tool_registry = [
    {
        "name": tool["name"],
        "description": tool["description"],
        "input_schema": tool["input_model"].model_json_schema(),
    }
    for tool in TOOLS
]

# Dispatch table so a tool_use block can be routed back to the right Python callable.
tools_by_name = {tool["name"]: tool for tool in TOOLS}


def serialize_tool_result(result):
    """Turn a tool's (pydantic) return value into a JSON string for tool_result content."""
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


def _preview(text, limit=400):
    text = str(text).strip()
    return text if len(text) <= limit else text[:limit] + " …[truncated]"


def _indent(text, prefix="   "):
    return "\n".join(prefix + line for line in str(text).strip().splitlines())


def run_tool_block(block):
    """Execute a single tool_use block, returning a tool_result block (recoverable on error)."""
    tool = tools_by_name.get(block.name)
    if tool is None:
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": f"Unknown tool: {block.name}",
            "is_error": True,
        }
    try:
        input_data = tool["input_model"].model_validate(block.input)
        result = tool["run"](input_data)
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": serialize_tool_result(result),
        }
    except Exception as e:
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": f"Error running tool {block.name}: {e}",
            "is_error": True,
        }


def print_turn(response, turn):
    """Pretty-print the model's reasoning, interim notes, and tool calls for one turn."""
    print(f"\n{'=' * 72}")
    print(f" TURN {turn}  ·  stop_reason={response.stop_reason}")
    print("=" * 72)
    for block in response.content:
        if block.type == "thinking" and block.thinking.strip():
            print(f"\n🧠 Reasoning:\n{_indent(block.thinking)}")
        elif block.type == "text" and block.text.strip():
            print(f"\n💬 Note:\n{_indent(block.text)}")
        elif block.type == "tool_use":
            print(f"\n🔧 Calling tool: {block.name}({json.dumps(block.input)})")


def agent(prompt, max_turns=10):
    """Run the tool-use loop, streaming a readable trace, and return the final answer text."""
    messages = [{"role": "user", "content": prompt}]

    for turn in range(1, max_turns + 1):
        response = client.messages.create(
            model="claude-opus-4-8",
            max_tokens=16000,
            thinking={"type": "adaptive", "display": "summarized"},
            tools=tool_registry,
            messages=messages,
        )

        print_turn(response, turn)

        # Append the assistant turn verbatim — thinking and tool_use blocks must be
        # preserved for the next request.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            break

        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                result_block = run_tool_block(block)
                flag = " (error)" if result_block.get("is_error") else ""
                print(f"   ↳ result{flag}: {_preview(result_block['content'])}")
                tool_results.append(result_block)

        messages.append({"role": "user", "content": tool_results})
    else:
        print(f"\nStopped after {max_turns} turns without a final answer.")

    return "\n".join(block.text for block in response.content if block.type == "text")


if __name__ == "__main__":
    query = (
        "For Apple (AAPL): use yfinance to get the current price and analyst price targets, "
        "use sec to fetch its most recent 10-K and 10-Q filing metadata, and use news to find "
        "recent articles about Apple. Then compute the percentage upside/downside from the "
        "current price to the mean analyst target, and write a short 3-4 sentence thesis that "
        "combines the price-vs-target gap, the availability of the latest filings, and the news."
    )
    print("Running Anthropic\n")
    answer = agent(query)
    print(f"\n{'=' * 72}")
    print(" FINAL ANSWER")
    print("=" * 72)
    print(answer)
