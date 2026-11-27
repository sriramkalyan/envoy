"""Run identical graph scenarios through the Python reference and the Rust example."""

import difflib
import json
import operator
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

from langgraph.channels import EphemeralValue, LastValue, Topic
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph
from langgraph.pregel import NodeBuilder, Pregel
from langgraph.types import Command, Send, interrupt
from typing_extensions import TypedDict


class BranchState(TypedDict):
    log: Annotated[list[str], operator.add]
    joined: int


def branches(data):
    graph = StateGraph(BranchState)

    def write(tag):
        def node(state):
            return {"log": [f"{tag}{len(state['log'])}"]}

        return node

    graph.add_node("alpha", write("a"))
    graph.add_node("beta", write("b"))
    graph.add_node("slow", write("s"))
    graph.add_node("finish", lambda s: {"joined": len(s["log"])})
    graph.add_edge(START, "beta")
    graph.add_edge(START, "alpha")
    graph.add_edge("beta", "slow")
    graph.add_edge(["alpha", "slow"], "finish")
    graph.add_edge("finish", END)
    return graph.compile().invoke(data)


class Cell(TypedDict):
    value: str


def conflict(data):
    graph = StateGraph(Cell)
    for name in ("left", "right"):
        graph.add_node(name, lambda _: {"value": "same"})
        graph.add_edge(START, name)
        graph.add_edge(name, END)
    try:
        graph.compile().invoke(data)
    except InvalidUpdateError:
        return {"error": "concurrent_update"}
    raise AssertionError("reference accepted concurrent writes to a LastValue channel")


class MapState(TypedDict):
    numbers: list[int]
    squares: Annotated[list[int], operator.add]
    total: int


def mapped(data):
    graph = StateGraph(MapState)
    graph.add_node("dispatch", lambda _: {})
    graph.add_node("square", lambda job: {"squares": [job["n"] ** 2]})
    graph.add_node("sum_values", lambda s: {"total": sum(s["squares"])})
    graph.add_edge(START, "dispatch")
    graph.add_conditional_edges(
        "dispatch", lambda s: [Send("square", {"n": n}) for n in s["numbers"]]
    )
    graph.add_edge("square", "sum_values")
    graph.add_edge("sum_values", END)
    return graph.compile().invoke(data)


class Choice(TypedDict):
    extra: bool
    steps: Annotated[list[str], operator.add]


def command(data):
    graph = StateGraph(Choice)
    graph.add_node(
        "decide",
        lambda s: Command(
            update={"steps": ["decide"]}, goto="optional" if s["extra"] else END
        ),
    )
    graph.add_node("always", lambda _: {"steps": ["always"]})
    graph.add_node("optional", lambda _: {"steps": ["optional"]})
    graph.add_edge(START, "decide")
    graph.add_edge("decide", "always")
    graph.add_edge("always", END)
    graph.add_edge("optional", END)
    return graph.compile().invoke(data)


def values(data):
    graph = StateGraph(Cell)
    graph.add_node("lower", lambda s: {"value": s["value"].lower()})
    graph.add_node("suffix", lambda s: {"value": s["value"] + "!"})
    graph.add_edge(START, "lower")
    graph.add_edge("lower", "suffix")
    graph.add_edge("suffix", END)
    return list(graph.compile().stream(data, stream_mode="values"))


def channels(data):
    scale = NodeBuilder().subscribe_only("sample").do(lambda v: v * 3)
    adjust = NodeBuilder().subscribe_only("reading").do(lambda v: v + 1)
    app = Pregel(
        nodes={"scale": scale.write_to("reading", "trail"), "adjust": adjust.write_to("trail")},
        channels={
            "sample": EphemeralValue(int),
            "reading": LastValue(int),
            "trail": Topic(int, accumulate=True),
        },
        input_channels=["sample"],
        output_channels=["reading", "trail"],
    )
    return app.invoke(data)


def approval(data):
    graph = StateGraph(Cell)
    graph.add_node("prepare", lambda s: {"value": f"{s['value']}:ready"})
    graph.add_node("approve", lambda s: {"value": interrupt({"text": s["value"]})})
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "approve")
    graph.add_edge("approve", END)
    app = graph.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "approval-test"}}
    result = app.invoke(data["input"], config)
    (request,) = result["__interrupt__"]
    before = {"state": app.get_state(config).values, "request": request.value}
    after = app.invoke(Command(resume={request.id: data["answer"]}), config)
    return {"before": before, "after": after}


SCENARIOS = [
    ("branches", {"log": [], "joined": 0}),
    ("branches", {"log": ["seed", "seed"], "joined": -1}),
    ("conflict", {"value": "initial"}),
    ("mapped", {"numbers": [3, -2, 3], "squares": [7], "total": 0}),
    ("mapped", {"numbers": [], "squares": [], "total": 12}),
    ("command", {"extra": True, "steps": []}),
    ("command", {"extra": False, "steps": ["existing"]}),
    ("values", {"value": "Draft"}),
    ("channels", {"sample": -4}),
    ("approval", {"input": {"value": "draft"}, "answer": "yes"}),
    ("approval", {"input": {"value": "edited"}, "answer": "no"}),
]


def reference_results():
    implementations = {
        "branches": branches,
        "conflict": conflict,
        "mapped": mapped,
        "command": command,
        "values": values,
        "channels": channels,
        "approval": approval,
    }
    return [implementations[name](data) for name, data in SCENARIOS]


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tests/parity/compare.py PATH_TO_PARITY_EXAMPLE")
    pin = Path(__file__).with_name("requirements.txt").read_text().strip()
    installed = f"langgraph=={version('langgraph')}"
    if installed != pin:
        raise SystemExit(f"expected {pin}, found {installed}")

    expected = reference_results()
    rust = subprocess.run(
        [str(Path(sys.argv[1]).resolve())],
        input=json.dumps(SCENARIOS),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=60,
    )
    actual = json.loads(rust.stdout)
    if actual != expected:
        def lines(value):
            return json.dumps(value, sort_keys=True, indent=2).splitlines(keepends=True)

        diff = difflib.unified_diff(lines(expected), lines(actual), installed, "Rust")
        raise SystemExit("".join(diff))
    print(f"Matched {len(SCENARIOS)} executions against {installed}")


if __name__ == "__main__":
    main()
