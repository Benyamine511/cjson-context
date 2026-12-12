"""Example: three agent roles read only what they need from one shared state, under a token budget.

Run: python examples/context_projection.py   (exact token counts with: pip install "cjson-context[tokenizer]")
"""

import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cjson_context import CJSONPipeline, ContextProjector, ContextSpec, PipelineContract, PipelineHop

# Without tiktoken the counter is a safe upper bound (3-4x too high on JSON): scale the budgets.
SCALE = 1 if importlib.util.find_spec("tiktoken") else 5
AGENTS = ["Planner", "Coder", "Tester", "Reviewer"]
contract = PipelineContract(name="context-projection-demo")
for hop, agent in enumerate(AGENTS, start=1):
    contract.add_hop(hop, agent)

pipeline = CJSONPipeline(session_id="demo", contract=contract)

contributions = [
    {
        "task": {"id": "T-42", "goal": "Add retry with exponential backoff to the HTTP client"},
        "plan": {"steps": ["add retry helper", "wire it in client.get", "cover with tests"]},
        "repo": {
            f"module_{i}": {"loc": 100 + i, "owner": f"team-{i % 3}"} for i in range(200)
        },  # big, mostly irrelevant
    },
    {"code": {"client_py": {"diff": "+def retry(...): ...", "lines_added": 31}}, "status": {"stage": "coded"}},
    {"tests": {"passed": 17, "failed": 1, "failures": ["test_backoff_cap"]}, "status": {"stage": "tested"}},
    {
        "review": {"verdict": "changes_requested", "comments": ["cap the backoff at 30s"]},
        "status": {"stage": "reviewed"},
    },
]
for hop, (agent, data) in enumerate(zip(AGENTS, contributions), start=1):
    pipeline.process_hop(PipelineHop(hop, agent, data, [f"{agent} did its part"], 0.9))

# Reusable role profiles. Optional paths are listed by decreasing priority: when the
# token budget is exceeded the LAST ones are dropped first; required paths never are.
projector = ContextProjector()
projector.register(
    ContextSpec(
        "coder",
        ("task.goal", "plan.steps"),
        optional_paths=("tests.failures", "review.comments"),
        max_tokens=60 * SCALE,
    )
)
projector.register(
    ContextSpec("tester", ("code.client_py.diff", "tests"), include_last_delta=True, max_tokens=120 * SCALE)
)
projector.register(ContextSpec("reviewer", ("task", "plan", "code", "tests", "status.*"), max_tokens=150 * SCALE))

full_state = pipeline.get_state()
for role in projector.roles:
    # Real API: the pipeline (sender) or a receiver's StateStore both expose project_context().
    ctx = pipeline.project_context(projector.get(role))
    print(
        f"--- {role}: {ctx.token_count}/{ctx.token_budget} tokens ({ctx.token_counter_mode}), truncated={ctx.truncated}"
    )
    print(
        f"    included={list(ctx.included_paths)} dropped={list(ctx.dropped_paths)} missing={list(ctx.missing_required)}"
    )
    print(ctx.to_prompt_block())

try:
    pipeline.project_context(ContextSpec("tiny", ("task", "plan", "code"), max_tokens=10))
except ValueError as exc:  # fail closed: never a silent overflow of the budget
    print("budget guard:", exc)

print("full state would be", len(json.dumps(full_state)), "bytes of JSON in every prompt")
