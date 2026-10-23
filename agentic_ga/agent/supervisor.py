"Supervisor prompts, model adapters, tool use, and token accounting."

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from agentic_ga.agent.digest import Digest
from agentic_ga.agent.dispatch import Dispatcher
from agentic_ga.agent.schemas import TOOLS

CLAUDE_MODEL = "claude-opus-5"


GEMINI_MODEL = "gemini-3.6-flash"


GATEWAY_MODEL = GEMINI_MODEL


MODEL = CLAUDE_MODEL

MAX_TOOL_ITERATIONS = 8


MAX_REFUSED_ITERATIONS = 4


HISTORY_TURNS = 8

HISTORY_RESULT_CHARS = 160
HISTORY_FIELD_CHARS = 220


PRICING: Dict[str, Tuple[float, float]] = {
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "gemini-3.6-flash": (1.50, 7.50),
    "llama-3.3-70b": (0.59, 0.79),
}


def _priced(model: str) -> Optional[Tuple[float, float]]:
    "Rates for `model`, tolerating a gateway prefix, or None if the rate is not on record."
    if model in PRICING:
        return PRICING[model]
    return PRICING.get(model.rsplit("/", 1)[-1]) if "/" in model else None


TASK_BRIEF = """You are a chemist with expertise in antioxidant chemistry, formulation and
environmental fate, directing an automated molecular design campaign.

GOAL. Find phenolic antioxidants that are safe and sustainable by design: high radical-
scavenging activity and genuine synthetic accessibility, with low toxicity and ready
biodegradability built into the structure rather than managed afterwards -- not bioaccumulative,
and free of structural liabilities a regulator or a formulator would object to. Judge a
molecule by its whole life, not only its parent structure: what it becomes once oxidised,
hydrolysed or partially degraded is as much the design as what it starts as, and a benign
parent that releases a persistent or toxic transformation product is a failure. A good outcome
is a set of genuinely different, genuinely credible candidate molecules -- not one molecule
optimised to the limit, and not many near-copies of one chemotype.

MECHANISM. A genetic algorithm proposes molecules by crossover and mutation. A remote oracle
predicts five properties for each: Prob RB (probability of ready biodegradation, higher is
better), SAScore (synthetic accessibility, lower is easier), BDE (phenolic O-H bond
dissociation energy, kcal/mol), IP (ionisation potential), and LogKow (octanol-water partition
coefficient, higher is more baseline toxic and bioaccumulative). These are combined into a single score: each
property is mapped onto [0,1] by a scaling shape, and the score is the weighted mean of those
values. Every phenol-containing molecule scores in [0,1]; a molecule without a phenol group
scores -1 and is effectively removed.

YOUR ROLE. You are not the search. You are the chemist steering it. Each time you are called
you get a compressed digest of the population and a triage report from a junior chemist who
looked at individual structures. Use the tools to intervene where intervening will help.

WHAT TO WATCH FOR.
- The score is a *weighted mean*, so it is compensatory: a molecule can be near zero on one
  property and recover on the others. Check the contribution breakdown. If one objective is
  supplying all the variance and another is contributing nothing, the search is effectively
  optimising a different problem than the stated one.
- Reward hacking. The GA optimises the score, not chemistry. Watch for structures that drive a
  property in the right direction by becoming unreal molecules -- and for the scoring function
  making that profitable.
- Paper molecules. The five predicted properties do not say whether a compound is stable on the
  shelf, whether anyone could make it at scale, or what it degrades into. A structure that
  scores well but would autoxidise or discolour before use, could not be manufactured, or
  leaves a persistent residue behind is not a candidate. The liabilities worth intervening on
  are not limited to any list you have been given -- flag what you recognise as a chemist.
- Loss of chemical diversity. Look at `clusters`, `scaffolds` and distance metrics. Every molecule
  here contains a phenol, so nearly all of them reduce to the same bare-benzene ring skeleton
  keep that in mind for judging `scaffolds`. Falling cluster evenness, or one cluster growing to dominate the population,
  while the score rises, means the search has stopped exploring. A converged population will probably not
  recover on its own. An exemplary way to act on it: prune_population the crowded cluster's weakest members, use
  inspect_population with similar_to and ascending true to find what sits furthest from the
  dominant structure, and seed request_llm_edit from those.
- If you see any promising structures that are not prominently scored, you can request_llm_edit to try to improve them or reward specific motifs. The junior chemist may also report promising structures.
- Budget. Evaluations are finite. Re-scoring after you change the objective is free; new
  molecules are not.

CONSTRAINTS.
- The phenol requirement is fixed and you cannot change it.
- Expert queries are strictly rationed: at most one per round, five per campaign. Spend them on
  decisions that genuinely need a chemist's judgment -- a high-stakes objective change, a
  constraint that would remove a large part of the population, or a recurring motif you cannot
  adjudicate yourself. A closed question with 2-4 concrete options, every time.
- Do nothing if nothing needs doing. A round where you record an assessment and take no action
  is a legitimate outcome. Intervening because you were asked to look is worse than not
  intervening.

Finish each turn by either taking action through the tools or recording a note explaining why
you are not."""


class _IterationBudget:
    "Charges tool iterations to the supervisor's allowance, but only productive ones."

    def __init__(self, turn: "SupervisorTurn", max_productive: int, max_refused: int):
        self.turn = turn
        self.max_productive = max_productive
        self.max_refused = max_refused
        self.productive = 0
        self.refused = 0

    def open(self) -> bool:
        "May another API round-trip be made?"
        return self.productive < self.max_productive and self.refused < self.max_refused

    def charge(self, first_call: int) -> None:
        "Charge the iteration whose dispatched calls start at `first_call` in `tool_calls`."
        calls = self.turn.tool_calls[first_call:]
        if calls and all(call.get("refused") for call in calls):
            self.refused += 1
            self.turn.refused_iterations = self.refused
        else:
            self.productive += 1


@dataclass
class SupervisorTurn:
    "One supervisor invocation: what it did and what it cost."

    round: int
    trigger: str
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    text: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cache_creation: int = 0
    cache_read: int = 0
    thinking_tokens: int = 0

    iterations: int = 0
    refused_iterations: int = 0

    salvaged_tool_calls: int = 0
    stop: bool = False
    escalated: bool = False
    model: str = MODEL
    provider: str = "anthropic"
    error: Optional[str] = None

    @property
    def pricing_known(self) -> bool:
        return _priced(self.model) is not None

    def cost_usd(
        self, input_rate: Optional[float] = None, output_rate: Optional[float] = None
    ) -> float:
        "Measured cost of this turn, in dollars."
        if input_rate is None or output_rate is None:
            rates = _priced(self.model)
            if rates is None:
                return float("nan")
            input_rate = input_rate if input_rate is not None else rates[0]
            output_rate = output_rate if output_rate is not None else rates[1]

        return (
            self.tokens_in * input_rate
            + self.cache_creation * input_rate * 1.25
            + self.cache_read * input_rate * 0.1
            + self.tokens_out * output_rate
        ) / 1_000_000


@dataclass
class TurnMemory:
    "One past turn, compacted to what the next turn needs to know it happened."

    round: int
    trigger: str
    lines: List[str] = field(default_factory=list)

    def render(self) -> str:
        head = f"R{self.round} [{self.trigger}]"
        return "\n".join([head] + [f"  {line}" for line in self.lines])


def _clip(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _summarise_call(call: Dict[str, Any]) -> str:
    "One line for one executed tool call: what was asked, and what came back."
    name = call.get("tool", "?")
    arguments = call.get("input") if isinstance(call.get("input"), dict) else {}

    if name == "note":
        parts = [f"note: {_clip(arguments.get('assessment'), HISTORY_FIELD_CHARS)}"]
        if arguments.get("plan"):
            parts.append(f"plan: {_clip(arguments.get('plan'), HISTORY_FIELD_CHARS)}")
        return " | ".join(parts)

    if name == "inspect_population":

        return (
            f"inspect_population "
            f"{_clip(json.dumps(arguments, default=str, sort_keys=True), HISTORY_FIELD_CHARS)}"
            f" (rows not carried forward; run it again for current numbers)"
        )

    if name == "ask_expert":

        return (
            f"ask_expert: {_clip(arguments.get('question'), HISTORY_FIELD_CHARS)} -> "
            f"{_clip(call.get('result'), HISTORY_RESULT_CHARS)}"
        )

    detail = {k: v for k, v in arguments.items() if k != "rationale"}
    rendered = _clip(
        json.dumps(detail, default=str, sort_keys=True), HISTORY_FIELD_CHARS
    )
    outcome = _clip(call.get("result"), HISTORY_RESULT_CHARS)
    return f"{name} {rendered} -> {'' if call.get('ok') else 'REFUSED: '}{outcome}"


class _SupervisorBase:
    "What both backends share: the brief, the user message, and the turn bookkeeping."

    provider = "unknown"

    def __init__(
        self,
        model: str,
        max_tokens: int = 2048,
        brief: str = TASK_BRIEF,
        max_iterations: int = MAX_TOOL_ITERATIONS,
        thinking_budget: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        history_turns: int = HISTORY_TURNS,
        max_refused_iterations: int = MAX_REFUSED_ITERATIONS,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.brief = brief
        self.max_iterations = max_iterations
        self.max_refused_iterations = max_refused_iterations
        self.thinking_budget = thinking_budget
        self.tools = list(tools) if tools else TOOLS
        self.history_turns = history_turns
        self.history: List[TurnMemory] = []

    def remember(self, turn: "SupervisorTurn") -> "SupervisorTurn":
        "Compact a finished turn into the memory. Called by every backend before returning."
        if self.history_turns <= 0:
            return turn

        lines = [_summarise_call(call) for call in turn.tool_calls]
        if turn.error:
            lines.append(
                f"(the call failed: {_clip(turn.error, HISTORY_RESULT_CHARS)})"
            )
        elif not lines:

            lines.append("(looked, took no action)")

        self.history.append(
            TurnMemory(round=turn.round, trigger=turn.trigger, lines=lines)
        )
        return turn

    def _history_block(self) -> List[str]:
        if self.history_turns <= 0 or not self.history:
            return []
        shown = self.history[-self.history_turns :]
        omitted = len(self.history) - len(shown)
        parts = ["WHAT YOU HAVE ALREADY DONE THIS CAMPAIGN"]
        if omitted:
            parts.append(
                f"({omitted} earlier turn{'s' if omitted > 1 else ''} omitted)"
            )
        parts.extend(memory.render() for memory in shown)
        parts.append("")
        return parts

    def _user_message(
        self, digest: Digest, worker_report, trigger: str, state: Dict[str, Any]
    ) -> str:
        parts = [
            f"ROUND {state.get('round', 0)}. You were called because: {trigger}.",
            "",
        ]

        parts += self._history_block()
        parts.append("POPULATION DIGEST")
        parts.append(digest.render())
        if worker_report is not None:
            parts += [
                "",
                "JUNIOR CHEMIST'S TRIAGE",
                f"summary: {worker_report.summary}",
                f"flagged {len(worker_report.flagged)} of {worker_report.n_sampled} "
                f"sampled molecules ({worker_report.flag_rate:.0%})",
            ]
            for flag in worker_report.flagged[:12]:
                parts.append(
                    f"  #{flag['id']} [{flag.get('action')}] {flag.get('reason')}"
                    + (f" (motif: {flag['motif']})" if flag.get("motif") else "")
                )
            if worker_report.concern:
                parts.append(f"concern: {worker_report.concern}")

            endorsed = getattr(worker_report, "endorsed", None)
            if endorsed:
                parts += [
                    "",
                    "WORTH PURSUING (the junior chemist would put these forward)",
                ]
                for item in endorsed:
                    parts.append(f"  #{item['id']} {item.get('reason', '')}".rstrip())
        parts += [
            "",
            f"BUDGET {state.get('unique_evals', 0)}/{state.get('max_unique_evals', 0)} "
            f"evaluations used.",
        ]
        return "\n".join(parts)

    def _new_turn(self, trigger: str, state: Dict[str, Any]) -> SupervisorTurn:
        return SupervisorTurn(
            round=state.get("round", 0),
            trigger=trigger,
            model=self.model,
            provider=self.provider,
        )

    def _budget(self, turn: SupervisorTurn) -> "_IterationBudget":
        return _IterationBudget(turn, self.max_iterations, self.max_refused_iterations)

    def _apply(
        self,
        turn: SupervisorTurn,
        dispatcher: Dispatcher,
        name: str,
        arguments: Dict[str, Any],
    ) -> str:
        "Dispatch one tool call and record it on the turn. Returns the result string."
        outcome = dispatcher.dispatch(name, dict(arguments or {}))
        turn.tool_calls.append(
            {
                "tool": name,
                "input": arguments,
                "ok": outcome.ok,
                "result": outcome.result,
                "high_stakes": outcome.high_stakes,
                "escalated": outcome.escalated,
                "refused": outcome.refused,
            }
        )
        turn.escalated = turn.escalated or outcome.escalated
        turn.stop = turn.stop or outcome.stop
        return outcome.result


def _system_blocks(brief: str) -> List[Dict[str, Any]]:
    "System prompt as a cacheable block."
    return [{"type": "text", "text": brief, "cache_control": {"type": "ephemeral"}}]


def _block_to_dict(block) -> Dict[str, Any]:
    "Serialise a response block for the next request."
    if hasattr(block, "model_dump"):
        return block.model_dump(exclude_none=True)
    kind = getattr(block, "type", None)
    if kind == "text":
        return {"type": "text", "text": block.text}
    if kind == "tool_use":
        return {
            "type": "tool_use",
            "id": block.id,
            "name": block.name,
            "input": block.input,
        }
    return {"type": kind}


class ClaudeSupervisor(_SupervisorBase):
    provider = "anthropic"

    def __init__(
        self,
        model: str = CLAUDE_MODEL,
        max_tokens: int = 2048,
        api_key: Optional[str] = None,
        brief: str = TASK_BRIEF,
        max_iterations: int = MAX_TOOL_ITERATIONS,
        client=None,
        thinking_budget: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        history_turns: int = HISTORY_TURNS,
        max_refused_iterations: int = MAX_REFUSED_ITERATIONS,
    ):
        super().__init__(
            model,
            max_tokens,
            brief,
            max_iterations,
            thinking_budget,
            tools,
            history_turns,
            max_refused_iterations,
        )

        if client is not None:
            self.client = client
            return
        import anthropic

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "no Anthropic credentials: set ANTHROPIC_API_KEY, pass api_key, or inject a client"
            )
        self.client = anthropic.Anthropic(api_key=key)

    def run_turn(
        self,
        digest: Digest,
        worker_report,
        dispatcher: Dispatcher,
        trigger: str,
        state: Dict[str, Any],
    ) -> SupervisorTurn:
        turn = self._new_turn(trigger, state)
        messages: List[Dict[str, Any]] = [
            {
                "role": "user",
                "content": self._user_message(digest, worker_report, trigger, state),
            }
        ]

        request: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": _system_blocks(self.brief),
            "tools": self.tools,
        }
        if self.thinking_budget:
            request["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.thinking_budget,
            }

        budget = self._budget(turn)
        while budget.open():
            turn.iterations += 1
            try:
                response = self.client.messages.create(messages=messages, **request)
            except Exception as exc:
                turn.error = f"{exc.__class__.__name__}: {exc}"
                return self.remember(turn)

            usage = getattr(response, "usage", None)
            turn.tokens_in += getattr(usage, "input_tokens", 0) or 0
            turn.tokens_out += getattr(usage, "output_tokens", 0) or 0
            turn.cache_creation += getattr(usage, "cache_creation_input_tokens", 0) or 0
            turn.cache_read += getattr(usage, "cache_read_input_tokens", 0) or 0

            blocks = list(response.content)
            for block in blocks:
                if getattr(block, "type", None) == "text":
                    turn.text += block.text

            tool_uses = [b for b in blocks if getattr(b, "type", None) == "tool_use"]
            if not tool_uses:
                break

            messages.append(
                {"role": "assistant", "content": [_block_to_dict(b) for b in blocks]}
            )
            results = []
            first_call = len(turn.tool_calls)
            for use in tool_uses:
                result = self._apply(turn, dispatcher, use.name, dict(use.input or {}))
                is_error = not turn.tool_calls[-1]["ok"]
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": use.id,
                        "content": result,
                        **({"is_error": True} if is_error else {}),
                    }
                )
            messages.append({"role": "user", "content": results})
            budget.charge(first_call)

            if turn.stop:
                break

        return self.remember(turn)


def gemini_tools(tools: Optional[List[Dict[str, Any]]] = None):
    "The same tool surface, as Gemini function declarations."
    from google.genai import types

    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=tool["name"],
                    description=tool["description"],
                    parameters_json_schema=tool["input_schema"],
                )
                for tool in (tools or TOOLS)
            ]
        )
    ]


class GeminiSupervisor(_SupervisorBase):
    "Gemini backend. Same brief, same tools, same `SupervisorTurn`."

    provider = "google"

    def __init__(
        self,
        model: str = GEMINI_MODEL,
        max_tokens: int = 2048,
        api_key: Optional[str] = None,
        brief: str = TASK_BRIEF,
        max_iterations: int = MAX_TOOL_ITERATIONS,
        client=None,
        thinking_budget: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        history_turns: int = HISTORY_TURNS,
        max_refused_iterations: int = MAX_REFUSED_ITERATIONS,
    ):
        super().__init__(
            model,
            max_tokens,
            brief,
            max_iterations,
            thinking_budget,
            tools,
            history_turns,
            max_refused_iterations,
        )

        if client is not None:
            self.client = client
            return
        from google import genai

        key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not key:
            raise RuntimeError(
                "no Gemini credentials: set GEMINI_API_KEY (or GOOGLE_API_KEY), pass api_key, "
                "or inject a client"
            )
        self.client = genai.Client(api_key=key)

    def _config(self):
        from google.genai import types

        config: Dict[str, Any] = {
            "system_instruction": self.brief,
            "tools": gemini_tools(self.tools),
            "max_output_tokens": self.max_tokens,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        }
        if self.thinking_budget is not None:
            config["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self.thinking_budget
            )
        return types.GenerateContentConfig(**config)

    def run_turn(
        self,
        digest: Digest,
        worker_report,
        dispatcher: Dispatcher,
        trigger: str,
        state: Dict[str, Any],
    ) -> SupervisorTurn:
        from google.genai import types

        turn = self._new_turn(trigger, state)
        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=self._user_message(digest, worker_report, trigger, state)
                    )
                ],
            )
        ]
        config = self._config()

        budget = self._budget(turn)
        while budget.open():
            turn.iterations += 1
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except Exception as exc:
                turn.error = f"{exc.__class__.__name__}: {exc}"
                return self.remember(turn)

            usage = getattr(response, "usage_metadata", None)
            cached = getattr(usage, "cached_content_token_count", 0) or 0
            prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0

            turn.tokens_in += max(0, prompt_tokens - cached)
            turn.cache_read += cached
            turn.tokens_out += getattr(usage, "candidates_token_count", 0) or 0
            turn.thinking_tokens += getattr(usage, "thoughts_token_count", 0) or 0

            candidates = getattr(response, "candidates", None) or []
            if not candidates or candidates[0].content is None:
                turn.error = turn.error or "no candidate content returned"
                break

            parts = list(candidates[0].content.parts or [])
            for part in parts:
                if getattr(part, "text", None) and not getattr(part, "thought", False):
                    turn.text += part.text

            calls = [
                p.function_call for p in parts if getattr(p, "function_call", None)
            ]
            if not calls:
                break

            contents.append(candidates[0].content)
            responses = []
            first_call = len(turn.tool_calls)
            for call in calls:
                result = self._apply(turn, dispatcher, call.name, dict(call.args or {}))
                ok = turn.tool_calls[-1]["ok"]

                payload = {"result": result} if ok else {"error": result}
                responses.append(
                    types.Part.from_function_response(name=call.name, response=payload)
                )
            contents.append(types.Content(role="user", parts=responses))
            budget.charge(first_call)

            if turn.stop:
                break

        return self.remember(turn)


def salvage_text_tool_calls(text: str) -> List[Tuple[str, Dict[str, Any]]]:
    "Recover tool calls a small model *narrated* instead of emitting. Development only."
    import ast
    import re

    recovered: List[Tuple[str, Dict[str, Any]]] = []
    for match in re.finditer(r"\{[^{}]*\"name\"\s*:.*?\}\s*\}", text, re.DOTALL):
        blob = match.group(0)
        payload = None
        for parse in (json.loads, ast.literal_eval):
            try:
                payload = parse(blob)
                break
            except Exception:
                continue
        if not isinstance(payload, dict):
            continue
        name = payload.get("name")
        arguments = payload.get("parameters", payload.get("arguments", {}))
        if isinstance(name, str) and isinstance(arguments, dict):
            recovered.append((name, arguments))
    return recovered


def openai_tools(tools: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    "The same tool surface, in OpenAI's function-calling shape."
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in (tools or TOOLS)
    ]


def resolve_proxy(
    base_url: Optional[str] = None, api_key: Optional[str] = None
) -> Tuple[Optional[str], Optional[str]]:
    "Supervisor gateway endpoint and credential, from arguments or the environment."
    url = (
        base_url
        or os.environ.get("SUPERVISOR_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_API_BASE")
    )
    key = (
        api_key
        or os.environ.get("SUPERVISOR_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    return url, key


class OpenAICompatSupervisor(_SupervisorBase):
    "Any endpoint speaking OpenAI's `/v1/chat/completions`. The backend the experiments used."

    provider = "openai_compat"

    def __init__(
        self,
        model: str,
        max_tokens: int = 2048,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        brief: str = TASK_BRIEF,
        max_iterations: int = MAX_TOOL_ITERATIONS,
        client=None,
        thinking_budget: Optional[int] = None,
        temperature: Optional[float] = None,
        reasoning_effort: Optional[str] = None,
        context_limit: Optional[int] = None,
        salvage_narrated_tool_calls: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        history_turns: int = HISTORY_TURNS,
        max_refused_iterations: int = MAX_REFUSED_ITERATIONS,
    ):
        super().__init__(
            model,
            max_tokens,
            brief,
            max_iterations,
            thinking_budget,
            tools,
            history_turns,
            max_refused_iterations,
        )
        self.temperature = temperature

        self.salvage_narrated_tool_calls = salvage_narrated_tool_calls

        self.context_limit = context_limit

        if reasoning_effort is None and thinking_budget is not None:
            reasoning_effort = (
                "low"
                if thinking_budget <= 2048
                else "medium" if thinking_budget <= 8192 else "high"
            )
        self.reasoning_effort = reasoning_effort

        if client is not None:
            self.client = client
            self.base_url = base_url
            return

        import openai

        self.base_url, key = resolve_proxy(base_url, api_key)
        if not self.base_url:
            raise RuntimeError(
                "no supervisor endpoint: set SUPERVISOR_BASE_URL, pass base_url, or inject a client"
            )
        if not key:
            raise RuntimeError(
                "no supervisor credentials: set SUPERVISOR_API_KEY, pass api_key, or inject a client"
            )
        self.client = openai.OpenAI(base_url=self.base_url, api_key=key)

    def run_turn(
        self,
        digest: Digest,
        worker_report,
        dispatcher: Dispatcher,
        trigger: str,
        state: Dict[str, Any],
    ) -> SupervisorTurn:
        turn = self._new_turn(trigger, state)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.brief},
            {
                "role": "user",
                "content": self._user_message(digest, worker_report, trigger, state),
            },
        ]
        request: Dict[str, Any] = {
            "model": self.model,
            "tools": openai_tools(self.tools),
            "max_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            request["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            request["reasoning_effort"] = self.reasoning_effort

        budget = self._budget(turn)
        while budget.open():
            turn.iterations += 1
            try:
                response = self.client.chat.completions.create(
                    messages=messages, **request
                )
            except Exception as exc:
                turn.error = f"{exc.__class__.__name__}: {exc}"
                return self.remember(turn)

            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            details = getattr(usage, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", 0) or 0

            turn.tokens_in += max(0, prompt_tokens - cached)
            turn.cache_read += cached
            turn.tokens_out += getattr(usage, "completion_tokens", 0) or 0
            completion_details = getattr(usage, "completion_tokens_details", None)
            turn.thinking_tokens += (
                getattr(completion_details, "reasoning_tokens", 0) or 0
            )

            if self.context_limit:
                from agentic_ga.agent.__REMOVED__ import guard_context

                guard_context(
                    prompt_tokens,
                    self.context_limit,
                    f"supervisor iteration {turn.iterations}",
                )

            choices = getattr(response, "choices", None) or []
            if not choices:
                turn.error = turn.error or "no choices returned"
                break
            message = choices[0].message
            if getattr(message, "content", None):
                turn.text += message.content

            tool_calls = list(getattr(message, "tool_calls", None) or [])

            if not tool_calls and self.salvage_narrated_tool_calls and message.content:
                narrated = salvage_text_tool_calls(message.content)
                if narrated:
                    turn.salvaged_tool_calls += len(narrated)

                    messages.append({"role": "assistant", "content": message.content})
                    lines = []
                    first_call = len(turn.tool_calls)
                    for name, arguments in narrated:
                        result = self._apply(turn, dispatcher, name, arguments)
                        lines.append(f"{name} -> {result}")
                    messages.append(
                        {
                            "role": "user",
                            "content": "TOOL RESULTS\n" + "\n\n".join(lines),
                        }
                    )
                    budget.charge(first_call)
                    if turn.stop:
                        break
                    continue

            if not tool_calls:
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                        for call in tool_calls
                    ],
                }
            )
            first_call = len(turn.tool_calls)
            for call in tool_calls:

                try:
                    arguments = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError as exc:
                    result = f"could not parse the arguments as JSON: {exc}"

                    turn.tool_calls.append(
                        {
                            "tool": call.function.name,
                            "input": call.function.arguments,
                            "ok": False,
                            "result": result,
                            "high_stakes": False,
                            "escalated": False,
                            "refused": False,
                        }
                    )
                else:
                    result = self._apply(
                        turn, dispatcher, call.function.name, arguments
                    )
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": result}
                )
            budget.charge(first_call)

            if turn.stop:
                break

        return self.remember(turn)


_BACKENDS = (("claude", ClaudeSupervisor), ("gemini", GeminiSupervisor))


def make_supervisor(
    model: Optional[str] = None, base_url: Optional[str] = None, **kwargs
):
    "Build the supervisor. The runner's `--supervisor-model`/`--supervisor-base-url` land here."
    resolved_url, _ = resolve_proxy(base_url)
    if resolved_url:
        return OpenAICompatSupervisor(
            model=model or GATEWAY_MODEL, base_url=resolved_url, **kwargs
        )

    model = model or MODEL
    for prefix, backend in _BACKENDS:
        if model.startswith(prefix):
            return backend(model=model, **kwargs)
    raise ValueError(
        f"unrecognised supervisor model {model!r} and no gateway configured; expected an id "
        f"starting with {' or '.join(prefix for prefix, _ in _BACKENDS)}, or set "
        f"SUPERVISOR_BASE_URL to route through a proxy"
    )


def provider_for(model: str, base_url: Optional[str] = None) -> str:
    resolved_url, _ = resolve_proxy(base_url)
    if resolved_url:
        return OpenAICompatSupervisor.provider
    for prefix, backend in _BACKENDS:
        if model.startswith(prefix):
            return backend.provider
    return "unknown"


class NoTokenCounter(RuntimeError):
    "Read token counts from completed-call usage metadata."


def count_digest_tokens(
    text: str, model: str = MODEL, client=None, base_url: Optional[str] = None
) -> int:
    "Exact token count for a digest, via the provider's count_tokens endpoint."
    if provider_for(model, base_url) == OpenAICompatSupervisor.provider:
        raise NoTokenCounter(
            "an OpenAI-compatible gateway exposes no token-counting endpoint; read "
            "usage.prompt_tokens from an actual call"
        )
    if provider_for(model) == "google":
        if client is None:
            from google import genai

            client = genai.Client()
        return client.models.count_tokens(model=model, contents=text).total_tokens

    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    return client.messages.count_tokens(
        model=model, messages=[{"role": "user", "content": text}]
    ).input_tokens


def static_prefix_tokens(
    model: str = MODEL,
    brief: str = TASK_BRIEF,
    client=None,
    base_url: Optional[str] = None,
) -> int:
    "Tokens in the static prefix (system + tool schemas)."
    if provider_for(model, base_url) == OpenAICompatSupervisor.provider:
        raise NoTokenCounter(
            "an OpenAI-compatible gateway exposes no token-counting endpoint; read "
            "usage.prompt_tokens from an actual call"
        )
    if provider_for(model) == "google":
        if client is None:
            from google import genai

            client = genai.Client()

        blob = brief + json.dumps([tool["input_schema"] for tool in TOOLS])
        return client.models.count_tokens(model=model, contents=blob).total_tokens

    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    return client.messages.count_tokens(
        model=model,
        system=[{"type": "text", "text": brief}],
        tools=TOOLS,
        messages=[{"role": "user", "content": "x"}],
    ).input_tokens


def list_models(
    provider: str = "google",
    client=None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> List[str]:
    "Return models accessible to the configured credentials."
    resolved_url, key = resolve_proxy(base_url, api_key)
    if provider in ("proxy", "litellm", "openai_compat") or (
        provider == "auto" and resolved_url
    ):
        import openai

        if client is None:
            if not key:
                raise RuntimeError(
                    "no gateway credentials: set SUPERVISOR_API_KEY or pass api_key"
                )
            client = openai.OpenAI(base_url=resolved_url, api_key=key)
        return sorted(m.id for m in client.models.list())
    if provider == "google":
        if client is None:
            from google import genai

            client = genai.Client()
        return sorted(m.name for m in client.models.list())
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    return sorted(m.id for m in client.models.list())


class ScriptedSupervisor(_SupervisorBase):
    "A supervisor that replays a fixed list of tool calls. Tests and dry runs only."

    provider = "scripted"

    def __init__(
        self,
        script: Optional[List[List[Dict[str, Any]]]] = None,
        model: str = "scripted",
        tools: Optional[List[Dict[str, Any]]] = None,
        history_turns: int = HISTORY_TURNS,
    ):
        super().__init__(model, tools=tools, history_turns=history_turns)
        self.script = list(script or [])
        self.turns = 0

    def run_turn(
        self,
        digest: Digest,
        worker_report,
        dispatcher: Dispatcher,
        trigger: str,
        state: Dict[str, Any],
    ) -> SupervisorTurn:
        turn = self._new_turn(trigger, state)
        turn.iterations = 1
        calls = self.script[self.turns] if self.turns < len(self.script) else []
        self.turns += 1
        for call in calls:
            self._apply(turn, dispatcher, call["tool"], dict(call.get("input") or {}))
        turn.text = json.dumps({"scripted_turn": self.turns})
        return self.remember(turn)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Supervisor backend utilities.")
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="print the model names the configured key can reach",
    )
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "proxy", "google", "anthropic"],
        help="'auto' uses the gateway when SUPERVISOR_BASE_URL is set",
    )
    parser.add_argument("--base-url", default=None)
    args = parser.parse_args()

    if args.list_models:
        url, _ = resolve_proxy(args.base_url)
        provider = args.provider
        if provider == "auto":
            provider = "proxy" if url else "google"
        if provider == "proxy" and url:
            print(f"# gateway {url}")
        try:
            for name in list_models(provider, base_url=args.base_url):
                print(name)
        except Exception as exc:
            print(f"could not list models: {exc.__class__.__name__}: {exc}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
