import json
import random
from types import SimpleNamespace

import pytest

from agentic_ga.agent.digest import DigestBuilder
from agentic_ga.agent.supervisor import (
    ClaudeSupervisor,
    SupervisorTurn,
    TASK_BRIEF,
    _system_blocks,
)
from agentic_ga.agent.worker import (
    ChatWorker,
    RuleBasedWorker,
    WorkerReport,
    _coerce,
    _extract_json,
)
from agentic_ga.agent.dispatch import Dispatcher


@pytest.fixture
def digest(port_factory):
    port = port_factory()
    port.advance_ga(2)
    return port, DigestBuilder().build(
        port.get_population(), port.get_state(), port.get_scoring_config()
    )


def _fake_groq(content, prompt_tokens=4000, completion_tokens=300):
    message = SimpleNamespace(content=content)
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        ),
    )
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: completion)
        )
    )


def test_the_worker_raises_rather_than_silently_falling_back(digest):
    _, d = digest

    def boom(**kwargs):
        raise RuntimeError("503")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=boom))
    )
    with pytest.raises(RuntimeError, match="failed after"):
        ChatWorker(client=client, max_retries=2).triage(d)


def test_hallucinated_molecule_ids_are_dropped_so_the_flag_rate_stays_honest():
    report = _coerce(
        {
            "flagged": [
                {"id": 1, "reason": "a", "action": "drop"},
                {"id": 999, "reason": "invented", "action": "drop"},
            ],
            "summary": "s",
        },
        n_sampled=10,
    )
    assert [f["id"] for f in report.flagged] == [1]
    assert report.flag_rate == pytest.approx(0.1)


def test_the_flag_rate_can_never_exceed_one():
    report = _coerce(
        {
            "flagged": [
                {"id": i, "reason": "a", "action": "drop"} for i in range(1, 30)
            ],
            "summary": "s",
        },
        n_sampled=5,
    )
    assert report.flag_rate <= 1.0


def test_an_unknown_action_degrades_to_keep():
    report = _coerce(
        {"flagged": [{"id": 1, "reason": "a", "action": "obliterate"}], "summary": "s"},
        n_sampled=5,
    )
    assert report.flagged[0]["action"] == "keep"


def test_flags_returned_as_a_mapping_are_accepted():
    report = _coerce(
        {
            "flagged": {"first": {"id": 2, "reason": "a", "action": "drop"}},
            "summary": "s",
        },
        n_sampled=5,
    )
    assert len(report.flagged) == 1


def test_json_is_recovered_from_a_chatty_reply():
    assert (
        _extract_json('Sure! {"flagged": [], "summary": "x"} hope that helps')[
            "summary"
        ]
        == "x"
    )
    assert _extract_json("not json at all") == {}


def test_flag_ids_resolve_back_to_the_sampled_molecules(digest):
    _, d = digest
    report = WorkerReport(
        flagged=[
            {"id": 1, "reason": "a", "action": "drop"},
            {"id": 2, "reason": "b", "action": "keep"},
        ],
        n_sampled=len(d.sample),
    )
    dropped = report.smiles_for(d, action="drop")
    assert dropped == [d.molecules[d.sample[0]].smiles]


def test_motifs_are_deduplicated_case_insensitively():
    report = WorkerReport(
        flagged=[
            {"id": 1, "motif": "Gem-Diol", "reason": "", "action": "drop"},
            {"id": 2, "motif": "gem-diol", "reason": "", "action": "drop"},
        ],
        n_sampled=5,
    )
    assert report.motifs() == ["gem-diol"]


def test_the_static_prefix_is_marked_cacheable():
    blocks = _system_blocks(TASK_BRIEF)
    assert blocks[-1]["cache_control"] == {"type": "ephemeral"}


def test_the_brief_never_mentions_the_evaluation():
    lowered = TASK_BRIEF.lower()
    for forbidden in (
        "independent evaluation",
        "suitability",
        "distinct suitable",
        "property band",
        "butina",
        "murcko",
        "structural alert set",
    ):
        assert (
            forbidden not in lowered
        ), f"the task brief leaks the metric: {forbidden!r}"


def test_the_brief_states_the_phenol_constraint_is_fixed():
    assert "phenol requirement is fixed" in TASK_BRIEF


def _fake_anthropic(responses):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return responses[min(len(calls) - 1, len(responses) - 1)]

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    return client, calls


def _response(blocks, cache_read=1150, cache_creation=0):
    return SimpleNamespace(
        content=blocks,
        usage=SimpleNamespace(
            input_tokens=1800,
            output_tokens=250,
            cache_creation_input_tokens=cache_creation,
            cache_read_input_tokens=cache_read,
        ),
    )


class _Text:
    type = "text"

    def __init__(self, text):
        self.text = text

    def model_dump(self, exclude_none=True):
        return {"type": "text", "text": self.text}


class _ToolUse:
    type = "tool_use"

    def __init__(self, name, tool_input, identifier="tu_1"):
        self.name = name
        self.input = tool_input
        self.id = identifier

    def model_dump(self, exclude_none=True):
        return {
            "type": "tool_use",
            "id": self.id,
            "name": self.name,
            "input": self.input,
        }


def test_a_tool_calling_turn_dispatches_and_reports_usage(digest):
    port, d = digest
    responses = [
        _response([_Text("looking"), _ToolUse("note", {"assessment": "fine"})]),
        _response([_Text("done")]),
    ]
    client, calls = _fake_anthropic(responses)

    supervisor = ClaudeSupervisor(client=client)
    turn = supervisor.run_turn(
        d, None, Dispatcher(port), trigger="first_round", state=port.get_state()
    )

    assert [c["tool"] for c in turn.tool_calls] == ["note"]
    assert turn.iterations == 2, "one turn to call the tool, one to close"
    assert turn.tokens_out == 500 and turn.cache_read == 2300
    assert calls[0]["tools"], "tools must be sent so the prefix is cacheable"


def test_tool_results_are_sent_back_in_the_next_request(digest):
    port, d = digest
    responses = [
        _response([_ToolUse("inspect_population", {"order_by": "score", "limit": 3})]),
        _response([_Text("ok")]),
    ]
    client, calls = _fake_anthropic(responses)
    dispatcher = Dispatcher(port)
    dispatcher.start_round(d)
    ClaudeSupervisor(client=client).run_turn(
        d, None, dispatcher, "periodic", port.get_state()
    )

    followup = calls[1]["messages"]
    assert followup[-2]["role"] == "assistant"
    assert followup[-1]["content"][0]["type"] == "tool_result"
    assert followup[-1]["content"][0]["tool_use_id"] == "tu_1"
    assert (
        "id|SMILES" in followup[-1]["content"][0]["content"]
    ), "the drill-down must come back"


def test_a_failed_tool_call_is_marked_as_an_error_for_the_model(digest):
    port, d = digest
    responses = [
        _response(
            [
                _ToolUse(
                    "ask_expert", {"question": "q", "options": ["only one"], "why": "w"}
                )
            ]
        ),
        _response([_Text("ok")]),
    ]
    client, calls = _fake_anthropic(responses)
    ClaudeSupervisor(client=client).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert calls[1]["messages"][-1]["content"][0]["is_error"] is True


def test_an_api_failure_is_recorded_and_does_not_kill_the_campaign(digest):
    port, d = digest

    def boom(**kwargs):
        raise RuntimeError("overloaded")

    client = SimpleNamespace(messages=SimpleNamespace(create=boom))
    turn = ClaudeSupervisor(client=client).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert turn.error and "overloaded" in turn.error
    assert turn.tool_calls == []


def test_the_tool_loop_is_bounded(digest):
    port, d = digest
    client, calls = _fake_anthropic(
        [_response([_ToolUse("note", {"assessment": "again"})])]
    )
    turn = ClaudeSupervisor(client=client, max_iterations=3).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert turn.iterations == 3 and len(calls) == 3


def test_a_refused_call_does_not_spend_a_tool_iteration(digest):
    port, d = digest
    responses = [
        _response(
            [
                _ToolUse(
                    "ask_expert", {"question": "q?", "options": ["a", "b"], "why": "w"}
                )
            ]
        ),
        _response([_ToolUse("note", {"assessment": "decided it myself"})]),
        _response([_Text("done")]),
    ]
    client, calls = _fake_anthropic(responses)

    turn = ClaudeSupervisor(client=client, max_iterations=1).run_turn(
        d, None, Dispatcher(port, expert=None), "periodic", port.get_state()
    )

    assert [c["tool"] for c in turn.tool_calls] == ["ask_expert", "note"]
    assert turn.tool_calls[0]["refused"] and not turn.tool_calls[1]["refused"]
    assert turn.refused_iterations == 1

    assert turn.iterations == 2


def test_refused_iterations_are_bounded(digest):
    port, d = digest
    client, calls = _fake_anthropic(
        [
            _response(
                [
                    _ToolUse(
                        "ask_expert",
                        {"question": "q?", "options": ["a", "b"], "why": "w"},
                    )
                ]
            )
        ]
    )
    turn = ClaudeSupervisor(
        client=client, max_iterations=8, max_refused_iterations=2
    ).run_turn(d, None, Dispatcher(port, expert=None), "periodic", port.get_state())
    assert turn.refused_iterations == 2 and len(calls) == 2


def test_a_malformed_call_still_costs_an_iteration(digest):
    port, d = digest
    client, calls = _fake_anthropic(
        [
            _response(
                [
                    _ToolUse(
                        "add_constraint",
                        {
                            "pattern": "not a smarts((",
                            "weight": "-30%",
                            "unwanted": True,
                            "rationale": "r",
                        },
                    )
                ]
            )
        ]
    )
    turn = ClaudeSupervisor(client=client, max_iterations=2).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert not turn.tool_calls[0]["ok"] and not turn.tool_calls[0]["refused"]
    assert turn.refused_iterations == 0 and len(calls) == 2


def test_a_blocked_tool_is_a_refusal_not_an_error(digest):
    port, d = digest
    responses = [
        _response(
            [_ToolUse("adjust_objective", {"weights": {"BDE": 2.0}, "rationale": "r"})]
        ),
        _response([_Text("understood")]),
    ]
    client, _ = _fake_anthropic(responses)
    turn = ClaudeSupervisor(client=client).run_turn(
        d,
        None,
        Dispatcher(port, blocked_tools=("adjust_objective",)),
        "periodic",
        port.get_state(),
    )
    assert turn.tool_calls[0]["refused"] and turn.refused_iterations == 1


def test_stop_campaign_ends_the_turn_immediately(digest):
    port, d = digest
    client, _ = _fake_anthropic(
        [
            _response([_ToolUse("stop_campaign", {"reason": "converged"})]),
            _response([_Text("x")]),
        ]
    )
    turn = ClaudeSupervisor(client=client).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert turn.stop and turn.iterations == 1


def test_the_cost_model_matches_the_published_rates():
    turn = SupervisorTurn(round=0, trigger="t", tokens_in=1_000_000, tokens_out=0)
    assert turn.cost_usd() == pytest.approx(5.0)

    cached = SupervisorTurn(round=0, trigger="t", cache_read=1_000_000)
    assert cached.cost_usd() == pytest.approx(
        0.5
    ), "a cache read is a tenth of the input rate"

    written = SupervisorTurn(round=0, trigger="t", cache_creation=1_000_000)
    assert written.cost_usd() == pytest.approx(6.25), "a cache write is 1.25x"


def test_an_unpriced_model_reports_nan_rather_than_inventing_a_number():
    import math

    turn = SupervisorTurn(
        round=0,
        trigger="t",
        tokens_in=1_000_000,
        model="some-unpriced-model-v1",
        provider="other",
    )
    assert not turn.pricing_known
    assert math.isnan(turn.cost_usd())

    assert turn.cost_usd(input_rate=0.30, output_rate=2.50) == pytest.approx(0.30)


def test_a_gateway_prefix_does_not_hide_a_known_rate():
    import math

    routed = SupervisorTurn(
        round=0,
        trigger="t",
        tokens_in=1_000_000,
        model="ivia/gemini-3.6-flash",
        provider="openai_compat",
    )
    assert routed.pricing_known
    assert routed.cost_usd() == pytest.approx(1.50)

    unknown = SupervisorTurn(
        round=0,
        trigger="t",
        tokens_in=1_000_000,
        model="ivia/not-a-real-model",
        provider="openai_compat",
    )
    assert not unknown.pricing_known
    assert math.isnan(unknown.cost_usd())


def test_the_user_message_carries_the_digest_and_the_triage(digest):
    port, d = digest
    report = WorkerReport(
        flagged=[
            {"id": 1, "reason": "gem-diol", "action": "drop", "motif": "gem-diol"}
        ],
        summary="lots of diols",
        n_sampled=len(d.sample),
    )
    message = ClaudeSupervisor(client=SimpleNamespace())._user_message(
        d, report, "worker_flag_rate=40%", port.get_state()
    )
    assert "POPULATION DIGEST" in message
    assert "gem-diol" in message
    assert "worker_flag_rate=40%" in message
    assert "BUDGET" in message


def _fake_gemini(
    candidate_parts_sequence, cached=800, prompt=2600, output=250, thoughts=0
):
    from google.genai import types

    calls = []

    def generate_content(*, model, contents, config):
        calls.append({"model": model, "contents": list(contents), "config": config})
        index = min(len(calls) - 1, len(candidate_parts_sequence) - 1)
        candidate = SimpleNamespace(
            content=types.Content(role="model", parts=candidate_parts_sequence[index])
        )
        return SimpleNamespace(
            candidates=[candidate],
            usage_metadata=SimpleNamespace(
                prompt_token_count=prompt,
                cached_content_token_count=cached,
                candidates_token_count=output,
                thoughts_token_count=thoughts,
            ),
        )

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return client, calls


def _part_text(text):
    from google.genai import types

    return types.Part(text=text)


def _part_call(name, args):
    from google.genai import types

    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def test_every_tool_survives_conversion_to_a_gemini_function_declaration():
    from agentic_ga.agent.supervisor import gemini_tools
    from agentic_ga.agent.schemas import TOOL_NAMES

    declarations = gemini_tools()[0].function_declarations
    assert tuple(d.name for d in declarations) == TOOL_NAMES
    adjust = next(d for d in declarations if d.name == "adjust_objective")

    assert "weights" in adjust.parameters_json_schema["properties"]
    assert "scale_spec" in adjust.parameters_json_schema["properties"]


def test_both_backends_send_the_identical_brief_and_tools():
    from agentic_ga.agent.supervisor import (
        ClaudeSupervisor,
        GeminiSupervisor,
        TASK_BRIEF,
        gemini_tools,
    )
    from agentic_ga.agent.schemas import TOOLS

    claude = ClaudeSupervisor(client=SimpleNamespace())
    gemini = GeminiSupervisor(client=SimpleNamespace())
    assert claude.brief == gemini.brief == TASK_BRIEF
    assert [d.name for d in gemini_tools()[0].function_declarations] == [
        t["name"] for t in TOOLS
    ]


def test_both_backends_build_the_same_user_message(digest):
    port, d = digest
    from agentic_ga.agent.supervisor import ClaudeSupervisor, GeminiSupervisor

    state = port.get_state()
    claude = ClaudeSupervisor(client=SimpleNamespace())._user_message(
        d, None, "periodic", state
    )
    gemini = GeminiSupervisor(client=SimpleNamespace())._user_message(
        d, None, "periodic", state
    )
    assert claude == gemini


def test_a_gemini_tool_calling_turn_dispatches_and_reports_usage(digest):
    from agentic_ga.agent.supervisor import GeminiSupervisor

    port, d = digest
    client, calls = _fake_gemini(
        [
            [_part_text("looking"), _part_call("note", {"assessment": "fine"})],
            [_part_text("done")],
        ]
    )
    turn = GeminiSupervisor(client=client).run_turn(
        d, None, Dispatcher(port), "first_round", port.get_state()
    )

    assert turn.provider == "google"
    assert [c["tool"] for c in turn.tool_calls] == ["note"]
    assert turn.iterations == 2
    assert turn.tokens_out == 500

    assert turn.cache_read == 1600
    assert turn.tokens_in == 2 * (
        2600 - 800
    ), "cached tokens must not be double-counted"
    assert (
        turn.cache_creation == 0
    ), "Gemini caching is implicit; there is no write to report"


def test_gemini_sends_function_responses_back_on_the_next_call(digest):
    from agentic_ga.agent.supervisor import GeminiSupervisor

    port, d = digest
    client, calls = _fake_gemini(
        [
            [_part_call("inspect_population", {"order_by": "score", "limit": 3})],
            [_part_text("ok")],
        ]
    )

    dispatcher = Dispatcher(port)
    dispatcher.start_round(d)
    GeminiSupervisor(client=client).run_turn(
        d, None, dispatcher, "periodic", port.get_state()
    )

    contents = calls[1]["contents"]
    assert contents[-2].role == "model"
    response_part = contents[-1].parts[0]
    assert response_part.function_response.name == "inspect_population"
    assert "result" in response_part.function_response.response


def test_a_refused_gemini_tool_call_is_reported_as_an_error_payload(digest):
    from agentic_ga.agent.supervisor import GeminiSupervisor

    port, d = digest
    client, calls = _fake_gemini(
        [
            [
                _part_call(
                    "ask_expert", {"question": "q", "options": ["only one"], "why": "w"}
                )
            ],
            [_part_text("ok")],
        ]
    )
    GeminiSupervisor(client=client).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    payload = calls[1]["contents"][-1].parts[0].function_response.response
    assert "error" in payload, "the model has to see that the call was refused"


def test_gemini_disables_the_sdk_s_own_function_calling(digest):
    from agentic_ga.agent.supervisor import GeminiSupervisor

    port, d = digest
    client, calls = _fake_gemini([[_part_text("nothing to do")]])
    GeminiSupervisor(client=client).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert calls[0]["config"].automatic_function_calling.disable is True


def test_a_gemini_api_failure_is_recorded_not_raised(digest):
    from agentic_ga.agent.supervisor import GeminiSupervisor

    port, d = digest

    def boom(**kwargs):
        raise RuntimeError("RESOURCE_EXHAUSTED")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=boom))
    turn = GeminiSupervisor(client=client).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert turn.error and "RESOURCE_EXHAUSTED" in turn.error


def test_gemini_stop_campaign_ends_the_turn(digest):
    from agentic_ga.agent.supervisor import GeminiSupervisor

    port, d = digest
    client, _ = _fake_gemini(
        [[_part_call("stop_campaign", {"reason": "converged"})], [_part_text("x")]]
    )
    turn = GeminiSupervisor(client=client).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert turn.stop and turn.iterations == 1


def test_gemini_thinking_parts_do_not_leak_into_the_recorded_text(digest):
    from google.genai import types

    from agentic_ga.agent.supervisor import GeminiSupervisor

    port, d = digest
    thought = types.Part(text="internal deliberation", thought=True)
    client, _ = _fake_gemini([[thought, _part_text("visible answer")]], thoughts=140)
    turn = GeminiSupervisor(client=client).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert turn.text == "visible answer"
    assert turn.thinking_tokens == 140


def test_the_factory_routes_on_the_model_id():
    from agentic_ga.agent.supervisor import (
        ClaudeSupervisor,
        GeminiSupervisor,
        make_supervisor,
        provider_for,
    )

    assert isinstance(
        make_supervisor("claude-opus-5", client=SimpleNamespace()), ClaudeSupervisor
    )
    assert isinstance(
        make_supervisor("gemini-3.6-flash", client=SimpleNamespace()), GeminiSupervisor
    )
    assert provider_for("gemini-3.6-flash") == "google"
    assert provider_for("claude-sonnet-5") == "anthropic"


def test_an_unknown_model_id_is_an_error_not_a_silent_default():
    from agentic_ga.agent.supervisor import make_supervisor

    with pytest.raises(ValueError, match="unrecognised supervisor model"):
        make_supervisor("gpt-5-turbo", client=SimpleNamespace())


def test_the_runner_records_which_provider_actually_ran():
    import ast

    source = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "agentic_ga"
        / "experiments"
        / "run.py"
    ).read_text()
    ast.parse(source)
    assert (
        "supervisor_provider" in source
    ), "the manifest must name the provider that ran"
    assert "make_supervisor" in source


def _fake_openai(message_sequence, prompt=2600, cached=0, completion=250):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        message = message_sequence[min(len(calls) - 1, len(message_sequence) - 1)]
        usage = SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return client, calls


def _oa_message(content=None, tool_calls=()):
    return SimpleNamespace(content=content, tool_calls=list(tool_calls) or None)


def _oa_tool_call(name, arguments, identifier="call_1"):
    return SimpleNamespace(
        id=identifier, function=SimpleNamespace(name=name, arguments=arguments)
    )


def test_tools_convert_to_openai_function_shape():
    from agentic_ga.agent.supervisor import openai_tools
    from agentic_ga.agent.schemas import TOOLS

    converted = openai_tools()
    assert [t["function"]["name"] for t in converted] == [t["name"] for t in TOOLS]
    assert all(t["type"] == "function" for t in converted)

    assert converted[0]["function"]["parameters"] is TOOLS[0]["input_schema"]


def test_a_gateway_turn_dispatches_and_reports_usage(digest):
    from agentic_ga.agent.supervisor import OpenAICompatSupervisor

    port, d = digest
    client, calls = _fake_openai(
        [
            _oa_message("looking", [_oa_tool_call("note", '{"assessment": "fine"}')]),
            _oa_message("done"),
        ],
        cached=800,
    )
    turn = OpenAICompatSupervisor(model="gemini-3.6-flash", client=client).run_turn(
        d, None, Dispatcher(port), "first_round", port.get_state()
    )

    assert turn.provider == "openai_compat"
    assert [c["tool"] for c in turn.tool_calls] == ["note"]
    assert turn.iterations == 2
    assert turn.cache_read == 1600
    assert turn.tokens_in == 2 * (
        2600 - 800
    ), "cached tokens must not be double-counted"


def test_gateway_tool_results_are_sent_back_as_tool_messages(digest):
    from agentic_ga.agent.supervisor import OpenAICompatSupervisor

    port, d = digest
    client, calls = _fake_openai(
        [
            _oa_message(
                None, [_oa_tool_call("inspect_population", '{"order_by": "score"}')]
            ),
            _oa_message("ok"),
        ]
    )
    dispatcher = Dispatcher(port)
    dispatcher.start_round(d)
    OpenAICompatSupervisor(model="m", client=client).run_turn(
        d, None, dispatcher, "periodic", port.get_state()
    )

    messages = calls[1]["messages"]
    assert messages[0]["role"] == "system", "the brief goes in a system message here"
    assert messages[-2]["role"] == "assistant" and messages[-2]["tool_calls"]
    assert messages[-1]["role"] == "tool" and messages[-1]["tool_call_id"] == "call_1"
    assert "id|SMILES" in messages[-1]["content"]


def test_malformed_tool_arguments_are_a_failed_call_not_a_crash(digest):
    from agentic_ga.agent.supervisor import OpenAICompatSupervisor

    port, d = digest
    client, calls = _fake_openai(
        [
            _oa_message(None, [_oa_tool_call("note", '{"assessment": broken')]),
            _oa_message("ok"),
        ]
    )
    turn = OpenAICompatSupervisor(model="m", client=client).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )

    assert turn.tool_calls[0]["ok"] is False
    assert "could not parse" in turn.tool_calls[0]["result"]
    assert turn.error is None, "a bad tool call must not abort the campaign"


def test_a_gateway_failure_is_recorded_not_raised(digest):
    from agentic_ga.agent.supervisor import OpenAICompatSupervisor

    port, d = digest

    def boom(**kwargs):
        raise RuntimeError("502 Bad Gateway")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=boom))
    )
    turn = OpenAICompatSupervisor(model="m", client=client).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert turn.error and "502" in turn.error


def test_all_three_backends_send_the_identical_brief_and_user_message(digest):
    from agentic_ga.agent.supervisor import (
        ClaudeSupervisor,
        GeminiSupervisor,
        OpenAICompatSupervisor,
        TASK_BRIEF,
    )

    port, d = digest
    state = port.get_state()
    backends = [
        ClaudeSupervisor(client=SimpleNamespace()),
        GeminiSupervisor(client=SimpleNamespace()),
        OpenAICompatSupervisor(model="m", client=SimpleNamespace()),
    ]
    assert {b.brief for b in backends} == {TASK_BRIEF}
    assert len({b._user_message(d, None, "periodic", state) for b in backends}) == 1


def test_a_gateway_url_overrides_the_model_id_when_routing(monkeypatch):
    from agentic_ga.agent.supervisor import (
        GeminiSupervisor,
        OpenAICompatSupervisor,
        make_supervisor,
        provider_for,
    )

    monkeypatch.setenv("SUPERVISOR_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("SUPERVISOR_API_KEY", "sk-test")
    built = make_supervisor("gemini-3.6-flash")
    assert isinstance(built, OpenAICompatSupervisor)
    assert not isinstance(built, GeminiSupervisor)
    assert provider_for("gemini-3.6-flash") == "openai_compat"

    monkeypatch.delenv("SUPERVISOR_BASE_URL")
    assert isinstance(
        make_supervisor("gemini-3.6-flash", api_key="x"), GeminiSupervisor
    )


def test_a_gateway_with_no_model_uses_the_pinned_default(monkeypatch):
    from agentic_ga.agent.supervisor import (
        GATEWAY_MODEL,
        OpenAICompatSupervisor,
        make_supervisor,
    )

    monkeypatch.setenv("SUPERVISOR_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("SUPERVISOR_API_KEY", "sk-test")

    built = make_supervisor(None)
    assert isinstance(built, OpenAICompatSupervisor)
    assert built.model == GATEWAY_MODEL == "gemini-3.6-flash"

    override = make_supervisor("claude-opus-5")
    assert (
        override.model == "claude-opus-5"
    ), "an explicit id must still win over the default"


def test_litellm_env_vars_take_precedence_over_openai_ones(monkeypatch):
    from agentic_ga.agent.supervisor import resolve_proxy

    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-personal")
    monkeypatch.setenv("SUPERVISOR_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("SUPERVISOR_API_KEY", "sk-institutional")
    assert resolve_proxy() == ("https://gateway.example/v1", "sk-institutional")


def test_token_counting_refuses_rather_than_guessing_behind_a_gateway(monkeypatch):
    from agentic_ga.agent.supervisor import NoTokenCounter, count_digest_tokens

    monkeypatch.setenv("SUPERVISOR_BASE_URL", "https://gateway.example/v1")
    with pytest.raises(NoTokenCounter):
        count_digest_tokens("some digest text", model="gemini-3.6-flash")


def test_the_worker_uses_its_own_endpoint_variable(monkeypatch):
    from agentic_ga.ga.operators import make_operator
    from agentic_ga.agent.worker import ChatWorker, make_worker

    monkeypatch.setenv("WORKER_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("WORKER_MODEL", "llama3.1:8b")

    worker = make_worker()
    assert isinstance(worker, ChatWorker)
    assert worker.base_url == "http://localhost:11434/v1"
    assert worker.model == "llama3.1:8b"
    assert make_operator().base_url == "http://localhost:11434/v1"


def test_a_self_hosted_worker_needs_no_credential(monkeypatch):
    from agentic_ga.agent.worker import resolve_worker_endpoint

    monkeypatch.setenv("WORKER_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.delenv("WORKER_API_KEY", raising=False)
    url, key = resolve_worker_endpoint()
    assert url and key, "a placeholder credential must be supplied"


def test_the_supervisor_model_is_never_taken_from_the_environment(monkeypatch):
    from agentic_ga.agent.supervisor import GATEWAY_MODEL, make_supervisor

    monkeypatch.setenv("SUPERVISOR_BASE_URL", "https://litellm.example")
    monkeypatch.setenv("SUPERVISOR_API_KEY", "sk-test")
    monkeypatch.setenv("SUPERVISOR_MODEL", "some/other-model")

    assert (
        make_supervisor().model == GATEWAY_MODEL
    ), "the environment must not choose the model"


def test_a_slash_in_the_model_name_is_fine():
    from agentic_ga.agent.supervisor import OpenAICompatSupervisor

    built = OpenAICompatSupervisor(
        model="ivia/gemini-3.6-flash", client=SimpleNamespace()
    )
    assert built.model == "ivia/gemini-3.6-flash"


def test_reasoning_effort_reaches_the_request(digest):
    from agentic_ga.agent.supervisor import OpenAICompatSupervisor

    port, d = digest
    client, calls = _fake_openai([_oa_message("nothing to do")])
    OpenAICompatSupervisor(model="m", client=client, reasoning_effort="low").run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert calls[0]["reasoning_effort"] == "low"


def test_a_thinking_budget_is_mapped_not_silently_dropped():
    from agentic_ga.agent.supervisor import OpenAICompatSupervisor

    for budget, expected in ((1024, "low"), (4096, "medium"), (24000, "high")):
        built = OpenAICompatSupervisor(
            model="m", client=SimpleNamespace(), thinking_budget=budget
        )
        assert built.reasoning_effort == expected


def test_no_reasoning_effort_is_sent_when_none_is_asked_for(digest):
    from agentic_ga.agent.supervisor import OpenAICompatSupervisor

    port, d = digest
    client, calls = _fake_openai([_oa_message("nothing to do")])
    OpenAICompatSupervisor(model="m", client=client).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert "reasoning_effort" not in calls[0]


def test_narrated_tool_calls_are_recovered_including_python_literals():
    from agentic_ga.agent.supervisor import salvage_text_tool_calls

    text = (
        "I will look at the contribution breakdown.\n\n"
        '{"name": "inspect_population", "parameters": {"order_by": "score", '
        '"ascending": True, "limit": 100}}'
    )
    recovered = salvage_text_tool_calls(text)
    assert len(recovered) == 1
    name, arguments = recovered[0]
    assert name == "inspect_population"
    assert arguments["ascending"] is True and arguments["limit"] == 100


def test_salvage_accepts_the_arguments_spelling_too():
    from agentic_ga.agent.supervisor import salvage_text_tool_calls

    recovered = salvage_text_tool_calls(
        '{"name": "note", "arguments": {"assessment": "ok"}}'
    )
    assert recovered == [("note", {"assessment": "ok"})]


def test_salvage_finds_nothing_in_ordinary_prose():
    from agentic_ga.agent.supervisor import salvage_text_tool_calls

    assert salvage_text_tool_calls("The population looks converged; I will wait.") == []
    assert salvage_text_tool_calls("") == []


def test_salvage_is_off_by_default(digest):
    from agentic_ga.agent.supervisor import OpenAICompatSupervisor

    port, d = digest
    narration = '{"name": "note", "parameters": {"assessment": "converged"}}'
    client, _ = _fake_openai([_oa_message(narration)])
    turn = OpenAICompatSupervisor(model="m", client=client).run_turn(
        d, None, Dispatcher(port), "periodic", port.get_state()
    )
    assert turn.tool_calls == []
    assert turn.salvaged_tool_calls == 0


def _memory_turn(supervisor, calls, round_index=0, trigger="periodic"):
    turn = SupervisorTurn(round=round_index, trigger=trigger, tool_calls=list(calls))
    return supervisor.remember(turn)


def test_the_supervisor_is_reminded_of_what_it_already_did(digest):
    port, d = digest
    supervisor = ClaudeSupervisor(client=SimpleNamespace())

    _memory_turn(
        supervisor,
        [
            {
                "tool": "note",
                "input": {
                    "assessment": "BDE supplies most of the score",
                    "plan": "reweight if Prob RB stays flat",
                },
                "ok": True,
                "result": "recorded",
            },
            {
                "tool": "add_constraint",
                "input": {
                    "pattern": "[CX4]([OX2H])([OX2H])",
                    "weight": "-40%",
                    "unwanted": True,
                    "rationale": "gem-diols are unstable",
                },
                "ok": True,
                "result": "constraint applied to unwanted list; matches 9 of 30",
            },
        ],
        round_index=3,
        trigger="worker_flag_rate=40%",
    )

    message = supervisor._user_message(d, None, "periodic", port.get_state())
    assert "WHAT YOU HAVE ALREADY DONE THIS CAMPAIGN" in message
    assert "R3 [worker_flag_rate=40%]" in message
    assert "BDE supplies most of the score" in message
    assert "reweight if Prob RB stays flat" in message
    assert "[CX4]([OX2H])([OX2H])" in message

    assert message.index("ALREADY DONE") < message.index("POPULATION DIGEST")


def test_an_expert_answer_survives_into_the_memory(digest):
    port, d = digest
    supervisor = ClaudeSupervisor(client=SimpleNamespace())
    _memory_turn(
        supervisor,
        [
            {
                "tool": "ask_expert",
                "input": {
                    "question": "Should the gem-diol motif be penalised?",
                    "options": ["Penalise it", "Keep it"],
                    "why": "recurring",
                },
                "ok": True,
                "escalated": True,
                "result": "chemist's answer: Penalise it\nreasoning: hydrolytically unstable",
            },
        ],
        round_index=6,
    )

    message = supervisor._user_message(d, None, "periodic", port.get_state())
    assert "Should the gem-diol motif be penalised?" in message
    assert "Penalise it" in message


def test_a_turn_that_took_no_action_is_still_remembered(digest):
    port, d = digest
    supervisor = ClaudeSupervisor(client=SimpleNamespace())
    _memory_turn(supervisor, [], round_index=2)
    assert "looked, took no action" in supervisor._user_message(
        d, None, "periodic", port.get_state()
    )


def test_a_refused_tool_call_is_remembered_as_refused(digest):
    port, d = digest
    supervisor = ClaudeSupervisor(client=SimpleNamespace())
    _memory_turn(
        supervisor,
        [
            {
                "tool": "adjust_objective",
                "input": {"weights": {"BDE": 3.0}, "rationale": "r"},
                "ok": False,
                "result": "adjust_objective is not available in this campaign",
            },
        ],
        round_index=1,
    )
    assert "REFUSED" in supervisor._user_message(d, None, "periodic", port.get_state())


def test_the_memory_is_bounded_and_says_what_it_dropped(digest):
    port, d = digest
    supervisor = ClaudeSupervisor(client=SimpleNamespace())
    for index in range(12):
        _memory_turn(
            supervisor,
            [
                {
                    "tool": "note",
                    "input": {"assessment": f"round {index} assessment"},
                    "ok": True,
                    "result": "recorded",
                }
            ],
            round_index=index,
        )

    message = supervisor._user_message(d, None, "periodic", port.get_state())
    from agentic_ga.agent.supervisor import HISTORY_TURNS

    assert "earlier turns omitted" in message
    assert "round 0 assessment" not in message
    assert f"round {11} assessment" in message
    assert sum(line.startswith("R") for line in message.splitlines()) >= HISTORY_TURNS


def test_long_fields_are_clipped_so_one_turn_cannot_dominate_the_memory(digest):
    port, d = digest
    supervisor = ClaudeSupervisor(client=SimpleNamespace())
    _memory_turn(
        supervisor,
        [
            {
                "tool": "note",
                "input": {"assessment": "x" * 5000},
                "ok": True,
                "result": "recorded",
            }
        ],
    )
    message = supervisor._user_message(d, None, "periodic", port.get_state())
    assert "x" * 5000 not in message
    assert "…" in message


def test_history_can_be_switched_off_for_the_ablation(digest):
    port, d = digest
    supervisor = ClaudeSupervisor(client=SimpleNamespace(), history_turns=0)
    _memory_turn(
        supervisor,
        [
            {
                "tool": "note",
                "input": {"assessment": "remember me"},
                "ok": True,
                "result": "recorded",
            }
        ],
    )
    message = supervisor._user_message(d, None, "periodic", port.get_state())
    assert "WHAT YOU HAVE ALREADY DONE" not in message
    assert "remember me" not in message


def test_the_first_turn_carries_no_memory_block(digest):
    port, d = digest
    message = ClaudeSupervisor(client=SimpleNamespace())._user_message(
        d, None, "first_round", port.get_state()
    )
    assert "WHAT YOU HAVE ALREADY DONE" not in message


def test_a_failed_call_is_remembered_rather_than_vanishing(digest):
    port, d = digest

    def boom(**kwargs):
        raise RuntimeError("529 overloaded")

    supervisor = ClaudeSupervisor(
        client=SimpleNamespace(messages=SimpleNamespace(create=boom))
    )
    dispatcher = Dispatcher(port)
    dispatcher.start_round(d)
    turn = supervisor.run_turn(d, None, dispatcher, "periodic", port.get_state())
    assert turn.error
    assert "the call failed" in supervisor._user_message(
        d, None, "periodic", port.get_state()
    )


def test_all_three_backends_build_the_same_user_message_with_memory(digest):
    from agentic_ga.agent.supervisor import (
        ClaudeSupervisor,
        GeminiSupervisor,
        OpenAICompatSupervisor,
    )

    port, d = digest
    state = port.get_state()
    backends = [
        ClaudeSupervisor(client=SimpleNamespace()),
        GeminiSupervisor(client=SimpleNamespace()),
        OpenAICompatSupervisor(model="ivia/x", client=SimpleNamespace()),
    ]
    for backend in backends:
        _memory_turn(
            backend,
            [
                {
                    "tool": "note",
                    "input": {"assessment": "same everywhere"},
                    "ok": True,
                    "result": "recorded",
                }
            ],
            round_index=2,
        )
    assert len({b._user_message(d, None, "periodic", state) for b in backends}) == 1


def test_stale_population_rows_are_not_carried_forward(digest):
    port, d = digest
    supervisor = ClaudeSupervisor(client=SimpleNamespace())
    _memory_turn(
        supervisor,
        [
            {
                "tool": "inspect_population",
                "input": {"order_by": "d_BDE", "limit": 10},
                "ok": True,
                "result": "--- id|SMILES|Score|PRB\n1|Oc1ccc(O)c(O)c1|0.938|1.00",
            }
        ],
        round_index=1,
    )

    message = supervisor._user_message(d, None, "periodic", port.get_state())
    assert "inspect_population" in message and "d_BDE" in message
    assert "Oc1ccc(O)c(O)c1|0.938" not in message


def test_the_whole_campaigns_memory_stays_within_its_size_budget(digest):
    port, d = digest
    supervisor = ClaudeSupervisor(client=SimpleNamespace())
    for index in range(12):
        _memory_turn(
            supervisor,
            [
                {
                    "tool": "note",
                    "input": {
                        "assessment": "the contribution breakdown is lopsided again",
                        "plan": "reweight next round if it has not moved",
                    },
                    "ok": True,
                    "result": "recorded",
                },
                {
                    "tool": "adjust_objective",
                    "input": {"weights": {"Prob RB": 2.0}, "rationale": "flat"},
                    "ok": True,
                    "result": "objective updated; population re-scored at no budget cost. weights "
                    "now BDE=1, IP=1, LogKow=1, Prob RB=2, SAScore=1",
                },
            ],
            round_index=index,
        )

    block = supervisor._user_message(d, None, "periodic", port.get_state()).split(
        "POPULATION DIGEST"
    )[0]
    assert len(block) < 3000, len(block)


def _scaled_config(**overrides):
    config = {
        "score_mode": "scaled",
        "require_phenol": True,
        "manual_scoring_components": [
            {"prop": "Prob RB", "goal": "maximize", "weight": 1.0},
            {"prop": "SAScore", "goal": "maximize", "weight": 1.0},
            {"prop": "LogKow", "goal": "maximize", "weight": 1.0},
            {"prop": "BDE", "goal": "maximize", "weight": 1.0},
        ],
        "scale_spec": {
            "Prob RB": {"kind": "ramp_up", "low": 0.2, "high": 0.8},
            "SAScore": {"kind": "ramp_down", "low": 3.0, "high": 6.0},
            "LogKow": {"kind": "ramp_down", "low": 3.0, "high": 4.5},
            "BDE": {"kind": "gaussian", "target": 80.0, "sigma": 8.0},
        },
    }
    config.update(overrides)
    return config


def test_the_operator_is_told_the_direction_of_the_raw_property_not_the_scaled_goal():
    from agentic_ga.ga.operators import _describe_objective

    text = _describe_objective(_scaled_config())
    assert "SAScore: lower is better" in text
    assert "LogKow: lower is better" in text
    assert "Prob RB: higher is better" in text
    assert "BDE: target 80" in text
    assert "maximize" not in text


def test_a_free_text_score_description_is_appended_not_replaced():
    from agentic_ga.ga.operators import _describe_objective

    text = _describe_objective(
        _scaled_config(score_description="Avoid aromatic amines.")
    )
    assert "Built-in scorer" in text and "Avoid aromatic amines." in text


def test_an_unscaled_scorer_still_reports_its_goals():
    from agentic_ga.ga.operators import _describe_objective

    text = _describe_objective(
        {
            "manual_scoring_components": [
                {"prop": "BDE", "goal": "minimize", "weight": 2.0}
            ]
        }
    )
    assert "BDE: minimize it, weight 2.0" in text


def test_the_supervisors_instruction_reaches_the_operator_prompt():
    from agentic_ga.ga.operators import crossover_prompt, mutation_prompt

    config = _scaled_config()
    assert "drop the second hydroxyl" in mutation_prompt(
        "Oc1ccccc1", "drop the second hydroxyl", 3, config
    )
    assert "keep the tert-butyl" in crossover_prompt(
        "Oc1ccccc1", "Oc1ccc(O)cc1", "keep the tert-butyl", 3, config
    )


def test_wanted_and_unwanted_substructures_reach_the_operator_prompt():
    from agentic_ga.ga.operators import mutation_prompt

    config = _scaled_config(
        unwanted_substructures=[{"pattern": "[OX2][OX2]"}],
        wanted_substructures=[{"pattern": "c1ccccc1O"}],
    )
    prompt = mutation_prompt("Oc1ccccc1", "", 3, config)
    assert "AVOID these substructures" in prompt and "[OX2][OX2]" in prompt
    assert "PREFER these substructures" in prompt and "c1ccccc1O" in prompt


class _RecordingOperator:

    def __init__(self, produce=True):
        self.crossover_calls = []
        self.mutate_calls = []
        self.scores_seen = []
        self.produce = produce
        self._n = 0

    def crossover(
        self,
        smiles1,
        smiles2,
        instruction="",
        n=5,
        config=None,
        score1=None,
        score2=None,
    ):
        self.crossover_calls.append((smiles1, smiles2, n))
        self.scores_seen.append((score1, score2))
        if not self.produce:
            return []
        out = []
        for _ in range(n):
            self._n += 1
            out.append("C" * (self._n % 20 + 1) + "O")
        return out

    def mutate(self, smiles, instruction="", n=5, config=None):
        self.mutate_calls.append((smiles, n))
        return []


def _pool(size=140):
    return [f"Oc1ccccc1{'C' * (i % 5)}" for i in range(size)]


def test_b1_issues_exactly_ceil_offspring_over_batch_size_calls_per_generation():
    from agentic_ga.ga.operators import make_llm_offspring_gen

    operator = _RecordingOperator()
    generate = make_llm_offspring_gen(operator, {}, batch_size=5)
    generate(_pool(), 70, random.Random(0))

    assert len(operator.crossover_calls) == 14
    assert generate.stats["batches"] == 14
    assert generate.stats["generations"] == 1
    assert all(n == 5 for _, _, n in operator.crossover_calls)


def test_b1_always_crosses_two_parents_and_never_mutates():
    from agentic_ga.ga.operators import make_llm_offspring_gen

    operator = _RecordingOperator()
    generate = make_llm_offspring_gen(operator, {}, batch_size=5)
    generate(_pool(), 70, random.Random(1))

    assert operator.mutate_calls == []
    pool = set(_pool())
    for a, b, _ in operator.crossover_calls:
        assert a in pool and b in pool


def test_b1_backfills_a_shortfall_with_graph_ga_crossover():
    from agentic_ga.ga.operators import make_llm_offspring_gen

    operator = _RecordingOperator(produce=False)
    generate = make_llm_offspring_gen(operator, {}, batch_size=5)
    offspring = generate(_pool(), 70, random.Random(2))

    assert generate.stats["empty_batches"] == 14
    assert generate.stats["llm_offspring"] == 0
    assert generate.stats["graph_ga_offspring"] > 0
    assert len(offspring) == generate.stats["graph_ga_offspring"]


def test_b1_applies_the_graph_ga_mutation_at_the_molleo_rate():
    from agentic_ga.ga.operators import MOLLEO_MUTATION_RATE, make_llm_offspring_gen

    assert MOLLEO_MUTATION_RATE == 0.067

    operator = _RecordingOperator()
    generate = make_llm_offspring_gen(operator, {}, batch_size=5)
    generate(_pool(), 700, random.Random(4))

    assert generate.stats["graph_ga_mutations"] > 0
    assert generate.stats["graph_ga_mutations"] < 0.25 * 700

    off = make_llm_offspring_gen(
        _RecordingOperator(), {}, batch_size=5, mutation_rate=0.0
    )
    off(_pool(), 700, random.Random(4))
    assert off.stats["graph_ga_mutations"] == 0


def test_b1_records_what_the_llm_actually_contributed():
    from agentic_ga.ga.operators import make_llm_offspring_gen

    operator = _RecordingOperator()
    generate = make_llm_offspring_gen(operator, {}, batch_size=5)
    generate(_pool(), 70, random.Random(3))

    assert generate.stats["llm_offspring"] > 0
    assert generate.stats["batch_size"] == 5
    assert generate.stats["mutation_rate"] == 0.067
    assert generate.stats["graph_ga_fallback"] is True


def test_the_crossover_prompt_carries_both_parents_fitness():
    from agentic_ga.ga.operators import crossover_prompt

    prompt = crossover_prompt(
        "Oc1ccccc1", "Oc1ccc(O)cc1", "", 3, _scaled_config(), score1=0.812, score2=0.4
    )
    assert "0.812" in prompt and "0.400" in prompt
    assert "Favour the features of the stronger parent" in prompt

    unknown = crossover_prompt("Oc1ccccc1", "Oc1ccc(O)cc1", "", 3, _scaled_config())
    assert "(score " not in unknown
    assert "The scores above" not in unknown
    assert "PARENT 1: Oc1ccccc1" in unknown

    partial = crossover_prompt(
        "Oc1ccccc1", "Oc1ccc(O)cc1", "", 3, _scaled_config(), score1=0.7
    )
    assert "0.700" in partial and "The scores above" in partial
    assert "PARENT 2: Oc1ccc(O)cc1\n" in partial


def test_the_offspring_generator_looks_up_both_parents_scores():
    from agentic_ga.ga.operators import make_llm_offspring_gen

    table = {s: 0.5 for s in _pool()}
    operator = _RecordingOperator()
    generate = make_llm_offspring_gen(operator, {}, batch_size=5, score_of=table.get)
    generate(_pool(), 70, random.Random(11))

    assert operator.scores_seen and all(s == (0.5, 0.5) for s in operator.scores_seen)


def test_every_arm_gets_the_parent_scores_not_only_b1():
    import inspect

    from agentic_ga.ga.inproc import InProcessGA

    source = inspect.getsource(InProcessGA.crossover_llm)
    assert "live_score(smiles1)" in source and "live_score(smiles2)" in source


def test_b1_parent_draws_are_reproducible_across_runs_with_the_same_seed():
    from agentic_ga.ga.operators import make_llm_offspring_gen

    parents = []
    for _ in range(2):
        operator = _RecordingOperator()
        make_llm_offspring_gen(operator, {}, batch_size=5)(
            _pool(), 70, random.Random(7)
        )
        parents.append([(a, b) for a, b, _ in operator.crossover_calls])
    assert parents[0] == parents[1]


def test_turning_the_diversity_requirement_on_adds_it_to_both_operators_cleanly():
    from agentic_ga.ga.operators import crossover_prompt, mutation_prompt

    cross = crossover_prompt(
        "Oc1ccccc1", "Oc1ccc(O)cc1", "", 5, _scaled_config(), 0.8, 0.4, diversity=True
    )
    mut = mutation_prompt("Oc1ccccc1", "", 5, _scaled_config(), diversity=True)
    assert "STRUCTURALLY DIVERSE" in cross and "STRUCTURALLY DIVERSE" in mut

    off = crossover_prompt(
        "Oc1ccccc1", "Oc1ccc(O)cc1", "", 5, _scaled_config(), 0.8, 0.4
    )
    assert "CRITICAL REQUIREMENTS:\n    - Molecules must be" in off
    assert "CRITICAL REQUIREMENTS:\n    - Make the set" in cross


_ENDORSED_PAYLOAD = {
    "flagged": [{"id": 1, "reason": "gem-diol", "action": "drop", "motif": "gem-diol"}],
    "endorsed": [
        {"id": 2, "reason": "hindered monophenol, clean oxidation"},
        {"id": 3, "reason": "good BDE with no quinone path"},
    ],
    "summary": "mixed",
    "concern": None,
}


def test_endorsements_never_reach_the_flag_rate():
    report = _coerce(_ENDORSED_PAYLOAD, n_sampled=35)
    assert len(report.flagged) == 1 and len(report.endorsed) == 2
    assert report.flag_rate == pytest.approx(1 / 35)
    assert report.endorsement_rate == pytest.approx(2 / 35)


def test_the_endorsement_rate_triggers_nothing():
    from agentic_ga.agent.loop import CampaignConfig, TriggerState, evaluate_triggers

    class _Report:
        flag_rate = 0.0
        endorsement_rate = 1.0

        def motifs(self):
            return []

    class _Digest:
        class stats:
            entropy = 5.0
            best = 1.0
            n_clusters = 90
            cluster_entropy = 6.2
            cluster_evenness = 0.92
            largest_cluster_share = 0.05

        history = []

    fired = evaluate_triggers(
        1,
        _Digest(),
        _Report(),
        {"unique_evals": 0, "max_unique_evals": 1000},
        TriggerState(),
        CampaignConfig(),
    )
    assert not any("endors" in f for f in fired)
    assert not any("worker_flag_rate" in f for f in fired)


def test_an_endorsed_molecule_can_never_be_dropped_by_the_worker_only_arm():
    report = _coerce(_ENDORSED_PAYLOAD, n_sampled=35)
    assert all(item.get("action") != "drop" for item in report.endorsed)
    ids = {item["id"] for item in report.endorsed}
    assert not ids & {f["id"] for f in report.flagged}


def test_endorsements_are_capped_and_hallucinated_ids_dropped():
    from agentic_ga.agent.worker import MAX_ENDORSEMENTS

    payload = {
        "flagged": [],
        "endorsed": [{"id": i, "reason": "x"} for i in range(1, 12)]
        + [{"id": 999, "reason": "invented"}],
    }
    report = _coerce(payload, n_sampled=35)
    assert len(report.endorsed) == MAX_ENDORSEMENTS == 3
    assert all(1 <= item["id"] <= 35 for item in report.endorsed)


def test_an_endorsed_motif_is_not_counted_as_a_recurring_liability():
    payload = {
        "flagged": [{"id": 1, "reason": "r", "action": "drop", "motif": "gem-diol"}],
        "endorsed": [{"id": 2, "reason": "r", "motif": "hindered phenol"}],
    }
    report = _coerce(payload, n_sampled=35)
    assert report.motifs() == ["gem-diol"]


def test_the_supervisor_sees_endorsements_under_their_own_heading(digest):
    from agentic_ga.agent.supervisor import ClaudeSupervisor

    port, d = digest
    report = _coerce(_ENDORSED_PAYLOAD, n_sampled=35)
    message = ClaudeSupervisor(client=SimpleNamespace())._user_message(
        d, report, "periodic", port.get_state()
    )
    assert "WORTH PURSUING" in message
    flagged_block = message.split("WORTH PURSUING")[0]
    assert "flagged 1 of 35" in flagged_block
    assert "hindered monophenol" not in flagged_block
