import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agentic_ga.agent.digest import DigestBuilder
from agentic_ga.agent.supervisor import list_models, make_supervisor
from agentic_ga.agent.dispatch import Dispatcher

MODEL = "ivia/gemini-3.6-flash"
KEY = "sk-test-key"

PROMPT_TOKENS = 2600
CACHED_TOKENS = 900
COMPLETION_TOKENS = 180


def _make_handler(received):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, payload, code=200):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.endswith("/models"):
                self._send(
                    {"object": "list", "data": [{"id": MODEL, "object": "model"}]}
                )
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            received.append(
                {
                    "path": self.path,
                    "body": json.loads(self.rfile.read(length)),
                    "auth": self.headers.get("Authorization", ""),
                }
            )

            if len(received) == 1:

                message = {
                    "role": "assistant",
                    "content": "Checking whether BDE is carrying the whole score.",
                    "tool_calls": [
                        {
                            "id": "call_a",
                            "type": "function",
                            "function": {
                                "name": "inspect_population",
                                "arguments": json.dumps(
                                    {"order_by": "d_BDE", "limit": 3}
                                ),
                            },
                        },
                        {
                            "id": "call_b",
                            "type": "function",
                            "function": {
                                "name": "adjust_objective",
                                "arguments": json.dumps(
                                    {
                                        "weights": {"Prob RB": 1.5},
                                        "rationale": "biodegradability contributes least",
                                    }
                                ),
                            },
                        },
                    ],
                }
            else:
                message = {
                    "role": "assistant",
                    "content": "Reweighted.",
                    "tool_calls": None,
                }

            self._send(
                {
                    "id": "chatcmpl-x",
                    "object": "chat.completion",
                    "model": MODEL,
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": "stop"}
                    ],
                    "usage": {
                        "prompt_tokens": PROMPT_TOKENS,
                        "completion_tokens": COMPLETION_TOKENS,
                        "prompt_tokens_details": {"cached_tokens": CACHED_TOKENS},
                    },
                }
            )

    return Handler


@pytest.fixture
def gateway():
    received = []
    server = HTTPServer(("127.0.0.1", 0), _make_handler(received))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", received
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def turn_over_http(gateway, port_factory):
    base_url, received = gateway
    port = port_factory()
    port.advance_ga(3)
    digest = DigestBuilder().build(
        port.get_population(), port.get_state(), port.get_scoring_config()
    )

    supervisor = make_supervisor(MODEL, base_url=base_url, api_key=KEY)
    dispatcher = Dispatcher(port)
    dispatcher.start_round(digest)
    turn = supervisor.run_turn(
        digest, None, dispatcher, "first_round", port.get_state()
    )
    return turn, received, port


def test_model_listing_works_against_a_gateway(gateway):
    base_url, _ = gateway
    assert list_models("proxy", base_url=base_url, api_key=KEY) == [MODEL]


def test_the_key_travels_as_a_bearer_token(turn_over_http):
    _, received, _ = turn_over_http
    assert received[0]["auth"] == f"Bearer {KEY}"
    assert received[0]["path"] == "/v1/chat/completions"


def test_a_namespaced_model_name_survives_verbatim(turn_over_http):
    _, received, _ = turn_over_http
    assert received[0]["body"]["model"] == MODEL


def test_all_eight_tools_serialise_with_their_free_form_maps_intact(turn_over_http):
    _, received, _ = turn_over_http
    tools = received[0]["body"]["tools"]
    assert len(tools) == 8
    adjust = next(t for t in tools if t["function"]["name"] == "adjust_objective")
    properties = adjust["function"]["parameters"]["properties"]
    assert "weights" in properties and "scale_spec" in properties


def test_the_brief_goes_in_a_system_message_and_the_digest_in_a_user_message(
    turn_over_http,
):
    _, received, _ = turn_over_http
    messages = received[0]["body"]["messages"]
    assert messages[0]["role"] == "system"
    assert "phenol requirement is fixed" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "POPULATION DIGEST" in messages[1]["content"]


def test_each_tool_call_gets_its_own_tool_message_back(turn_over_http):
    _, received, _ = turn_over_http
    messages = received[1]["body"]["messages"]
    assert messages[-3]["role"] == "assistant"
    assert len(messages[-3]["tool_calls"]) == 2

    tool_messages = [m for m in messages if m["role"] == "tool"]
    assert {m["tool_call_id"] for m in tool_messages} == {"call_a", "call_b"}
    drill_down = next(m for m in tool_messages if m["tool_call_id"] == "call_a")
    assert (
        "id|SMILES" in drill_down["content"]
    ), "the drill-down result must reach the model"


def test_usage_is_parsed_and_cached_tokens_are_not_double_counted(turn_over_http):
    turn, _, _ = turn_over_http
    assert turn.iterations == 2
    assert turn.tokens_in == 2 * (PROMPT_TOKENS - CACHED_TOKENS)
    assert turn.cache_read == 2 * CACHED_TOKENS
    assert turn.tokens_out == 2 * COMPLETION_TOKENS


def test_the_tool_call_actually_changes_the_objective(turn_over_http):
    turn, _, port = turn_over_http
    assert turn.error is None
    assert [c["tool"] for c in turn.tool_calls] == [
        "inspect_population",
        "adjust_objective",
    ]
    assert all(c["ok"] for c in turn.tool_calls)

    weights = {
        c["prop"]: c["weight"]
        for c in port.get_scoring_config()["manual_scoring_components"]
    }
    assert weights["Prob RB"] == 1.5
