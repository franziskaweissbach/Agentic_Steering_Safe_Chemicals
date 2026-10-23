"Make one live request to each configured model tier."

import argparse
import json
import os
import pathlib
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from agentic_ga.ga.inproc import InProcessGA, default_config  # noqa: E402
from agentic_ga.agent.digest import DigestBuilder  # noqa: E402
from agentic_ga.experiments import start_population  # noqa: E402
from agentic_ga.experiments.run import DEFAULT_CACHE, load_alert_config  # noqa: E402
from agentic_ga.agent.dispatch import Dispatcher  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--supervisor-model", default=None)
    parser.add_argument("--worker-model", default=None)
    parser.add_argument(
        "--supervisor-base-url",
        default=None,
        help="gateway for the supervisor; overrides SUPERVISOR_BASE_URL",
    )
    parser.add_argument(
        "--worker-base-url",
        default=None,
        help="endpoint for the worker; overrides WORKER_BASE_URL",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["low", "medium", "high"],
        help="reasoning tokens are billed as output; this bounds them",
    )
    parser.add_argument("--skip-supervisor", action="store_true")
    parser.add_argument("--skip-worker", action="store_true")
    args = parser.parse_args()

    from agentic_ga.oracle.properties import set_property_provider
    from agentic_ga.oracle.cache import PropertyCache

    cache = PropertyCache(str(DEFAULT_CACHE))
    set_property_provider(cache.provider)

    print("building a digest from an archived population")
    port = InProcessGA(
        start_population.load(args.seed),
        seed=args.seed,
        config=default_config(alerts=load_alert_config()),
        population_size=120,
        offspring_size=70,
        max_unique_evals=2000,
        patience=None,
        property_provider=cache.provider,
    )
    port.advance_ga(args.generations)
    digest = DigestBuilder().build(
        port.get_population(), port.get_state(), port.get_scoring_config()
    )
    text = digest.render()
    report = digest.size_report()
    print(json.dumps(report, indent=1))

    from agentic_ga.agent.supervisor import (
        GATEWAY_MODEL,
        MODEL,
        provider_for,
        resolve_proxy,
    )

    gateway, gateway_key = resolve_proxy(args.supervisor_base_url)

    model = args.supervisor_model or (GATEWAY_MODEL if gateway else MODEL)
    provider = provider_for(model, args.supervisor_base_url)

    if gateway:
        key_var = "SUPERVISOR_API_KEY"
        has_key = bool(gateway_key)
        print(f"\nrouting through the gateway at {gateway}")
        if args.supervisor_model is None:
            print(f"  no --supervisor-model given: using the pinned default {model}")
    else:
        key_var = "GEMINI_API_KEY" if provider == "google" else "ANTHROPIC_API_KEY"
        has_key = bool(
            os.environ.get(key_var)
            or (provider == "google" and os.environ.get("GOOGLE_API_KEY"))
        )

    if has_key and not gateway:
        from agentic_ga.agent.supervisor import (
            count_digest_tokens,
            static_prefix_tokens,
        )

        digest_tokens = count_digest_tokens(text, model=model)
        prefix_tokens = static_prefix_tokens(model=model)
        print(f"\nEXACT TOKEN COUNTS ({model}, provider {provider})")
        print(
            f"  digest              {digest_tokens:6d} tokens "
            f"({report['chars_total'] / digest_tokens:.2f} chars/token)"
        )
        print(
            f"  static prefix       {prefix_tokens:6d} tokens (system + tool schemas)"
        )
        if provider == "anthropic":
            for name, minimum in (
                ("Opus 5", 512),
                ("Sonnet 5", 1024),
                ("Haiku 4.5", 4096),
            ):
                verdict = (
                    "cacheable" if prefix_tokens >= minimum else "TOO SHORT to cache"
                )
                print(f"    {name:10} min cacheable prefix {minimum:5d} -> {verdict}")
        else:
            print(
                "    Gemini caches implicitly: there is no prefix to mark and no minimum to "
                "clear. Read the exact value from cache_read below."
            )
    elif gateway:
        print(
            "\nan OpenAI-compatible gateway has no token-counting endpoint; the exact "
            "values come from usage.prompt_tokens on the completed call below"
        )
    else:
        print(f"\n{key_var} not set: skipping exact token counts for {model}")

    worker_report = None
    if not args.skip_worker:
        try:
            from agentic_ga.agent.worker import make_worker

            worker = make_worker(args.worker_model, base_url=args.worker_base_url)
            print(f"\ncalling the worker ({worker.model})")
            worker_report = worker.triage(digest)
            print(f"  model      {worker_report.model}")
            print(
                f"  tokens     {worker_report.tokens_in} in / {worker_report.tokens_out} out"
            )
            print(
                f"  flag rate  {worker_report.flag_rate:.0%} "
                f"({len(worker_report.flagged)}/{worker_report.n_sampled})"
            )
            print(f"  summary    {worker_report.summary}")
            for flag in worker_report.flagged[:5]:
                print(f"    #{flag['id']} [{flag.get('action')}] {flag.get('reason')}")
            print("  cost       set by whoever runs that endpoint")
        except Exception as exc:
            print(f"  worker unavailable: {exc.__class__.__name__}: {exc}")

    if not args.skip_supervisor and has_key:
        from agentic_ga.agent.supervisor import make_supervisor

        print(f"\ncalling the supervisor ({model})")
        supervisor = make_supervisor(
            model,
            base_url=args.supervisor_base_url,
            **(
                {"reasoning_effort": args.reasoning_effort}
                if args.reasoning_effort
                else {}
            ),
        )
        dispatcher = Dispatcher(port)
        dispatcher.start_round(digest)
        turn = supervisor.run_turn(
            digest,
            worker_report,
            dispatcher,
            trigger="first_round",
            state=port.get_state(),
        )
        print(f"  model        {turn.model} ({turn.provider})")
        print(f"  iterations   {turn.iterations}")
        print(
            f"  tokens       {turn.tokens_in} in / {turn.tokens_out} out  "
            f"cache: {turn.cache_creation} written / {turn.cache_read} read"
            + (f"  thinking: {turn.thinking_tokens}" if turn.thinking_tokens else "")
        )
        if turn.pricing_known:
            print(f"  cost         ${turn.cost_usd():.5f} this turn")
        else:
            print(
                f"  cost         unknown; no published rate is recorded for {turn.model}. "
                f"Add it to PRICING in agentic_ga/agent/supervisor.py first."
            )
        print(f"  tools        {[c['tool'] for c in turn.tool_calls]}")
        if turn.error:
            print(f"  ERROR        {turn.error}")
        if turn.text:
            print(f"\n  --- supervisor said ---\n{turn.text[:2000]}")
        for call in turn.tool_calls:
            print(f"\n  --- {call['tool']} {json.dumps(call['input'])[:400]}")
            print(f"      -> {str(call['result'])[:400]}")
    elif not args.skip_supervisor:
        print(f"\n{key_var} not set: skipping the supervisor call")

    print("\n(neither tier saw the evaluation; agentic_ga.eval is not imported here)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
