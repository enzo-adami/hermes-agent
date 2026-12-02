"""A fallback's 429 benches the route that 429'd, not a primary that shares its provider name (#141025).

Two OpenAI-compatible servers are both ``provider: custom``. The primary fails (5xx), the
fallback on the other ``base_url`` answers 429: that throttle says nothing about the primary, so
the next turn must go back to it instead of staying pinned to the rate-limited fallback.
"""

from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import MagicMock, patch

import pytest

from agent.error_classifier import FailoverReason
from run_agent import AIAgent


@pytest.fixture(scope="module")
def endpoints():
    """Two reachable routes, primary first: a loopback fallback must be listening to be activated."""
    with ExitStack() as stack:
        urls = []
        for _ in range(2):
            server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler))
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            stack.callback(thread.join)
            stack.callback(server.shutdown)
            urls.append(f"http://127.0.0.1:{server.server_port}/v1")
        yield urls


def _agent(fallback, primary_url):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.context_compressor.get_model_context_length", return_value=200_000),
    ):
        agent = AIAgent(
            api_key="sk-test-primary", provider="custom", base_url=primary_url, model="primary-model",
            quiet_mode=True, skip_context_files=True, skip_memory=True, fallback_model=fallback,
        )
    agent.client = MagicMock()
    return agent


def _fallback_client(base_url):
    client = MagicMock()
    client.api_key, client.base_url = "sk-test-fallback", base_url
    return client


@pytest.mark.parametrize(("fb_model", "fb_endpoint"), [
    ("fallback-model", 1),   # same provider name, other endpoint
    ("fallback-model", 0),   # same provider and endpoint, other model
    ("primary-model", 1),    # same provider and model name, other endpoint
])
def test_fallback_429_does_not_bench_a_primary_sharing_its_provider_name(fb_model, fb_endpoint, endpoints):
    primary_url, fb_url = endpoints[0], endpoints[fb_endpoint]
    agent = _agent([{"provider": "custom", "model": fb_model, "base_url": fb_url}], primary_url)
    with patch("agent.auxiliary_client.resolve_provider_client",
               return_value=(_fallback_client(fb_url), fb_model)):
        assert agent._try_activate_fallback(reason=FailoverReason.server_error) is True
        assert (agent.provider, agent.model) == ("custom", fb_model)
        # The fallback now 429s; the chain is exhausted.
        agent._try_activate_fallback(reason=FailoverReason.rate_limit)

    assert not getattr(agent, "_rate_limited_until", 0), "the fallback's 429 armed the primary's cooldown"
    assert agent._restore_primary_runtime() is True
    assert (agent.provider, agent.model, agent.base_url.rstrip("/")) == ("custom", "primary-model", primary_url)


def test_primary_429_still_benches_the_primary(endpoints):
    """The guard narrows only chain-switches: leaving the primary on a 429 still arms its cooldown."""
    primary_url, fb_url = endpoints
    agent = _agent([{"provider": "custom", "model": "fallback-model", "base_url": fb_url}], primary_url)
    with patch("agent.auxiliary_client.resolve_provider_client",
               return_value=(_fallback_client(fb_url), "fallback-model")):
        assert agent._try_activate_fallback(reason=FailoverReason.rate_limit) is True

    assert getattr(agent, "_rate_limited_until", 0) > 0
    assert agent._restore_primary_runtime() is False
