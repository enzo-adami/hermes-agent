"""A fallback rung whose endpoint is a loopback port nobody listens on must not be activated.

A local server started on demand and left stopped refuses the connection. The swap onto it still
happened: the refusal is classified as a transport timeout, the post-exhaustion auto-recovery
ladder then schedules 4.4 to 5.4 minutes of waits on that port, and the turn ends on "didn't
respond in time" while the primary's real failure (402, no credits) never reaches the user. The
chain must end on the primary instead, and the rung must serve again once its server is up.

Real resolution chain, a temp HERMES_HOME and real loopback sockets; the probe is not mocked.
Linux and macOS only: Windows reports a refused loopback connect after ~2 s, so it is not probed.
"""
import contextlib
import http.server
import json
import socket
import threading
from unittest.mock import MagicMock, patch

import pytest

pytestmark = pytest.mark.platforms("posix")

PRIMARY_URL = "https://openrouter.ai/api/v1"


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class _NotFound(http.server.BaseHTTPRequestHandler):
    """A server that is up and answers at once: the swap's own metadata probes must not hang."""

    def do_GET(self):
        self.send_error(404)

    do_POST = do_GET

    def log_message(self, *args):
        pass


class _OutOfCredits(_NotFound):
    """A primary that is reachable and refuses for credits: a failure retrying cannot fix."""

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = json.dumps({"error": {"message": "You have no credits remaining.",
                                     "type": "insufficient_quota", "code": "insufficient_quota"}}).encode()
        self.send_response(402)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextlib.contextmanager
def _serving(port: int, handler=_NotFound):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_turn_ends_on_the_primary_failure_instead_of_waiting_on_a_closed_rung(tmp_path, monkeypatch):
    """Whole turn: the user hears the primary's own failure, and no auto-recovery wait is scheduled."""
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    waits = []
    with _serving(0, _OutOfCredits) as primary:
        agent = AIAgent(api_key="sk-primary", base_url=primary, provider="custom", model="primary-model",
                        max_iterations=2, enabled_toolsets=[], quiet_mode=True, skip_context_files=True,
                        skip_memory=True, save_trajectories=False, platform="cli",
                        fallback_model=[{"provider": "custom", "model": "local-model", "api_key": "none",
                                         "base_url": f"http://127.0.0.1:{_closed_port()}/v1"}])
        with patch("agent.turn_recovery.interruptible_backoff_sleep",
                   lambda _agent, wait, *a, **k: waits.append(k.get("activity_label"))):
            result = agent.run_conversation("hello", conversation_history=[], task_id="t")

    assert result["failed"] is True
    assert "no credits remaining" in result["final_response"].lower()
    assert (agent.model, agent.base_url.rstrip("/")) == ("primary-model", primary)
    assert not [label for label in waits if "auto-recovery" in str(label)]


def test_closed_rung_resolved_from_config_serves_again_once_its_server_listens(tmp_path, monkeypatch):
    """The entry names a provider; the port is the one the swap itself resolves from config.yaml."""
    import hermes_yaml as yaml
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    port = _closed_port()
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "model": {"default": "primary-model", "provider": "openrouter"},
        "providers": {"custom:local-rung": {
            "api": f"http://127.0.0.1:{port}/v1", "name": "Local rung",
            "default_model": "local-model", "transport": "chat_completions"}},
    }))
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key", base_url=PRIMARY_URL, model="primary-model", quiet_mode=True,
                        skip_context_files=True, skip_memory=True,
                        fallback_model=[{"provider": "custom:local-rung", "model": "local-model"}])
    agent.client = MagicMock()

    assert agent._try_activate_fallback() is False
    assert (agent.model, str(agent.base_url)) == ("primary-model", PRIMARY_URL)
    with _serving(port) as rung:
        agent._restore_primary_runtime()  # the next turn's entry
        assert agent._try_activate_fallback() is True
    assert (agent.model, str(agent.base_url).rstrip("/")) == ("local-model", rung)
