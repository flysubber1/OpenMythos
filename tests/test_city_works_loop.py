import io
import json
from unittest.mock import MagicMock, patch

import pytest

import city_works_loop as cwl


class FakeBackend:
    """Scripted backend: returns queued responses in order."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def complete(self, prompt, max_tokens=1024):
        self.prompts.append(prompt)
        return self.responses.pop(0)


class TestOmniRouteBackend:
    def _fake_http_response(self, payload):
        resp = MagicMock()
        resp.read.return_value = json.dumps(payload).encode()
        resp.__enter__ = lambda s: s
        resp.__exit__ = MagicMock(return_value=False)
        return resp

    def test_parses_message_content(self):
        backend = cwl.OmniRouteBackend(base_url="http://localhost:20128", model="auto/best-fast")
        payload = {"choices": [{"message": {"content": "  the answer  "}}]}
        with patch("urllib.request.urlopen", return_value=self._fake_http_response(payload)) as mock_open:
            result = backend.complete("prompt text")
        assert result == "the answer"
        request = mock_open.call_args[0][0]
        body = json.loads(request.data)
        assert body["model"] == "auto/best-fast"
        assert body["stream"] is False
        assert body["messages"] == [{"role": "user", "content": "prompt text"}]
        # OmniRoute 503s the default Python-urllib User-Agent
        assert request.get_header("User-agent") == "city-works-loop/1.0"

    def test_null_content_becomes_empty_string(self):
        backend = cwl.OmniRouteBackend(base_url="http://x", model="m")
        payload = {"choices": [{"message": {"content": None}}]}
        with patch("urllib.request.urlopen", return_value=self._fake_http_response(payload)):
            assert backend.complete("p") == ""

    def test_unexpected_response_shape_raises(self):
        backend = cwl.OmniRouteBackend(base_url="http://x", model="m")
        with patch("urllib.request.urlopen", return_value=self._fake_http_response({"error": "nope"})):
            with pytest.raises(RuntimeError, match="Unexpected OmniRoute response"):
                backend.complete("p")

    def test_unreachable_server_raises_with_hint_after_retries(self):
        import urllib.error

        backend = cwl.OmniRouteBackend(base_url="http://x", model="m")
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")) as mock_open:
            with patch("time.sleep"):
                with pytest.raises(RuntimeError, match="CITY_WORKS_BACKEND=local"):
                    backend.complete("p")
        assert mock_open.call_count == 3

    def test_transient_error_is_retried_then_succeeds(self):
        import urllib.error

        backend = cwl.OmniRouteBackend(base_url="http://x", model="m")
        ok = self._fake_http_response({"choices": [{"message": {"content": "recovered"}}]})
        with patch(
            "urllib.request.urlopen",
            side_effect=[urllib.error.URLError("503"), ok],
        ):
            with patch("time.sleep"):
                assert backend.complete("p") == "recovered"


class TestJudge:
    def test_parses_pass_verdict(self):
        judge = cwl.Judge(FakeBackend(["PASS | complete and correct"]))
        outcome, reason, refined = judge.evaluate("Task", "prompt", "response")
        assert outcome == "PASS"
        assert reason == "complete and correct"
        assert refined == ""

    def test_parses_verdict_with_preamble_lines(self):
        judge = cwl.Judge(FakeBackend(["Let me evaluate.\nPARTIAL | missing frequencies"]))
        outcome, reason, refined = judge.evaluate("Task", "prompt", "response")
        assert outcome == "PARTIAL"
        assert reason == "missing frequencies"
        assert "missing frequencies" in refined

    def test_malformed_verdict_fails_safe(self):
        judge = cwl.Judge(FakeBackend(["gibberish with no verdict"]))
        outcome, reason, refined = judge.evaluate("Task", "prompt", "response")
        assert outcome == "FAIL"
        assert "Malformed verdict" in reason
        assert refined.startswith("prompt")


class TestLearningLedger:
    def test_roundtrip(self, tmp_path):
        ledger = cwl.LearningLedger(tmp_path / "ledger.md")
        ledger.append_entry("My Task", 1, "do it", "FAIL", "too vague", "do it precisely")
        lesson = ledger.get_last_lesson("My Task")
        assert lesson["outcome"] == "FAIL"
        assert lesson["lesson"] == "too vague"
        # Backtick wrapping in the ledger must not leak back into the prompt
        assert lesson["refined_prompt"] == "do it precisely"


class TestAutonomousLoop:
    def test_converges_on_pass_and_writes_ledger(self, tmp_path):
        backend = FakeBackend(["a fine schedule", "PASS | complete"])
        ledger = cwl.LearningLedger(tmp_path / "ledger.md")
        loop = cwl.AutonomousLoop(backend, ledger, "Sched", "Make a schedule.")
        loop.run(max_iterations=3)
        content = (tmp_path / "ledger.md").read_text()
        assert "PASS" in content
        assert len(backend.prompts) == 2  # one executor call + one judge call

    def test_failed_iteration_feeds_lesson_into_next_prompt(self, tmp_path):
        backend = FakeBackend(
            ["draft one", "FAIL | too short", "draft two", "PASS | good"]
        )
        ledger = cwl.LearningLedger(tmp_path / "ledger.md")
        loop = cwl.AutonomousLoop(backend, ledger, "Sched", "Make a schedule.")
        loop.run(max_iterations=3)
        # Third backend call is the second executor run; it must carry the refinement
        assert "too short" in backend.prompts[2]


class TestMakeBackend:
    def test_unknown_backend_name_raises(self):
        with pytest.raises(ValueError, match="unknown"):
            cwl.make_backend("nonsense")
