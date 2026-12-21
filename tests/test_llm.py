from types import SimpleNamespace

from src.llm import CachedClaude

MESSAGES = [{"role": "user", "content": "hello"}]


class FakeClient:
    """Stands in for the Anthropic client and counts how often it is called."""

    def __init__(self, reply="Sports"):
        self.calls = 0
        self.reply = reply
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.calls += 1
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.reply)],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=2),
        )


def test_second_identical_request_uses_the_cache(tmp_path):
    client = FakeClient()
    llm = CachedClaude(cache_path=tmp_path / "cache.jsonl", client=client)
    first = llm.complete("system", MESSAGES)
    second = llm.complete("system", MESSAGES)
    assert client.calls == 1
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["reply"] == "Sports"


def test_cache_survives_a_new_instance(tmp_path):
    path = tmp_path / "cache.jsonl"
    CachedClaude(cache_path=path, client=FakeClient()).complete("system", MESSAGES)
    later_client = FakeClient()
    result = CachedClaude(cache_path=path, client=later_client).complete("system", MESSAGES)
    assert later_client.calls == 0
    assert result["cached"] is True


def test_changed_system_prompt_makes_a_new_request(tmp_path):
    client = FakeClient()
    llm = CachedClaude(cache_path=tmp_path / "cache.jsonl", client=client)
    llm.complete("system A", MESSAGES)
    llm.complete("system B", MESSAGES)
    assert client.calls == 2