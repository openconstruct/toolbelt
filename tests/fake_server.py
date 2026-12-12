"""A scripted OpenAI-compatible server on httpx.MockTransport (no sockets)."""

import json

import httpx


def sse(chunks):
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def text_reply(text, reasoning=None, prompt_tokens=1200, completion_tokens=40):
    base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m1"}
    chunks = []
    if reasoning is not None:
        chunks.append({**base, "choices": [{"index": 0, "delta": {"reasoning_content": reasoning}}]})
    for piece in (text[: len(text) // 2], text[len(text) // 2:]):
        chunks.append({**base, "choices": [{"index": 0, "delta": {"content": piece}}]})
    chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    chunks.append({**base, "choices": [], "usage": {"prompt_tokens": prompt_tokens,
                                                    "completion_tokens": completion_tokens,
                                                    "total_tokens": prompt_tokens + completion_tokens}})
    return chunks


def tool_reply(name, args, call_id="call_1"):
    base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m1"}
    raw = json.dumps(args)
    return [
        {**base, "choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": call_id, "type": "function", "function": {"name": name, "arguments": raw[:5]}}]}}]},
        {**base, "choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": raw[5:]}}]}}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {**base, "choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 20, "total_tokens": 1020}},
    ]


class FakeServer:
    """script: list of chunk-lists (or callables(request_json) -> Response), one per completion call."""

    def __init__(self, script, models=None):
        self.script = list(script)
        self.requests = []
        self.models = models or [{"id": "m1", "max_model_len": 65536}, {"id": "m2"}]

    def handler(self, request: httpx.Request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": self.models})
        body = json.loads(request.content)
        self.requests.append(body)
        step = self.script.pop(0)
        return step(body) if callable(step) else sse(step)

    def install(self, provider):
        provider.base_url = "http://fake/v1"
        provider.client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
