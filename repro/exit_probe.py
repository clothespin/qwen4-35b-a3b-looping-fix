"""Exact probability that Qwen4 ends its thinking at a chosen point (llama.cpp server).

llama-server can continue a raw prompt, so the thinking of the current turn can be
written up to any point and the model's next-token distribution read directly: one
forward pass per condition, no sampling.

Environment:
  Q4_LLAMA            base URL of the llama-server (default http://127.0.0.1:8080)
  Q4_TEMPLATE_KWARGS  JSON object passed as chat_template_kwargs when the prompt is
                      rendered, e.g. '{"trim_repeated_thinking": false}'
"""
import json, math, os, urllib.error, urllib.request

BASE = os.environ.get("Q4_LLAMA", "http://127.0.0.1:8080").rstrip("/")
KWARGS = json.loads(os.environ.get("Q4_TEMPLATE_KWARGS", "{}"))
THINK_END = "</think>"


def _post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} on {path}: {e.read().decode(errors='replace')[:400]}") from None


def render(payload, **template_kwargs):
    """The prompt llama-server builds for this chat request; it ends with the open think tag."""
    body = {k: payload[k] for k in ("messages", "tools", "reasoning_effort") if k in payload}
    kwargs = {**KWARGS, **template_kwargs}
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    return _post("/apply-template", body)["prompt"]


def think_end_id():
    return _post("/tokenize", {"content": THINK_END, "parse_special": True})["tokens"][0]


def exit_prob(prompt, thinking, n=40, end_id=None):
    """P(think-end) and P(blank line) as the next token after `thinking` in the current turn."""
    out = _post("/completion", {"prompt": prompt + thinking, "n_predict": 1, "n_probs": n, "cache_prompt": True,
                                "post_sampling_probs": False, "temperature": 1.0, "seed": 1})
    tops = out["completion_probabilities"][0]["top_logprobs"]
    probs = [(t.get("token", ""), t.get("id"), math.exp(t["logprob"])) for t in tops]
    p_end = sum(p for tok, tid, p in probs if tok == THINK_END or (end_id is not None and tid == end_id))
    p_blank = sum(p for tok, _tid, p in probs if tok.startswith("\n"))
    return dict(p_end=p_end, p_blank_line=p_blank)
