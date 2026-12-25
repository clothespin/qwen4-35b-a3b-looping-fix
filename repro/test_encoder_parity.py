#!/usr/bin/env python3
"""Check that the encoder loop guard does what loopguard_v2 does.

For the recommended Qwen4 tokenizer route (the Python chat encoding protocol, no
Jinja), on each test conversation (the repro/ cases plus the v2 edge cases):

  A. the guarded encoder renders the same prompt string as the v2 chat template
     (templates/qwen4-chat-template.loopguard-v2.jinja),
  B. the encoder with trim_repeated_thinking=false renders what the stock template
     renders,
  C. the stock encoder fed messages cut by loopguard_v2.apply_to_messages renders what
     the guarded encoder renders, once loopguard_v2.leave_out has taken out the blocks
     the rule emptied,
  D. the v2 template guard with trim_repeated_thinking=false renders what the stock
     template renders (the template-side knob, for reference).

And, when tiktoken and the vocabulary file are available, at token level:

  E. the guarded Qwen4Tokenizer produces the same token ids as the stock one fed
     messages cut by loopguard_v2.apply_to_messages, without the think tags of the blocks
     the rule emptied, and the same ids with the guard off as the stock one.

The encoder files come from the tokenizer dir given on the command line (see
encoder/README.md for the revision this is checked against); the guard is applied to
a temporary copy with encoder/loopguard-encoder.patch, so the dir is left untouched.

usage: test_encoder_parity.py <tokenizer-dir>
"""
import copy
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from test_template import cases, jinja2_renderer  # noqa: E402
from loopguard_v2 import LEFT_OUT, leave_out  # noqa: E402
from test_template_v2 import V2, edge_cases, with_cut_v2  # noqa: E402

PATCH = os.path.join(ROOT, "encoder", "loopguard-encoder.patch")
ENCODER_FILES = ["encoding_qwen4.py", "tokenization_qwen4.py"]
VOCAB_FILES = ["tiktoken.model", "tokenizer_config.json"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    # Python 3.14 dataclasses introspect sys.modules[cls.__module__]; register first.
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class DummyTok:
    """The encoder only needs a tokenizer for tokenization; rendering is pure Python."""

    def tokenize_segment(self, text, *, allow_special=False):
        raise AssertionError("render_string must not tokenize")

    def decode(self, token_ids, **kwargs):
        raise AssertionError("render_string must not decode")


def guarded_copy(tokenizer_dir):
    """Apply the patch to a temporary copy of the two encoder files."""
    tmp = tempfile.mkdtemp(prefix="qwen4-loopguard-")
    for name in ENCODER_FILES:
        shutil.copyfile(os.path.join(tokenizer_dir, name), os.path.join(tmp, name))
    run = subprocess.run(["patch", "-p1", "-i", PATCH], cwd=tmp, capture_output=True, text=True)
    if run.returncode != 0:
        raise SystemExit(f"encoder/loopguard-encoder.patch does not apply to {tokenizer_dir}:\n{run.stderr}")
    return tmp


def render_args(payload):
    """Server-equivalent view: tool-call arguments parsed to dicts."""
    p = copy.deepcopy(payload)
    for m in p["messages"]:
        for tc in m.get("tool_calls") or []:
            if isinstance(tc["function"]["arguments"], str):
                tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    return p


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    tokenizer_dir = sys.argv[1]
    for name in ENCODER_FILES + VOCAB_FILES:
        if not os.path.isfile(os.path.join(tokenizer_dir, name)):
            if name in ENCODER_FILES:
                raise SystemExit(f"missing {name} in {tokenizer_dir}")
            print(f"note: {name} not in {tokenizer_dir}; token-level checks skipped")

    tmp = guarded_copy(tokenizer_dir)
    enc_stock = load_module("enc_stock", os.path.join(tokenizer_dir, "encoding_qwen4.py")).Qwen4ChatEncoder(DummyTok())
    enc_guard = load_module("enc_guard", os.path.join(tmp, "encoding_qwen4.py")).Qwen4ChatEncoder(DummyTok())
    render = jinja2_renderer(os.path.join(ROOT, "templates", "qwen4-chat-template.stock.jinja"), V2)

    ok = True
    for name, payload in cases() + edge_cases():
        p = render_args(payload)
        kwargs = dict(tools=p.get("tools"), add_generation_prompt=True,
                      reasoning_effort=p.get("reasoning_effort"))
        jg = render("guard", payload)
        js = render("stock", payload)
        jg_off = render("guard", payload, trim_repeated_thinking=False)
        eg_on = enc_guard.render_string(p["messages"], trim_repeated_thinking=True, **kwargs)
        eg_off = enc_guard.render_string(p["messages"], trim_repeated_thinking=False, **kwargs)
        ec = leave_out(enc_stock.render_string(with_cut_v2(payload)["messages"], **kwargs))

        a = eg_on == jg
        b = eg_off == js
        c = ec == eg_on
        d = jg_off == js
        ok &= a and b and c and d
        print(f"{'ok  ' if a and b and c and d else 'FAIL'} {name:46s} "
              f"A enc==template-v2: {a}   B enc(off)==template-stock: {b}   "
              f"C stock+cut==enc-guard: {c}   D guard(off)==stock: {d}   "
              f"{len(js)} -> {len(jg)} chars")

    # ---- token level (needs tiktoken and the vocabulary file) ----------------
    if all(os.path.isfile(os.path.join(tokenizer_dir, n)) for n in VOCAB_FILES):
        try:
            import tiktoken  # noqa: F401
        except ImportError:
            print("note: tiktoken not installed; token-level checks skipped")
        else:
            ok &= token_level(tokenizer_dir, tmp)

    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


def token_level(tokenizer_dir, guarded_dir):
    """E: guarded Qwen4Tokenizer ids == stock ids on cut messages; guard off == stock."""
    from tokenizers import AddedToken

    parent = tempfile.mkdtemp(prefix="qwen4-loopguard-pkg-")
    sys.path.insert(0, parent)
    tokins = {}
    # encoder files from the patched copy, vocabulary files from the original dir
    for pkg, enc_dir in (("qwen4tok_stock", tokenizer_dir), ("qwen4tok_guarded", guarded_dir)):
        d = os.path.join(parent, pkg)
        os.makedirs(d)
        for name in ENCODER_FILES:
            shutil.copyfile(os.path.join(enc_dir, name), os.path.join(d, name))
        for name in VOCAB_FILES:
            shutil.copyfile(os.path.join(tokenizer_dir, name), os.path.join(d, name))
        mod = importlib.import_module(f"{pkg}.tokenization_qwen4")
        cfg = json.load(open(os.path.join(d, "tokenizer_config.json")))
        # from_pretrained normally converts the JSON decoder entries; do it here so
        # the verbatim Qwen4Tokenizer.__init__ sees AddedToken objects.
        decoder = {
            int(k): AddedToken(v["content"], single_word=v.get("single_word", False),
                               lstrip=v.get("lstrip", False), rstrip=v.get("rstrip", False),
                               normalized=v.get("normalized", False), special=v.get("special", False))
            for k, v in cfg["added_tokens_decoder"].items()
        }
        tokins[pkg] = mod.Qwen4Tokenizer(
            vocab_file=os.path.join(d, "tiktoken.model"),
            added_tokens_decoder=decoder,
            additional_special_tokens=cfg["additional_special_tokens"],
            eos_token=cfg["eos_token"],
            pad_token=cfg["pad_token"],
        )

    open_id, close_id = (tokins["qwen4tok_stock"].convert_tokens_to_ids(t) for t in ("<think>", "</think>"))

    def without_emptied(ids, payload):
        """`ids` without the tags of the blocks the rule emptied (the n-th tag pair is the n-th assistant turn's)."""
        marked = [m["reasoning_content"] == LEFT_OUT if m.get("reasoning_content") else False
                  for m in with_cut_v2(payload)["messages"] if m["role"] == "assistant"]
        out, n = [], -1
        for k, t in enumerate(ids):
            n += t == open_id
            hidden = 0 <= n < len(marked) and marked[n]
            if hidden and (t == open_id or (t == close_id and ids[k - 1] == open_id)):
                continue
            out.append(t)
        return out

    def ids(pkg, payload, cut_msgs=False, **kw):
        p = with_cut_v2(payload, "") if cut_msgs else render_args(payload)
        return tokins[pkg].apply_chat_template(
            p["messages"], tools=p.get("tools"), add_generation_prompt=True, tokenize=True,
            reasoning_effort=p.get("reasoning_effort"), **kw)

    ok = True
    for name, payload in cases() + edge_cases():
        i_stock = ids("qwen4tok_stock", payload)
        i_cut = without_emptied(ids("qwen4tok_stock", payload, cut_msgs=True), payload)
        i_off = ids("qwen4tok_guarded", payload, trim_repeated_thinking=False)
        i_on = ids("qwen4tok_guarded", payload, trim_repeated_thinking=True)
        same_off, same_on_cut = i_off == i_stock, i_on == i_cut
        ok &= same_off and same_on_cut
        print(f"{'ok  ' if same_off and same_on_cut else 'FAIL'} [tok] {name:40s} "
              f"guard(off)==stock: {same_off}   guard(on)==stock+cut: {same_on_cut}   "
              f"{len(i_stock)} -> {len(i_on)} tokens")
    return ok


if __name__ == "__main__":
    main()
