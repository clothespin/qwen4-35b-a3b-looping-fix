#!/usr/bin/env python3
"""Check that the loop-guard template does what loopguard.cut does.

For each test conversation, the guarded template applied to the original messages must
render the same prompt string as the stock template applied to messages whose thinking
was cut in Python, and with trim_repeated_thinking=false it must render exactly what the
stock template renders.

  jinja2   Python Jinja2 with the settings Hugging Face apply_chat_template uses
  minja    llama.cpp's renderer, through /apply-template on two llama-server instances,
           one started with each template (any small model will do; nothing is generated)

To test another template version, pass the stock file and its guarded counterpart (as
written by templates/apply_loopguard.py) after "jinja2".

usage: test_template.py jinja2 [<stock.jinja> <guarded.jinja>]
       test_template.py minja <stock-server-url> <guarded-server-url>
"""
import copy, json, os, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import context
from loopguard import cut

STOCK = os.path.join(ROOT, "templates", "qwen4-chat-template.stock.jinja")
GUARD = os.path.join(ROOT, "templates", "qwen4-chat-template.loopguard.jinja")


def with_cut(payload):
    p = copy.deepcopy(payload)
    for m in p["messages"]:
        if m.get("reasoning_content"):
            m["reasoning_content"] = cut(m["reasoning_content"])
    return p


def cases():
    out = [("clean", context.build())]
    for family in ("gen", "neutral", "uniq", "char1"):
        for n in (1, 2, 8, 256):
            out.append((f"{n} {family} lines after the exit line", context.build("own", family, n)))
    out.append(("256 gen lines before the exit line", context.build("ownpre", "gen", 256)))
    out.append(("256 gen lines in a tool result", context.build("tool", "gen", 256)))
    p = context.build()
    p["messages"][4]["reasoning_content"] += "\n\n好的。\n\n好的。\n\n好的。\n\nDone."
    out.append(("Chinese short line repeats", p))
    long_zh = "我们需要仔细检查服务器上的每一个配置文件，确认所有参数都符合预期，" * 3
    p = context.build()
    p["messages"][4]["reasoning_content"] += "\n\n" + "\n\n".join([long_zh] * 3)
    out.append(("long Chinese paragraph repeats (not short)", p))
    p = context.build()
    p["messages"][4]["reasoning_content"] += "\n\nпривет\n\nПРИВЕТ\n\nпривет\n\nDone."
    out.append(("Russian short line case variants", p))
    p = context.build()
    p["messages"][4]["reasoning_content"] += "\n\nλογος\n\nΛΟΓΟΣ\n\nλογος\n\nDone."
    out.append(("Greek short line case variants", p))
    return out


def jinja2_renderer(stock_path=STOCK, guard_path=GUARD):
    import jinja2, jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(jinja2.ext.Extension):  # the {% generation %} tag is a no-op when rendering text
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    def raise_exception(message):
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols", Generation])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = raise_exception
    templates = {"stock": env.from_string(open(stock_path, encoding="utf-8").read()),
                 "guard": env.from_string(open(guard_path, encoding="utf-8").read())}

    def render(which, payload, **kwargs):
        messages = copy.deepcopy(payload["messages"])
        for m in messages:  # servers hand the template parsed tool-call arguments
            for tc in m.get("tool_calls") or []:
                if isinstance(tc["function"]["arguments"], str):
                    tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
        return templates[which].render(messages=messages, tools=payload.get("tools"), add_generation_prompt=True,
                                       reasoning_effort=payload.get("reasoning_effort"), **kwargs)
    return render


def minja_renderer(stock_url, guard_url):
    url = {"stock": stock_url.rstrip("/"), "guard": guard_url.rstrip("/")}

    def render(which, payload, **kwargs):
        body = {k: payload[k] for k in ("messages", "tools", "reasoning_effort") if k in payload}
        if kwargs:
            body["chat_template_kwargs"] = kwargs
        req = urllib.request.Request(url[which] + "/apply-template", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)["prompt"]
    return render


def main():
    if len(sys.argv) in (2, 4) and sys.argv[1] == "jinja2":
        render = jinja2_renderer(*sys.argv[2:])
    elif len(sys.argv) == 4 and sys.argv[1] == "minja":
        render = minja_renderer(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
    ok = True
    # Rule checks independent of the parity loop: scripts without letter case must be
    # guarded, and a long unspaced paragraph must not be counted as a short line.
    zh_short = "好的。"
    zh_long = "我们需要仔细检查服务器上的每一个配置文件，确认所有参数都符合预期，" * 3
    checks = [
        ("short Chinese line repeats cut", cut("\n\n".join([zh_short] * 3)) == "\n\n".join([zh_short] * 2)),
        ("long Chinese paragraph is not a short line",
         cut("\n\n".join([zh_long] * 3)) == "\n\n".join([zh_long] * 3)),
        ("Russian case variants fold",
         cut("привет\n\nПРИВЕТ\n\nпривет") == "привет\n\nПРИВЕТ"),
        ("Greek final sigma case variants fold",
         cut("λογος\n\nΛΟΓΟΣ\n\nλογος") == "λογος\n\nΛΟΓΟΣ"),
    ]
    for label, passed in checks:
        ok &= passed
        print(f"{'ok  ' if passed else 'FAIL'} rule: {label}")
    for name, payload in cases():
        stock, guard = render("stock", payload), render("guard", payload)
        same = guard == render("stock", with_cut(payload))
        off = render("guard", payload, trim_repeated_thinking=False) == stock
        ok &= same and off
        print(f"{'ok  ' if same and off else 'FAIL'} {name:38s} guard == stock+cut: {same}   guard(off) == stock: {off}   "
              f"{len(stock)} -> {len(guard)} chars")
    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
