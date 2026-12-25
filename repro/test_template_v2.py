#!/usr/bin/env python3
"""Check the loop-guard v2 template against the rule reference and the stock template.

For each test conversation (the repro/ cases plus edge cases for the seed cut, the
unit-separator guard, case folding, cross-block filler, scripts without letter case
and the v2.1.0 rollback latch), the v2 template applied to the original messages must
render the same prompt string as the stock template applied to messages whose
thinking was cut by loopguard_v2.apply_to_messages (the blocks it empties left out by
loopguard_v2.leave_out), and with
trim_repeated_thinking=false it must render exactly what the stock template renders.
The script cases also check the expected behaviour directly (a repeated non-English
line is cut, a long Chinese paragraph survives, a short Chinese line is deduped).

  jinja2   Python Jinja2 with the settings Hugging Face apply_chat_template uses
  minja    llama.cpp's renderer, through /apply-template. Needs one server started
           with the v2 template (any small model will do; nothing is generated) and
           one with the stock template. Checks that minja renders the v2 template
           exactly as Jinja2 does, guard on and off.

usage: test_template_v2.py jinja2
       test_template_v2.py minja <stock-server-url> <v2-server-url>
"""
import copy
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import context  # noqa: E402
from loopguard_v2 import LEFT_OUT, apply_to_messages, leave_out  # noqa: E402
from test_template import cases, jinja2_renderer  # noqa: E402

V2 = os.path.join(ROOT, "templates", "qwen4-chat-template.loopguard-v2.jinja")


def with_cut_v2(payload, emptied=LEFT_OUT):
    p = copy.deepcopy(payload)
    p["messages"] = apply_to_messages(p["messages"], emptied)
    return p


# One medium line in each script, plus English and Russian controls: repeating it
# three times must make the v2 rule cut the block. LONG_ZH and SHORT_ZH below probe
# the word count for unspaced scripts (long Chinese must not be taken for a short
# line; short Chinese must dedupe across blocks).
SCRIPT_LINES = [
    ("English", "Let me check the configuration file again and then run the tests."),
    ("Russian", "Давай ещё раз проверим файл конфигурации и затем запустим тесты."),
    ("Chinese", "让我先再检查一下配置文件，然后再运行测试。"),
    ("Japanese", "まず設定ファイルをもう一度確認してから、テストを実行しましょう。"),
    ("Korean", "먼저 설정 파일을 다시 확인하고 나서 테스트를 실행한 다음 결과를 살펴보겠습니다."),
    ("Arabic", "دعني أتحقق من ملف الإعدادات مرة أخرى ثم أشغل الاختبارات."),
    ("Hebrew", "תן לי לבדוק שוב את קובץ ההגדרות ואז להריץ את הבדיקות."),
    ("Thai", "ขอตรวจสอบไฟล์การตั้งค่าอีกครั้งแล้วจึงรันการทดสอบ"),
    ("Hindi", "मुझे कॉन्फ़िग फ़ाइल को फिर से जांचना होगा और फिर परीक्षण चलाना होगा।"),
]
LONG_ZH = ("我们需要仔细检查服务器上的每一个配置文件，确认所有参数都符合预期，" * 3).strip()
SHORT_ZH = "好的。"
CASE_FOLD_PAIRS = [
    ("Russian", "давай проверим файл конфигурации", "ДАВАЙ ПРОВЕРИМ ФАЙЛ КОНФИГУРАЦИИ"),
    ("Greek final sigma", "λογος", "ΛΟΓΟΣ"),
    ("accented Latin", "café déjà", "CAFÉ DÉJÀ"),
    ("Latin Extended Additional", "tiếng việt", "TIẾNG VIỆT"),
    ("circled letters (U+2000..U+2FFF)", "test ⓐ", "TEST Ⓐ"),
    ("Cyrillic Extended-B (U+A000..U+AFFF)", "ꙁ test", "Ꙁ TEST"),
    ("fullwidth Latin", "ａｂｃ test", "ＡＢＣ TEST"),
    ("Deseret (astral)", "𐐨 test", "𐐀 TEST"),
]


def msgs(*reasonings):
    p = copy.deepcopy(context.build())
    p["messages"] = [
        {"role": "system", "content": context.SYSTEM},
        {"role": "user", "content": context.USER},
    ]
    for i, r in enumerate(reasonings):
        p["messages"].append({
            "role": "assistant", "content": None, "reasoning_content": r,
            "tool_calls": [{"id": f"c{i}", "type": "function",
                            "function": {"name": "bash", "arguments": "{}"}}],
        })
        p["messages"].append({"role": "tool", "tool_call_id": f"c{i}", "content": "ok"})
    return p


def edge_cases():
    """Cases beyond repro/: the seed cut, the \\x1f guard, case folding, scripts, filler, latch."""
    out = []

    short_cycle = ["Let me go.", "OK.", "Let me write.", "Let me run."]
    out.append(("two blocks, second replays first's tail",
                msgs(context.R1, context.R2 + "\n\n" + "\n\n".join(short_cycle * 3))))
    out.append(("block repeats its own short line 3x (cycle cut)",
                msgs("Plan.\n\nWork.\n\nPlan.\n\nWork.\n\nPlan.\n\nWork.\n\nDone.")))
    out.append(("repeated long line (never medium, never cut)",
                msgs("x" * 200 + ".\n\nTail one.\n\n" + "x" * 200 + ".\n\nTail two.")))
    out.append(("31-word line repeating (not medium)",
                msgs(("w " * 31).strip() + "\n\n" + ("w " * 31).strip() + "\n\nEnd.")))
    out.append(("case-variant repeats",
                msgs("Let Me Go.\n\nlet me go.\n\nLET ME GO.\n\nEnd.")))
    out.append(("unit separator in a paragraph (injection attempt)",
                msgs("Bad\x1fline.\n\nBad\x1fline.\n\nBad\x1fline.\n\nEnd.")))
    out.append(("CJK lines (no ASCII letters)",
                msgs("漢字の行。\n\n漢字の行。\n\n漢字の行。\n\nEnd.")))
    out.append(("empty reasoning block", msgs("", context.R1)))
    out.append(("empty reasoning everywhere", msgs("", "")))
    out.append(("single short paragraph only", msgs("Let me run.")))
    out.append(("short filler in both blocks (cross-block dedupe)",
                msgs("Start.\n\nLet me do it.\n\nEnd.", "Start.\n\nLet me do it.\n\nMore.")))
    out.append(("long block, cycle at the very end",
                msgs("A.\n\nB.\n\n" + "C.\n\nD.\n\n" * 40 + "\n\nA.\n\nB.\n\nA.")))
    for language, para in SCRIPT_LINES:
        out.append((f"script without letter case: {language} repeats (cut)",
                    msgs("\n\n".join([para] * 3) + "\n\nEnd.")))
    out.append(("long Chinese paragraph in both blocks (kept)", msgs(LONG_ZH, LONG_ZH)))
    out.append(("short Chinese line in both blocks (cross-block dedupe)", msgs(SHORT_ZH, SHORT_ZH)))
    for label, lower, upper in CASE_FOLD_PAIRS:
        out.append((f"case folding: {label} variants (cut)",
                    msgs(lower + "\n\n" + upper + "\n\n" + lower)))

    # v2.1.0 rollback latch: a block the guard cuts by >= 1/5 of its words is a
    # confirmed loop; every later replayed assistant turn loses its reasoning but
    # keeps its tool calls (and the tool results are never guarded).
    loop_block = "\n\n".join(["Let me go.", "OK.", "Let me write.", "Let me run."] * 30)
    out.append(("v2.1 latch: confirmed loop drops later reasoning",
                msgs(context.R1,
                     loop_block,
                     "The config file is at /etc/app.conf and has the expected owner.\n\nLet me read it.")))
    long_para = ("The backup service failed because the source directory was missing at the "
                 "scheduled time. ") * 4
    out.append(("v2.1 latch: mild trim does not drop later blocks",
                msgs(long_para.strip() + "\n\nLet me run.\n\nLet me write.\n\nLet me run.\n\nLet me write.",
                     "Now check the mount table and the service status.\n\nLet me run.")))
    no_thinking = msgs(context.R1, loop_block, "Later analysis.", "", "")
    del no_thinking["messages"][-2]["reasoning_content"]
    out.append(("v2.1.1: later turns without thinking show no block either", no_thinking))
    latch_tool = msgs(loop_block, "Later analysis that must be dropped.", "More later analysis.")
    latch_tool["messages"][5]["content"] = "Let me go.\n\nOK.\n\nLet me go.\n\nOK."
    out.append(("v2.1 latch: tool result content is never guarded", latch_tool))
    return out


def behavior_checks(render_stock, render_guard):
    """Issue regressions: non-English loops are cut, case variants match, long lines stay."""
    ok = True

    def check(label, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        print(f"{'ok  ' if passed else 'FAIL'} behavior: {label:48s} {detail}")

    for language, para in SCRIPT_LINES:
        payload = msgs("\n\n".join([para] * 3) + "\n\nEnd.")
        stock, guard = render_stock(payload), render_guard(payload)
        check(f"{language} repeated line cut",
              guard != stock and guard.count(para) < stock.count(para),
              f"copies {stock.count(para)} -> {guard.count(para)}")
    payload = msgs(LONG_ZH, LONG_ZH)
    stock, guard = render_stock(payload), render_guard(payload)
    check("long Chinese paragraphs kept in both blocks",
          guard == stock and guard.count(LONG_ZH) == 2,
          f"equal={guard == stock} copies={guard.count(LONG_ZH)}")
    payload = msgs(SHORT_ZH, SHORT_ZH)
    stock, guard = render_stock(payload), render_guard(payload)
    check("short Chinese line deduped across blocks",
          stock.count(SHORT_ZH) == 2 and guard.count(SHORT_ZH) == 1,
          f"copies {stock.count(SHORT_ZH)} -> {guard.count(SHORT_ZH)}")
    loop = "\n\n".join(["Let me go.", "OK.", "Let me write."] * 9)
    for label, blocks, stays in (("after a loop", ("", context.R1, loop, "Later.", ""), 2),
                                 ("without a loop", ("", context.R1, ""), 3)):
        payload = msgs(*blocks)
        stock, guard = render_stock(payload), render_guard(payload)
        shown = guard.count("</think>")
        check(f"blocks left without reasoning, {label}",
              stock.count("</think>") == len(blocks) and shown == stays,
              f"think blocks {len(blocks)} -> {shown}")
    for label, lower, upper in CASE_FOLD_PAIRS:
        payload = msgs(lower + "\n\n" + upper + "\n\n" + lower)
        stock, guard = render_stock(payload), render_guard(payload)
        copies = guard.count(lower) + guard.count(upper)
        check(f"{label} case variants cut",
              guard != stock and copies == 0,
              f"remaining copies {copies}")
    return ok


def jinja2_check():
    render = jinja2_renderer(os.path.join(ROOT, "templates", "qwen4-chat-template.stock.jinja"), V2)
    ok = True
    for name, payload in cases() + edge_cases():
        guard = render("guard", payload)
        stock = render("stock", payload)
        off = render("guard", payload, trim_repeated_thinking=False)
        cut = leave_out(render("stock", with_cut_v2(payload)))
        same = guard == cut
        ok &= same and off == stock
        print(f"{'ok  ' if same and off == stock else 'FAIL'} {name:44s} "
              f"v2 == stock+cut: {same}   v2(off) == stock: {off == stock}   "
              f"{len(stock)} -> {len(guard)} chars")
    ok &= behavior_checks(lambda payload: render("stock", payload),
                          lambda payload: render("guard", payload))
    return ok


def minja_check(stock_url, v2_url):
    def render(url, payload, **kwargs):
        body = {k: payload[k] for k in ("messages", "tools", "reasoning_effort") if k in payload}
        if kwargs:
            body["chat_template_kwargs"] = kwargs
        req = urllib.request.Request(url.rstrip("/") + "/apply-template",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)["prompt"].replace("\r\n", "\n")

    j2 = jinja2_renderer(os.path.join(ROOT, "templates", "qwen4-chat-template.stock.jinja"), V2)
    ok = True
    for name, payload in cases() + edge_cases():
        j_on = j2("guard", payload).replace("\r\n", "\n")
        m_on = render(v2_url, payload)
        j_off = j2("stock", payload, trim_repeated_thinking=False).replace("\r\n", "\n")
        m_off = render(v2_url, payload, trim_repeated_thinking=False)
        s = render(stock_url, payload)
        parity = m_on == j_on
        off_ok = m_off == j_off and j_off == s
        ok &= parity and off_ok
        print(f"{'ok  ' if parity and off_ok else 'FAIL'} {name:44s} "
              f"minja == jinja2 (on): {parity}   minja(off) == stock: {off_ok}")
    ok &= behavior_checks(lambda payload: render(stock_url, payload),
                          lambda payload: render(v2_url, payload))
    return ok


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "jinja2":
        ok = jinja2_check()
    elif len(sys.argv) == 4 and sys.argv[1] == "minja":
        ok = minja_check(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()