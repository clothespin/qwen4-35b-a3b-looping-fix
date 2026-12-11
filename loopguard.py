#!/usr/bin/env python3
"""Harness-side loop guard for Qwen4 thinking that is replayed to the model.

Qwen4 copies whatever short lines followed the last line of its previous thinking
block. A replayed block that has started repeating itself therefore makes the next
block loop. `cut` removes the part of a block from where it starts repeating; apply it
to every earlier assistant turn's thinking before sending the conversation back.

It is the same rule as templates/qwen4-chat-template.loopguard.jinja, for setups where
the chat template is not under your control.

    from loopguard import cut
    for m in messages:
        if m["role"] == "assistant" and m.get("reasoning_content"):
            m["reasoning_content"] = cut(m["reasoning_content"])

usage as a filter: loopguard.py < thinking.txt > trimmed.txt
"""
import re
import sys

_LETTER = re.compile(r"[A-Za-z]")


def is_short_line(paragraph):
    """A paragraph on a single line, of at most 8 words, that contains a letter."""
    s = paragraph.strip()
    return "\n" not in s and len(s.split()) <= 8 and bool(_LETTER.search(s))


def cut(thinking, nth=2):
    """Drop everything from the nth time the block repeats one of its own short lines.

    Paragraphs are separated by blank lines; matching ignores case. A healthy block is
    almost always returned unchanged.
    """
    kept, seen, repeats = [], set(), 0
    for paragraph in thinking.split("\n\n"):
        if is_short_line(paragraph):
            key = paragraph.strip().lower()
            if key in seen:
                repeats += 1
                if repeats >= nth:
                    break
            seen.add(key)
        kept.append(paragraph)
    return "\n\n".join(kept)


if __name__ == "__main__":
    sys.stdout.write(cut(sys.stdin.read()))
