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
import sys


def _is_letter(ch):
    """An ASCII letter, or a character from U+00C0 up (outside U+2000..U+2FFF punctuation)."""
    if ch > "\xbf":
        return not ("\u2000" <= ch <= "\u2fff")
    return "a" <= ch <= "z" or "A" <= ch <= "Z"


def _has_letter(text):
    return any(_is_letter(ch) for ch in text)


def _word_count(text):
    """Words separated by ASCII whitespace (same units as the chat template)."""
    words, in_word = 0, False
    for ch in text:
        if ch in " \n\t\r\x0b\x0c\x1c\x1d\x1e\x1f":
            in_word = False
        elif not in_word:
            words += 1
            in_word = True
    return words


def _n_words(text):
    """Word count for the line-length rules, also for scripts that do not use spaces."""
    words = _word_count(text)
    cjk = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff")
    non_latin = sum(1 for ch in text if ch >= "\u00c0")
    if cjk:
        cjk_words = (cjk + 1) // 2
        return cjk_words if cjk_words > words else words
    if non_latin > 16 * words:
        return (non_latin + 1) // 2
    return words


def is_short_line(paragraph):
    """A paragraph on a single line, of at most 8 words, that contains a letter."""
    s = paragraph.strip()
    return "\n" not in s and _n_words(s) <= 8 and _has_letter(s)


def cut(thinking, nth=2):
    """Drop everything from the nth time the block repeats one of its own short lines.

    Paragraphs are separated by blank lines; matching ignores case. Lines in scripts
    without letter case (Chinese, Japanese, Arabic, ...) count too, with unspaced-script
    characters counted at about two per word. A healthy block is almost always
    returned unchanged.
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
