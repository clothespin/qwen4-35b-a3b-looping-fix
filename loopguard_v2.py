#!/usr/bin/env python3
"""Reference implementation of the loop-guard v2 rule (v2.1.0, the one in the Strata packs).

The chat template (templates/qwen4-chat-template.loopguard-v2.jinja) is the deployed
form of this rule; this module mirrors it expression for expression so the template
can be checked against it (repro/test_template_v2.py) and so the rule has a readable
specification. Same rule as loopguard.py's v1 cut, extended:

  * inside a block, a paragraph that repeats (one line, at most 30 words, with a
    letter; case ignored) is dropped; at the second repeat the block is a loop: it is
    cut back to the first occurrence of the paragraph that repeated, and the short
    lines that end the kept part (the loop's seed) are dropped too;
  * across blocks, a short line (one line, at most 8 words, with a letter) that an
    earlier replayed block already holds is not replayed again;
  * a letter is an ASCII letter or a character from U+00C0 up (scripts without letter
    case count), and word counts also work for scripts without spaces: CJK/kana and
    other unspaced non-Latin text count about two characters per word, so a long
    Chinese paragraph is not taken for a short line;
  * v2.1.0 rollback latch: a block the guard cuts by at least a fifth of its words is
    a confirmed loop. Its cut prefix is kept as the point of divergence and every
    later replayed assistant block loses its reasoning entirely. Tool calls, tool
    results and non-reasoning content are never touched (only reasoning is guarded).

`lg_seen` carries the short lines of earlier blocks across calls (the template's `lg`
namespace); pass the same set for every assistant block of one conversation, in
message order.
"""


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
    """Word count for the line-length rules, also for scripts that do not use spaces.

    CJK/kana (U+3000..U+9FFF) count about two characters per word (the larger of
    that and the whitespace word count); other unspaced text (Thai, Lao, Myanmar,
    Khmer, ...) has far more non-ASCII characters than whitespace words and is
    counted the same way. Spaced scripts keep their whitespace word count.
    """
    words = _word_count(text)
    cjk = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff")
    non_latin = sum(1 for ch in text if ch >= "\u00c0")
    if cjk:
        cjk_words = (cjk + 1) // 2
        return cjk_words if cjk_words > words else words
    if non_latin > 16 * words:
        return (non_latin + 1) // 2
    return words


def _is_line(text):
    """One line, containing a letter (ASCII letters and scripts without letter case)."""
    return "\n" not in text and "\x1f" not in text and _has_letter(text)


def guard_v2(reasoning, lg_seen):
    """Cut one replayed thinking block; lg_seen: set of short lines from earlier blocks."""
    blk_seen = set()
    kept, keys = [], []
    repeats = 0
    done = False
    cut = 0
    for para in reasoning.split("\n\n"):
        if done:
            continue
        trimmed = para.strip()
        key = trimmed.lower()
        line = _is_line(trimmed)
        n_words = _n_words(trimmed)
        medium = line and n_words <= 30
        short = line and n_words <= 8
        if medium and key in blk_seen:
            repeats += 1
            if repeats >= 2:
                done = True
                cut = keys.index(key) if key in keys else len(kept)
        elif short and key in lg_seen:
            pass  # filler an earlier block already replayed: drop it
        else:
            if medium:
                blk_seen.add(key)
            if short:
                lg_seen.add(key)
            kept.append(para)
            keys.append(key)
    if done:
        # drop the seed: everything after the last long paragraph of the kept part
        last = -1
        for i, para in enumerate(kept[:cut]):
            s = para.strip()
            if "\n" in s or _n_words(s) > 8:
                last = i
        return "\n\n".join(kept[: last + 1])
    return "\n\n".join(kept)


def confirmed_loop(before, kept):
    """A block the guard cut by at least a fifth of its words is a confirmed loop."""
    return _n_words(kept) * 5 < _n_words(before) * 4


def apply_to_messages(messages):
    """Harness-side form: guard a conversation's assistant reasoning in message order.

    Each block is cut with guard_v2; the first block the guard cuts by at least a
    fifth of its words is a confirmed loop, and every later assistant block loses its
    reasoning entirely (the rollback latch). Only string reasoning is cut; a list of
    content parts is left as it is (the chat template collapses parts before guarding,
    a harness would have to do the same). Content, tool calls and tool messages are
    never modified.
    """
    lg_seen = set()
    out = []
    pruned = False
    for m in messages:
        m = dict(m)
        r = m.get("reasoning_content")
        if m.get("role") == "assistant" and isinstance(r, str) and r:
            if pruned:
                m["reasoning_content"] = ""
            else:
                kept = guard_v2(r, lg_seen)
                if confirmed_loop(r, kept):
                    pruned = True
                m["reasoning_content"] = kept
        out.append(m)
    return out


if __name__ == "__main__":
    import sys
    sys.stdout.write(guard_v2(sys.stdin.read(), set()))