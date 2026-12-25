# Changelog

Notable changes to the Qwen4-35B-A3B thinking-loop guard. Versions name the guard
rule (v1, v2); file names and the `trim_repeated_thinking` knob are the same across
them. The README has the full description of each rule.

## v2.1.1 — 2026-12-25

After a confirmed loop, the emptied thinking blocks are left out of the prompt instead of
being rendered empty. What is cut does not change.

### Fixed

- The rollback latch rendered every later block as `<think></think>`. The model copies
  that as it copies a loop's tail: it closed its own thinking at once and answered
  without any. A block the guard leaves without reasoning is now not rendered at all,
  tags included, in `templates/qwen4-chat-template.loopguard-v2.jinja` (and
  `templates/loopguard-v2.patch`) and in the encoder patch. This covers later assistant
  turns that came without reasoning too. Blocks before a confirmed loop render as before,
  empty ones included, and so does everything with `trim_repeated_thinking=false`.
- `loopguard_v2.py`: a harness that only controls the messages cannot leave a block out,
  so `apply_to_messages(messages)` still empties it. One that sees the rendered prompt
  can pass `emptied=LEFT_OUT` and call `leave_out(prompt)`.

Measured on one recorded session (the turn after its loops, a 7,100-token prompt, herbert
with RadixArk's NVFP4 weights): the reply began without thinking in 8 of 8 samples with
the blocks empty and in 0 of 8 with them left out. In full replies no loop recurred either
way (0 of 4 and 0 of 5); with the guard off the same prompt looped 2 of 2 times.

The same session carried on with the blocks left out, each reply sent back for the next
turn: in 7 turns with real command output the model ended its thinking by itself every
time (at most 1,295 words). In an earlier run of 5 turns with canned command output that
did not match the commands, 4 ended by themselves and one was cut off by the test's
4,000-token limit; the turn after it ended normally. One session, one engine; not yet
used in long live sessions.

### Checked

- `repro/test_template_v2.py` on Jinja2 and on llama.cpp's minja (build 13710), and
  `repro/test_encoder_parity.py` with token ids, with cases for turns without reasoning
  before and after a loop.

## v2.1.0 — 2026-12-22

An update to the v2 guard: a rollback latch prunes the rest of the replayed reasoning
after a confirmed loop, the letter and word rules now work in scripts without letter
case, and guard keys use Unicode case folding (so Cyrillic, Greek and accented Latin
case variants match under llama.cpp's minja too).

### Changed

- Rollback latch, in `templates/qwen4-chat-template.loopguard-v2.jinja` (and
  `templates/loopguard-v2.patch`), `loopguard_v2.py` and the encoder patch: a block the
  guard cuts by more than a fifth of its words (`kept_words * 5 < before_words * 4`)
  is a confirmed loop. Its guarded prefix is the point of divergence; every later
  replayed assistant block renders its reasoning empty (`<think></think>`). Content,
  tool calls and tool results are never modified — tool calls inside the pruned range
  stay in the replay with their results.
- `loopguard_v2.py`: `confirmed_loop()` and the latch in `apply_to_messages()`.
- Encoder: `confirmed_loop()` and `prune_state` passed through `encode()` /
  `_render_assistant()`.
- Tests: three latch cases added to `repro/test_template_v2.py` (confirmed loop drops
  later reasoning; mild trim does not drop later blocks; tool-result content is never
  guarded); `repro/test_encoder_parity.py` covers them too.
- Tests: non-English fixtures (`zh`, `ja`, `ko`, `ar`, `he`, `th`, `hi`, with English and
  Russian controls; a long Chinese paragraph kept in both blocks; a short Chinese line
  deduped across blocks), plus case-folding fixtures (Russian, Greek final sigma,
  accented Latin, Latin Extended Additional, circled letters, Cyrillic Extended-B,
  fullwidth Latin and Deseret) added to `repro/test_template_v2.py` and, through the
  shared edge cases, `repro/test_encoder_parity.py`; `repro/test_template.py` also
  checks the v1 rule on short and long Chinese lines and Russian/Greek case variants.
- README and `encoder/README.md` updated for v2.1.0.

### Fixed

- A confirmed loop no longer leaves the rest of its block and later replayed blocks in
  context, so a poisoned range cannot build up across turns.
- The guard is script-independent and no longer inert on paragraphs in scripts without
  letter case (Chinese, Japanese, Korean, Arabic, Hebrew, Thai, Devanagari, ...), and
  works for non-ASCII cased scripts under llama.cpp's minja too: a letter is now an
  ASCII letter or a character from U+00C0 up (U+2000..U+2FFF punctuation/symbols
  excluded) instead of `key != key.upper()`, and word counts count CJK/kana (and other
  unspaced non-Latin text) at about two characters per word, so a long Chinese
  paragraph is not taken for a short line. Case is folded for guard keys with a
  generated Unicode lowercase table (all simple lowercase mappings, final sigma
  canonicalized to sigma), so Cyrillic, Greek and accented Latin case variants match
  under llama.cpp's minja too instead of only ASCII case. Same fix in the v2 and v1
  templates/patches, `loopguard_v2.py`, `loopguard.py` and the encoder patch. Because
  minja walks strings as UTF-8 bytes, has no `isalpha` and lowercases only ASCII, the
  template implements the counts and script flags with UTF-8 lead-byte threshold
  comparisons and the folding with a generated replace table, matching Jinja2 exactly.

## v2 — 2026-12-20

The second-generation guard: a stronger rule, one template for every renderer, and
the recommended `Qwen4Tokenizer` route alongside the compat Jinja template.

### Added

- `templates/qwen4-chat-template.loopguard-v2.jinja` and `templates/loopguard-v2.patch`:
  the v2 rule. Inside a block, a repeated medium line (one line, at most 30 words,
  with a letter; case ignored) is dropped, and at the second repeat the block is cut
  back to where its cycle began (the first occurrence of the paragraph that repeated)
  with the short lines ending the kept part (the loop's seed) dropped too. Across
  blocks, a short line (one line, at most 8 words, with a letter) that an earlier
  replayed block already holds is not replayed again.
- The template ported to llama.cpp's minja renderer: the one `list.index` call is
  replaced by a first-occurrence scan, so the same file serves llama.cpp, Strata and
  anything else that renders Jinja.
- `loopguard_v2.py`: the v2 rule as a readable Python reference and the harness-side
  `apply_to_messages()`.
- Loop guard for the recommended `Qwen4Tokenizer` (pure-Python encoder, no Jinja):
  `encoder/loopguard-encoder.patch` and `encoder/apply_encoder_loopguard.py`, the v2
  rule in `encoding_qwen4.py` (`guard_v2`, with the seen-line set shared across the
  conversation's assistant messages) and the `trim_repeated_thinking` knob through
  `tokenization_qwen4.py`'s `apply_chat_template`.
- Tests: `repro/test_template_v2.py` (v2 template == stock + `loopguard_v2`-cut
  messages, Jinja2 and minja) and `repro/test_encoder_parity.py` (guarded encoder ==
  v2 template / `loopguard_v2`, render and token IDs).
- README: usage for both tokenizers (the `tokenizer-compat/` Jinja template and the
  recommended `Qwen4Tokenizer` encoder), the v2 rule and live sampling of the v2
  template on the recorded 26K context (0 of 30 vs 5 of 30 looped; the turn after a
  fresh loop 0 of 20 vs 20 of 20), and the `loopguard-v2-diapers.png` splash.

### Changed

- The encoder patch applies the v2 rule in place of v1's `trim_repeats`.
- README and encoder documentation describe v2 and both tokenizer routes; the v1
  template, `loopguard.py` and their patches remain for deployments pinned to v1.

## v1 — 2026-12-10

The first-generation guard: the stock Qwen4 template plus a 33-line cut, the harness
rule, and the reproducer behind the README.

### Added

- `templates/qwen4-chat-template.loopguard.jinja`, `templates/loopguard.patch` and
  `templates/apply_loopguard.py`: a replayed thinking block is cut off at the second
  time it repeats one of its own short lines (one line, at most 8 words, with a
  letter; case ignored).
- `loopguard.py`: the same rule for a harness that cannot change the template.
- `repro/` — the synthetic agent conversation, exit-probability sweeps, sampling
  harness and template conformance test; `results/` — the exit sweeps with the guard
  off and on.
- README: cause (the previous thinking block's tail sets up the next loop), evidence
  and limits; `NOTICE` and `LICENSE`.
