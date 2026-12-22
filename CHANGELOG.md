# Changelog

Notable changes to the Qwen4-35B-A3B thinking-loop guard. Versions name the guard
rule (v1, v2); file names and the `trim_repeated_thinking` knob are the same across
them. The README has the full description of each rule.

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
