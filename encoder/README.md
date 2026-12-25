# The loop guard for the recommended Qwen4 tokenizer

The recommended Qwen4 tokenizer (`Qwen4Tokenizer`, `trust_remote_code=True`) renders
chat messages in pure Python — `encoding_qwen4.py`'s `Qwen4ChatEncoder` — and its
`tokenizer_config.json` carries no `chat_template` at all. The Jinja template in
`tokenizer-compat/` is "for backward compatibility only". So the guard does not need
a Jinja patch here: it is a small patch to the two encoder files.

- `loopguard-encoder.patch` adds loop guard v2.1.1 to `encoding_qwen4.py` (a
  `guard_v2` function, a `confirmed_loop` check, a `trim_repeated_thinking` knob, and
  the guard in `_render_assistant` right after the reasoning has been collapsed and
  trimmed — the same position the template guard occupies, with one `lg_seen` set
  spanning the conversation's assistant messages in message order) and exposes the
  knob through `apply_chat_template` in `tokenization_qwen4.py`. It is the same rule
  as `templates/qwen4-chat-template.loopguard-v2.jinja` and `loopguard_v2.py`,
  including the v2.1.0 rollback latch: once a replayed block is cut by at least a
  fifth of its words, that block keeps its guarded prefix and every later assistant
  block's reasoning is dropped, think tags included (v2.1.1); content, tool calls and
  tool results are untouched.
  `trim_repeated_thinking=false` turns it off. The rule is script-independent: letters
  in scripts without case, unspaced-script word counts and non-ASCII case folding are
  handled the same way as in the template and `loopguard_v2.py` (see the main README).
- `apply_encoder_loopguard.py <tokenizer-dir> <out-dir>` applies it. The tokenizer
  dir needs `encoding_qwen4.py` and `tokenization_qwen4.py`; `tiktoken.model` and
  `tokenizer_config.json` are copied along when present.

The patch is against revision `c93e56b` of https://huggingface.co/Qwen/Qwen4-35B-A3B:

    encoding_qwen4.py     sha256 65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7
    tokenization_qwen4.py sha256 ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18

Other revisions may need the hunks moved by hand; the script stops instead of writing
a broken result.

Check with `repro/test_encoder_parity.py <tokenizer-dir>` (see the main README):
the guarded encoder renders what the v2 template renders, the guard off renders
what the stock template renders, and the in-encoder guard produces the same token ids
as the stock tokenizer fed messages cut by `loopguard_v2.apply_to_messages`, without the
think tags of the emptied blocks.

Caveats (the main README's section on this route has the full list): GGUF servers
never call the encoder, so they stay on the template route; `encoding_qwen4.py` is
marked "PUBLIC API (stable)", so a guarded copy has to track upstream revisions; the
encoder's reasoning text is a trainable segment, so training with the guard on also
trims the loss target on replayed thinking.