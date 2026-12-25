# Qwen4-35B-A3B thinking loops: cause and a chat-template fix

![Loopguard v2.1](loopguard-v2-diapers.png)

Qwen4-35B-A3B sometimes fills a thinking block with hundreds of short lines and never
ends the block or makes the tool call it keeps announcing:

    Let me go.
    OK.
    Let me write.
    Let me run.
    Writing.
    Let me go.
    ...

Once it has happened, the session stays degraded: most later turns do it again.

**Cause.** The model normally ends its thinking with a short line ("Let me run.") and
closes the block. If its *previous* thinking block had anything after that line, it
tends to continue the same way, and every line it adds makes ending less likely. Agent
harnesses and the Qwen4 chat template send earlier thinking back to the model by
default, so a block with a tail of short lines gives the next block a longer one.

**Fix.** Loop guard v2.1.1 is the current guard: one rule, in two forms, for the two
tokenizers Qwen4 ships.

- **The chat-template tokenizer** (`tokenizer-compat/`, the backward-compatible Jinja
  path used by llama.cpp, Strata and other servers):
  `templates/qwen4-chat-template.loopguard-v2.jinja` is the stock template with the v2
  rule; see *Loop guard v2* below.
- **The recommended `Qwen4Tokenizer`** (pure-Python chat encoder, no Jinja):
  `encoder/loopguard-encoder.patch` adds the same v2 rule to `encoding_qwen4.py`; see
  *In the Qwen4 tokenizer* below.

The first-generation guard (v1: `templates/qwen4-chat-template.loopguard.jinja` and
`loopguard.py`) stays for deployments pinned to it. Served with it, the model looped in
0 of 30 replies on a recorded prompt that loops in 10 of 30 with the guard switched off
(which renders exactly as the stock template), and a loop that had just happened carried
into the next turn 0 of 20 times, against 20 of 20. With v2 the same recorded prompt and
carryover test gave 0 of 30 and 0 of 20 looped, with 5 of 30 and 20 of 20 with it off —
see *Loop guard v2* below.

Tested on one model (Qwen4-35B-A3B) on one machine, over about 1,500 sampled replies,
with two engines and two quantisations: llama.cpp with Unsloth's UD-IQ4_XS GGUF, and
Strata with RadixArk's NVFP4 weights. It is not a fix from Qwen and has not been run
in long live sessions.

## Using the fix

Qwen4 ships two tokenizers: the older backward-compatible one (`tokenizer-compat/`, a
Jinja chat template, the route llama.cpp, Strata and other servers take) and the
recommended `Qwen4Tokenizer` (pure-Python chat encoding, `encoding_qwen4.py` /
`tokenization_qwen4.py`, no Jinja). Loop guard v2 is implemented for both: the template
below for the compat/Jinja route, and the encoder patch for the Qwen4 tokenizer. The
v1 files stay beside them for deployments pinned to v1.

### In the chat template

This is the first-generation template, kept for deployments pinned to it; the current
v2 template is under *Loop guard v2* below (same usage, `-v2` file).

For any server that lets you choose the template. With llama.cpp:

    llama-server -m Qwen4-35B-A3B-<quant>.gguf --jinja \
        --chat-template-file templates/qwen4-chat-template.loopguard.jinja

- **Turning it off:** pass `trim_repeated_thinking=false` as a template argument, for
  example `"chat_template_kwargs": {"trim_repeated_thinking": false}` in a request.
- **A different template version:** `templates/loopguard.patch` is the change, and
  `python3 templates/apply_loopguard.py <stock.jinja> <out.jinja>` applies it.
- **Which stock template this is:** the one embedded in Unsloth's UD-IQ4_XS GGUF
  (SHA-256 `50383841…72dd4e78`), which the Strata pack used here also carries. The
  template now in
  [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  (`tokenizer-compat/chat_template.jinja`, revision `c93e56b`) differs in one block
  and in line endings and renders the same prompts. The script applies to it cleanly
  and the result passes `repro/test_template.py`.
- **Checked on:** llama.cpp's renderer and Python Jinja2 with the settings Hugging Face
  `apply_chat_template` uses. vLLM and transformers use the same Jinja2 setup but were
  not tried.

### Loop guard v2 — one rule for every renderer

`templates/qwen4-chat-template.loopguard-v2.jinja` is the second-generation guard for
the compat/Jinja path: the same base template and the same `trim_repeated_thinking`
knob, with a stronger rule. Inside a block it also cuts back to where a loop's cycle
began and drops the short lines that end the kept part (the loop's seed), so a replayed
block never ends on one cycle of its own loop; across blocks, a short line an earlier
replayed block already holds is not replayed again, so filler like "Let me do it."
appears once in the whole replay. `loopguard_v2.py` is the same rule as a readable
Python reference. The recommended `Qwen4Tokenizer` (pure Python, no Jinja) gets the
same v2 rule from `encoder/loopguard-encoder.patch` — see *In the Qwen4 tokenizer*
below.

v2.1.0 adds the rollback latch for the next-turn replay: a block the guard cuts by at
least a fifth of its words is a confirmed loop. That block's guarded prefix is kept as
the point of divergence, and every later replayed assistant block loses its reasoning,
so a poisoned range cannot build up across turns. Since v2.1.1 such a block is not
rendered at all: the model copied the empty `<think></think>` pairs v2.1.0 left behind
and skipped its own thinking (8 of 8 replies on one recorded session, 0 of 8 with the
pairs left out; no loop recurred either way, in 4 and 5 full replies). Only reasoning
is guarded: content, tool calls and tool results are never touched (tool calls inside
the pruned range stay in the replay with their results). Healthy blocks lose at most
repeated filler, as before. The latch is in the template, `loopguard_v2.py` and the
encoder patch.

v2.1.0 also makes the letter and word rules script-independent and folds Unicode case
for guard keys, so Chinese, Japanese, Thai, Arabic, Hebrew, Devanagari and other
scripts without letter case are guarded and Cyrillic, Greek and accented Latin case
variants match under llama.cpp's minja too; the v1 template and `loopguard.py` carry
the same fix. See *What the rule is* below.

The v2 rule is what the Strata packs have run since 2026-12-12, ported so llama.cpp can
run it too: llama.cpp's minja renderer implements everything the template uses except
`list.index`, and the port replaces that one call with a first-occurrence scan over
the parallel keys list — the same value it computed. Checked with
`repro/test_template.py` and `repro/test_template_v2.py` (the `repro/` cases plus edge
cases for the seed cut, the unit-separator guard, case folding, cross-block filler,
scripts without letter case, non-ASCII case folding and the v2.1.0 latch) and fuzz:
the port renders what the Strata-pack v2 renders on Jinja2, what the stock template
renders with `loopguard_v2`-cut messages, and — on llama.cpp's own renderer (build
13404) — exactly what Jinja2 renders, guard on and off. Served live on llama.cpp
(UD-IQ4_XS, through llama-swap) on the recorded 26K context of the v1 table: looped 0
of 30 with the guard on against 5 of 30 with it off (stock rendering), and the turn
after a fresh loop 0 of 20 against 20 of 20. One file therefore serves llama.cpp,
Strata and anything else that renders Jinja; the v1 files above stay for deployments
pinned to them.

- **Turning it off:** the same knob, `trim_repeated_thinking=false`.
- **A different template version:** `templates/loopguard-v2.patch` is the change from
  the stock template; it applies with `patch -p1` / `git apply` (the same three anchor
  points as the v1 patch).

### In the Qwen4 tokenizer (the recommended route)

The tokenizer Qwen recommends for Qwen4 (`Qwen4Tokenizer`, `trust_remote_code=True`)
does not render chat messages with Jinja: the chat encoding protocol is pure Python in
`encoding_qwen4.py`, and its `tokenizer_config.json` carries no `chat_template` — the
Jinja template in `tokenizer-compat/` is "for backward compatibility only". Guard v2 is
therefore a patch to the two encoder files instead of a template patch:
`encoder/loopguard-encoder.patch`, applied with
`encoder/apply_encoder_loopguard.py <tokenizer-dir> <out-dir>` (the revision and file
hashes it is against are in `encoder/README.md`). It adds the v2 rule (`guard_v2`: the
same rule as the v2 template and `loopguard_v2.py`) and a `trim_repeated_thinking`
knob to `Qwen4ChatEncoder`, applied at the same point as the template guard — after
the reasoning has been collapsed and trimmed, before it is rendered — with one
seen-line set carried across the conversation's assistant messages in message order;
the knob is exposed through `apply_chat_template`.

Checked with `repro/test_encoder_parity.py`: on the `repro/` cases and the v2 edge
cases (plus 300 fuzz conversations), the guarded encoder renders the same prompt string
as the v2 template, the guard off renders what the stock template renders, and — with
tiktoken installed — the guarded tokenizer produces the same token ids as the stock
one fed messages cut by `loopguard_v2.apply_to_messages`.

- **Scope:** this route covers setups that render with the Qwen4 tokenizer
  (transformers, SGLang, or a vendored copy of the two files). GGUF servers —
  llama.cpp's `--jinja`, Strata's `pack/tokenizer/chat_template.jinja` — render the
  Jinja template and never call the encoder, so they stay on the template route.
- **Parity:** Qwen intends the compat template and the encoder to render the same
  string, so a guard on one route only makes the two routes diverge. The v2 template
  patch applies to the current compat template too (above), so keep both guarded or
  neither; `repro/test_encoder_parity.py` is the regression check.
- **Stable API:** `encoding_qwen4.py` is marked "PUBLIC API (stable)". A guarded copy
  is a fork that has to track upstream revisions; the patch records the revision and
  the file hashes it was made against.
- **Training:** the encoder's reasoning text is a trainable segment, so
  `render_tokens_and_labels` with the guard on also trims the loss target on replayed
  thinking — the model is not asked to learn what it is no longer shown.

### In the harness

Where the template is not yours to change (hosted endpoints), apply the v2 rule to the
thinking you send back. `loopguard_v2.py` is the rule as a readable reference (same
rule as the v2 template and the encoder patch):

    from loopguard_v2 import apply_to_messages
    messages = apply_to_messages(messages)

A stock template renders the reasoning this empties as `<think></think>`, which the model
tends to copy. If your harness sees the rendered prompt, leave those blocks out:

    from loopguard_v2 import LEFT_OUT, apply_to_messages, leave_out
    prompt = leave_out(render(apply_to_messages(messages, emptied=LEFT_OUT)))

`loopguard.py` is the original ~20-line v1 rule (`cut`, per block, no cross-block
state), kept for deployments pinned to it.

### What the rule is

Loop guard v2.1.1 works on the thinking blocks replayed to the model, in message order:

- **inside a block**, a paragraph that repeats (one line, at most 30 words, containing a
  letter; matching ignores case) is dropped; at the second repeat the block is a loop:
  it is cut back to where the loop's cycle began (the first occurrence of the paragraph
  that repeated), and the short lines that end the kept part (the loop's seed) are
  dropped too, so a replayed block never ends on one cycle of its own loop;
- **across blocks**, a short line (one line, at most 8 words, containing a letter) that
  an earlier replayed block already holds is not replayed again;
- **after a confirmed loop** (a block the guard cut by at least a fifth of its words),
  that block's guarded prefix is the point of divergence and every later replayed
  block's reasoning is dropped entirely, its think tags with it; content, tool calls and
  tool results are never touched.

The rule is script-independent: "contains a letter" means an ASCII letter or a
character from U+00C0 up (U+2000..U+2FFF punctuation and symbols excluded), so
scripts without letter case count; word counts give CJK/kana (U+3000..U+9FFF) about
two characters per word and do the same for other unspaced non-Latin scripts, while
spaced scripts keep their whitespace word count. This keeps a long Chinese paragraph
from being counted as a single short word. Keys ignore case through a generated
Unicode lowercase table (all simple lowercase mappings; final sigma is canonicalized
to sigma), so Cyrillic, Greek and accented Latin case variants match in llama.cpp's
minja too, not only ASCII case. (minja walks strings as UTF-8 bytes, has no `isalpha`
and lowercases only ASCII, so the template does the counting and script flags with
UTF-8 lead-byte threshold comparisons and folds with a generated replace table; both
agree with Jinja2.)

Healthy blocks lose only repeated filler. The first-generation rule (v1, `loopguard.py`
and `templates/loopguard.patch`) cuts a block at the second time it repeats one of its
own short lines (at most 8 words). In the session this was found in, the v1 rule
touched 2 of the 87 thinking blocks before the loop began and removed 0.1% of their
text.

### What it does not do

- **It cannot stop the first loop.** A template runs before generation, so the block
  being written is out of its reach. If a session tips into a loop, that one block runs
  until a token limit or you stop it. The next turn is clean. A cap on thinking tokens
  would bound that block; none was tested here.
- **It limits what can be copied; it does not make the exit certain again.** See the
  last table below.
- **It only acts on repetition.** A tail of short lines none of which repeats is left
  alone.
- **`preserve_thinking=false` is not a substitute.** The stock template still keeps all
  thinking since the last user message, which in an agent session is where the loop is.

## Why it happens

These numbers are the model's own next-token probabilities, read on llama.cpp with
`repro/exit_sweep.py` in a small synthetic agent conversation (`repro/context.py`). The
current turn's thinking is written up to its exit line and the probability of the
think-end token is read off. One forward pass per number, no sampling.

**The hook.** After its own exit line, the model ends its thinking with probability
0.998. Add lines after the exit line of the *previous* thinking block and that falls:

| Lines added after the previous exit line | loop phrases | neutral sentences | no repeated line | single letters |
|---|---|---|---|---|
| 0 | 0.998 | | | |
| 1 | 0.865 | 0.890 | 0.689 | 0.818 |
| 2 | 0.642 | 0.621 | 0.565 | 0.521 |
| 4 | 0.561 | 0.562 | 0.446 | 0.368 |
| 64 | 0.539 | 0.803 | 0.766 | 0.290 |
| 1,024 | 0.684 | 0.546 | 0.573 | 0.460 |

One line is enough, more lines add little, and the wording hardly matters. Where the
text sits matters completely:

| Where the same text is placed | P(end thinking), all amounts and wordings |
|---|---|
| previous thinking, after its exit line | 0.29–0.89 |
| previous thinking, before its exit line | 0.92–1.00 |
| a tool result the model has just read | 0.98–1.00 |
| the user message | 0.99–1.00 |

So this is not something the model catches by reading. It follows its own example.

**The trap.** With a clean history, lines already written after the exit line in the
*current* block close the exit by themselves:

| Lines already written after the exit line | 0 | 1 | 2 | 4 | 8 | 16 | 64 |
|---|---|---|---|---|---|---|---|
| P(end thinking) | 0.998 | 0.976 | 0.51 | 0.41 | 0.074 | 0.008 | 0.0005 |

**Replay.** The model copies the previous block's tail including its end. When the
current block has copied exactly as many lines as the previous tail had, the exit
reopens: to 0.92 after a 16-line tail, but only to 0.21 after a 64-line one. A short
tail is copied and left; a long one usually overshoots, and the next turn inherits a
longer tail. In the session this was found in, four consecutive turns had 2, 3, 239 and
2,841 repeated lines.

**What the guard changes.** It cuts a replayed tail down to a few lines, so there is
little to copy and the exit reopens almost at once:

| 256 loop lines after the previous exit line | after 8 lines in the current block | after 16 | after 32 |
|---|---|---|---|
| stock template | 0.003 | 0.0003 | 0.0008 |
| loop guard | 0.30 | 0.058 | 0.054 |

The first exit itself stays as leaky as with a short tail (0.34–0.72 for repeating
tails), which is why the guard is described above as limiting the copy.

## Evidence from sampling

A reply counts as looped if its thinking has 40 or more short lines that repeat an
earlier line of the same block (`repro/lib.py`).

**A recorded agent session reproduces the loop.** The last three turns of the session
in which this was found (26,000 tokens, the last thinking block having 239 repeated
lines), replayed as a fresh request:

| | llama.cpp, UD-IQ4_XS | Strata, NVFP4 |
|---|---|---|
| as recorded | 15 of 42 | 48 of 128 |
| last thinking block's repeated lines replaced by neutral sentences | 3 of 12 | 12 of 60 |
| last thinking block removed | 0 of 12 | 0 of 78 |

With neutral sentences in place of the loop lines the model loops on the neutral
sentences, in the middle of an unrelated task; with single letters it writes runs of
single letters. The 260,000-token context the three turns came from is not needed.

**The fix, applied by editing the messages** (Strata, replies interleaved):

| Earlier thinking is | 26K context: looped | on track | 263K context: looped | on track |
|---|---|---|---|---|
| replayed unchanged | 13 of 40 | 26 of 27 | 6 of 30 | 24 of 24 |
| not sent at all | 0 of 40 | 34 of 40 | 0 of 30 | 25 of 30 |
| cut where it starts repeating | 1 of 40 | 38 of 39 | 0 of 30 | 30 of 30 |

"On track" counts, among replies that did not loop, those whose next action was the
obviously right one (re-running a command that had just failed). Sending no thinking
stops the loop too, but about one turn in six the model then does something else
first, such as re-checking things it had already established.

**The fix, as the chat template** (llama.cpp serving the loop-guard template, the same
unmodified messages in both arms, replies interleaved):

| | guard on | guard off (renders as stock) |
|---|---|---|
| recorded 26K context: looped | 0 of 30 | 10 of 30 |
| the turn after a fresh loop: looped | 0 of 20 | 20 of 20 |

For the second row, a reply that looped with the guard off and then made its tool call
was appended to the context with a tool result, and the following turn was sampled.

**Fresh contexts.** With a task that needs no thought the model never looped, whatever
text was planted and wherever (0 of 190). In a synthetic conversation like the one in
`repro/`, with 256 or more short lines planted in the previous thinking, it looped in 7
of 200 replies, each time on whatever had been planted; with 64 or fewer, 0 of 100.
(Those 300 replies used an earlier version of the conversation, with different tool
descriptions and one changed name.)

## Reproducing

The probabilities, on a llama.cpp server running Qwen4-35B-A3B with the stock template
(`Q4_LLAMA` sets its URL, default `http://127.0.0.1:8080`):

    python3 repro/exit_sweep.py dose  my_dose.jsonl
    python3 repro/exit_sweep.py depth my_depth.jsonl

`results/` holds the same sweeps as run for this README, with the guard off
(`exit_dose.jsonl`, `exit_depth.jsonl`) and on (`*_guard.jsonl`).

Sampling, on any OpenAI-compatible server that returns `reasoning_content`
(`Q4_URL`, `Q4_MODEL`). Loops are rare in this small conversation, so use many replies:

    python3 repro/sample.py runs/sample 100 3000 own_gen_0256 own_gen_0000

That the template does what `loopguard.py` does:

    python3 repro/test_template.py jinja2
    python3 repro/test_template.py minja <stock-server-url> <guarded-server-url>

That the v2 template does what `loopguard_v2.py` does:

    python3 repro/test_template_v2.py jinja2
    python3 repro/test_template_v2.py minja <stock-server-url> <v2-server-url>

That the encoder patch does what `loopguard_v2` does, on the recommended tokenizer
route. The tokenizer dir holds Qwen's `encoding_qwen4.py` and `tokenization_qwen4.py`
plus, for the token-level checks, `tiktoken.model` and `tokenizer_config.json`;
tiktoken must be installed:

    python3 repro/test_encoder_parity.py <qwen4-tokenizer-dir>

## Limits of what is shown here

- One model, two quantisations, two engines, one machine. Other Qwen4 sizes and earlier
  Qwen releases that share the template default were not tested.
- How often a healthy session produces its first extra lines on its own was not
  measured; the recorded session did so after about 250,000 tokens.
- One result is unexplained: in the recorded context, moving the loop text into the
  tool result the model had just read still produced loops in 5 of 20 replies on
  Strata, although in the synthetic conversation a tool result has no effect on the
  exit probability.
- The probabilities come from llama.cpp only, because the measurement needs a raw
  completion endpoint.
- The guard was tested on recorded and synthetic prompts, not in long live sessions.

## Not in this repository

The recorded session, its replies and the prompts rebuilt from it. They contain private
project details; everything derived from them appears here only as counts.

## License

Apache-2.0, the license of Qwen4-35B-A3B, whose chat template is included and modified
here. See `LICENSE` and `NOTICE`.
