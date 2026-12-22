#!/usr/bin/env python3
"""Add the loop guard to the Qwen4 tokenizer's Python chat encoder.

The recommended Qwen4 tokenizer (Qwen4Tokenizer, trust_remote_code=True) renders chat
messages in pure Python (encoding_qwen4.py), not Jinja; the Jinja template in
tokenizer-compat/ is "for backward compatibility only". This applies the loop-guard
v2.1.0 rule (templates/qwen4-chat-template.loopguard-v2.jinja, loopguard_v2.py) to the
two encoder files instead of to a template.

The patch is against revision c93e56b of Qwen/Qwen4-35B-A3B (file sha256s in
encoder/README.md). Hunks are placed by context; if any of them is missing or
ambiguous the script stops without writing anything. Other revisions may need the
hunks moved by hand.

usage: apply_encoder_loopguard.py <tokenizer-dir> <out-dir>

The tokenizer dir needs encoding_qwen4.py and tokenization_qwen4.py; tiktoken.model
and tokenizer_config.json are copied along when present, so the out dir also works as
a tokenizer dir for repro/test_encoder_parity.py's token-level check.
"""
import hashlib
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PATCH = os.path.join(HERE, "loopguard-encoder.patch")
REQUIRED = ["encoding_qwen4.py", "tokenization_qwen4.py"]
OPTIONAL = ["tiktoken.model", "tokenizer_config.json"]


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    for name in REQUIRED:
        if not os.path.isfile(os.path.join(src, name)):
            sys.exit(f"missing {name} in {src}")
    os.makedirs(dst, exist_ok=True)
    for name in REQUIRED + OPTIONAL:
        s = os.path.join(src, name)
        if os.path.isfile(s):
            shutil.copyfile(s, os.path.join(dst, name))

    for name in REQUIRED:
        text = open(os.path.join(dst, name), encoding="utf-8", newline="").read()
        if "trim_repeats" in text or "trim_repeated_thinking" in text:
            sys.exit(f"{name} already has the loop guard")

    # One source for the change: the patch file itself, applied by patch(1).
    cmd = ["patch", "-p1", "-i", PATCH]
    check = subprocess.run(cmd + ["--dry-run"], cwd=dst, capture_output=True, text=True)
    if check.returncode != 0:
        sys.exit("the patch does not apply to these files (a different template "
                 "version, or the guard is already there):\n" + check.stderr)
    run = subprocess.run(cmd, cwd=dst, capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit("the patch failed to apply:\n" + run.stderr)

    for name in REQUIRED:
        path = os.path.join(dst, name)
        with open(path, encoding="utf-8") as f:
            compile(f.read(), path, "exec")  # syntax check, no bytecode written
        text = open(path, encoding="utf-8", newline="").read()
        # the encoder carries the guard function and the knob; the tokenizer only
        # passes the knob through to the encoder
        need = ["guard_v2", "trim_repeated_thinking"] if name == "encoding_qwen4.py" \
            else ["trim_repeated_thinking"]
        if any(marker not in text for marker in need):
            sys.exit(f"{name} applied but does not contain the guard")
    for label in REQUIRED:
        path = os.path.join(dst, label)
        print(label, hashlib.sha256(open(path, "rb").read()).hexdigest(), path)


if __name__ == "__main__":
    main()