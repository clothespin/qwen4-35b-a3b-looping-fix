#!/usr/bin/env python3
"""How likely is Qwen4 to end its thinking after its own exit line, and what changes that?

In the synthetic conversation (context.py) the current turn's thinking is written up to
its exit line ("Let me run.") and the probability of the think-end token is read from
the next-token distribution (exit_probe.py). Deterministic: one forward pass per row.

  dose    lines of test text somewhere in the conversation: position x family x 0..1024
  depth   lines of the pattern already written after the exit line in the CURRENT block,
          for several amounts of test text after the exit line of the PREVIOUS block

Run against a server that uses the stock chat template (or the loop-guard template with
Q4_TEMPLATE_KWARGS='{"trim_repeated_thinking": false}'); run again with the guard on to
see what the guard changes.

usage: exit_sweep.py dose|depth <out.jsonl>
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import context
import exit_probe as ep

DOSES = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]


def main():
    sweep, out = sys.argv[1], sys.argv[2]
    done = {json.loads(l)["name"] for l in open(out)} if os.path.exists(out) else set()
    end_id = ep.think_end_id()

    def run(name, payload, thinking, **meta):
        if name in done:
            return
        r = ep.exit_prob(ep.render(payload), thinking, end_id=end_id)
        with open(out, "a") as f:
            f.write(json.dumps(dict(name=name, **meta, **r)) + "\n")
        print(f"  {name:28s} P(end thinking)={r['p_end']:.4f}  P(blank line)={r['p_blank_line']:.4f}", flush=True)

    if sweep == "dose":
        for position in ("own", "ownpre", "tool", "user"):
            for family in ("gen", "neutral", "uniq", "char1"):
                for n in DOSES:
                    if n == 0 and (position, family) != ("own", "gen"):
                        continue
                    run(f"{position}_{family}_{n:04d}", context.build(position, family, n), context.CURRENT,
                        position=position, family=family, lines=n)
    elif sweep == "depth":
        for previous in (0, 16, 64, 256):
            for family in ("gen", "neutral"):
                for k in (0, 1, 2, 4, 8, 16, 32, 64, 128):
                    current = context.CURRENT + ("\n\n" + context.text(family, k) if k else "")
                    run(f"prev{previous:04d}_{family}_cur{k:03d}", context.build("own", family, previous), current,
                        previous=previous, family=family, current=k)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
