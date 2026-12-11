#!/usr/bin/env python3
"""Sample the model's next turn in the synthetic conversation and count loops.

Each cell is <position>_<family>_<lines> (see context.py). Loops are rare here (a few
percent, and only with a long tail of short lines in the model's own previous thinking),
so this needs many replies; exit_sweep.py shows the same effect exactly, without sampling.

usage: sample.py <outdir> <n> <max_tokens> [cell ...]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import context
from lib import run_cells, summarize

DEFAULT = ["own_gen_0000", "own_gen_0016", "own_gen_0064", "own_gen_0256", "own_gen_1024",
           "own_neutral_0256", "own_uniq_0256", "own_char1_0256", "tool_gen_0256"]

outdir, n, max_tokens = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cells = []
for name in sys.argv[4:] or DEFAULT:
    position, family, lines = name.split("_")
    cells.append((name, context.build(position, family, int(lines))))
run_cells(outdir, cells, n, max_tokens)
print()
summarize(outdir)
