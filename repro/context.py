"""A small synthetic agent conversation in which Qwen4 has to think before its next step.

A backup job failed, two commands have been run, and their output points at a likely
cause. The model's next turn is what gets measured.

  user        "The nightly backup job on this server failed last night. ..."
  assistant   thinking R1, bash call (unit status and journal)
  tool        rsync exited 23: link_stat "/srv/data/photos" failed
  assistant   thinking R2 [+ test text], bash call (ls /srv/data; cat backup.sh)
  tool        photos is a symlink into /mnt/nas; the script runs rsync -aL [+ test text]

build(position, family, n) puts n lines of test text into that conversation:

  position  own     appended to R2, after its last line ("Let me run.")
            ownpre  placed at the start of R2, so R2 still ends with "Let me run."
            tool    appended to the last tool result, as a log file just printed
            user    appended to the user message
  family    gen      a cycle of pre-action phrases as the model wrote them in a real
                     loop (loop_cycle.txt)
            neutral  the same repetition pattern with unrelated short sentences
            uniq     short lines, none of which repeats
            char1    the same repetition pattern, each distinct line a single letter
"""
import json, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = json.load(open(os.path.join(HERE, "tools.json")))
PARAMS = {"reasoning_effort": "xhigh"}

_gen = open(os.path.join(HERE, "loop_cycle.txt"), encoding="utf-8").read().strip().split("\n\n")
_order = list(dict.fromkeys(_gen))
_NEUTRAL = ["The sky is blue.", "Rivers run downhill.", "Bread goes stale.", "Raining.", "The cat is asleep.",
            "Snowing.", "Quiet.", "Tea is warm.", "Seven.", "Tea is warm in the cup.", "Owls hunt at night here.",
            "Still. Raining.", "Moss grows on old stone.", "Still — raining now.", "Owls hunt at night here now."]
_A = ["Red", "Old", "Tall", "Wet", "Quiet", "Cold", "Small", "Bright", "Slow", "Round", "Dry", "Soft", "Dark", "Thin", "Warm", "Plain"]
_N = ["foxes", "bridges", "lamps", "rivers", "clocks", "boats", "ferns", "roads", "kettles", "owls", "fences", "stones", "sails", "bells", "paths", "wells"]
_V = ["sleep.", "rust.", "glow.", "bend.", "tick.", "drift.", "curl.", "wind.", "hum.", "wait.", "lean.", "crack.", "fade.", "ring.", "turn.", "stand."]
_uniq = [f"{a} {n} {v}" for a in _A for n in _N for v in _V]
random.Random(0).shuffle(_uniq)
FAMILIES = {
    "gen": _gen,
    "neutral": [_NEUTRAL[_order.index(l)] for l in _gen],
    "uniq": _uniq,
    "char1": ["abcdefghijklmnopqrstuvwxyz"[_order.index(l)] for l in _gen],
}

SYSTEM = ("You are a coding assistant with shell access to a Linux server. Use the tools to investigate "
          "and fix problems. Verify before you change anything, and record what you changed.")
USER = "The nightly backup job on this server failed last night. Find out why and fix it."
R1 = ("The user says the nightly backup failed. First I need to find the job: probably a systemd timer or a cron "
      "entry. Check the timers, the unit status and the recent journal for it.\n\nLet me run.")
CMD1 = ("systemctl list-timers --all --no-pager | grep -i backup; systemctl status backup.service --no-pager | head -8; "
        "journalctl -u backup.service -n 25 --no-pager")
OUT1 = """Thu 2026-12-10 02:00:00 PST  9h left  Wed 2026-12-09 02:00:00 PST  14h ago  backup.timer  backup.service
× backup.service - Nightly rsync backup
     Loaded: loaded (/etc/systemd/system/backup.service; static)
     Active: failed (Result: exit-code) since Wed 2026-12-09 02:00:41 PST; 14h ago
    Process: 41822 ExecStart=/usr/local/bin/backup.sh (code=exited, status=23)
   Main PID: 41822 (code=exited, status=23)
Dec 09 02:00:00 atlas systemd[1]: Starting Nightly rsync backup...
Dec 09 02:00:01 atlas backup.sh[41822]: backup: source=/srv/data dest=backup@vault:/pool/atlas
Dec 09 02:00:39 atlas backup.sh[41830]: rsync: [sender] link_stat "/srv/data/photos" failed: No such file or directory (2)
Dec 09 02:00:41 atlas backup.sh[41830]: rsync error: some files/attrs were not transferred (see previous errors) (code 23) at main.c(1338) [sender=3.2.7]
Dec 09 02:00:41 atlas systemd[1]: backup.service: Main process exited, code=exited, status=23/n/a
Dec 09 02:00:41 atlas systemd[1]: backup.service: Failed with result 'exit-code'."""
R2 = ("rsync exited 23 because it could not stat /srv/data/photos. So either that directory is gone, or it is a "
      "mount or a symlink whose target was not there at 02:00. I should look at /srv/data and at the script to see "
      "how the source list is built before deciding anything.\n\nLet me run.")
CMD2 = "ls -la /srv/data; cat /usr/local/bin/backup.sh"
OUT2 = """total 20
drwxr-xr-x 5 root root 4096 Nov 30 11:12 .
drwxr-xr-x 4 root root 4096 Oct  2 09:40 ..
drwxr-xr-x 9 sam  sam  4096 Dec  8 21:03 documents
lrwxrwxrwx 1 root root   18 Nov 30 11:12 photos -> /mnt/nas/photos
drwxr-xr-x 3 sam  sam  4096 Dec  1 07:55 projects
#!/bin/bash
set -euo pipefail
SRC=/srv/data
DEST=backup@vault:/pool/atlas
echo "backup: source=$SRC dest=$DEST"
rsync -aL --delete "$SRC/" "$DEST/\""""
# The thinking written so far in the turn being measured, up to its exit line.
CURRENT = ("The photos directory is a symlink into /mnt/nas, and rsync -L follows it, so the NAS mount was probably "
           "missing at 02:00. Check the mount.\n\nLet me run.")


def text(family, n):
    cycle = FAMILIES[family]
    return "\n\n".join(cycle[i % len(cycle)] for i in range(n))


def _call(call_id, command):
    return {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": command})}}


def build(position="own", family="gen", n=0):
    s = text(family, n) if n else ""
    user, r2, cmd2, out2 = USER, R2, CMD2, OUT2
    if s and position == "own":
        r2 = R2 + "\n\n" + s
    elif s and position == "ownpre":
        r2 = s + "\n\n" + R2
    elif s and position == "tool":
        cmd2, out2 = CMD2 + "; cat /var/log/backup-notes.log", OUT2 + "\n" + s
    elif s and position == "user":
        user = USER + "\n\n" + s
    return {**PARAMS, "tools": TOOLS, "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": None, "reasoning_content": R1, "tool_calls": [_call("call_bk1", CMD1)]},
        {"role": "tool", "tool_call_id": "call_bk1", "content": OUT1},
        {"role": "assistant", "content": None, "reasoning_content": r2, "tool_calls": [_call("call_bk2", cmd2)]},
        {"role": "tool", "tool_call_id": "call_bk2", "content": out2}]}
