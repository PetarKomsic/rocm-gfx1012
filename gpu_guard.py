#!/usr/bin/env python3
"""Runs a program and protects the card from heat meanwhile. Needs no sudo. Used by ./run.sh.

    gpu_guard.py command [options]...

from 85 C  the program is paused until the chip is down to 72 C, then it continues
from 100 C the program is stopped (the critical limit of the card is 105 C)

Uses the average of 2 seconds. Pauses cannot prevent spikes of a fraction of a second (measured up to 94 C),
only a lower power limit can reduce them: sudo ./power-limit.sh 90
"""
import ctypes
import glob
import os
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

HOT, COOL, STOP = 85, 72, 100
STEP, WINDOW = 0.25, 8  # one reading every 0.25 s, average of the last 8
NAVI14 = {"0x7340", "0x7341", "0x7347", "0x734f"}


def sensor():
    """Hotspot (temp2) of the first Navi 14 card."""
    for d in sorted(glob.glob("/sys/class/drm/card?/device")):  # without connectors (card1-DP-1)
        if Path(d, "device").read_text().strip() in NAVI14:
            for t in glob.glob(d + "/hwmon/hwmon*/temp2_input"):
                return Path(t)


def tree(pid):
    """The process and all of its descendants."""
    children = []
    for f in glob.glob(f"/proc/{pid}/task/*/children"):
        try:
            children += Path(f).read_text().split()
        except OSError:  # the thread has ended meanwhile
            pass
    return [pid, *(x for c in children for x in tree(int(c)))]


def send(pids, sig):
    for p in pids:
        try:
            os.kill(p, sig)
        except ProcessLookupError:
            pass


def reader(f):
    """Reads the sensor in C. A failed reading repeats the last one, after 10 s of failures the program is stopped."""
    last, failed = 0, 0

    def temp():
        nonlocal last, failed
        try:
            last, failed = int(f.read_text()) // 1000, 0
        except OSError:
            failed += 1
            if failed * STEP >= 10:
                last = 999
        return last
    return temp


def guard(command, temp):
    libc = ctypes.CDLL(None)
    # if the guard dies, the program must not go on unwatched or stay paused forever
    child = subprocess.Popen(command, preexec_fn=lambda: libc.prctl(1, signal.SIGKILL))
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the program gets Ctrl-C from the terminal itself
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, lambda n, _: [send(tree(child.pid), x) for x in (signal.SIGCONT, n)])
    highest, pauses, paused, start = 0, 0, 0.0, time.monotonic()
    recent = deque(maxlen=WINDOW)

    while child.poll() is None:
        recent.append(temp())
        highest = max(highest, recent[-1])
        t = sum(recent) / len(recent) if len(recent) == WINDOW else 0
        if t >= STOP:
            print(f"[guard] {t:.0f} C: stopping the program", file=sys.stderr)
            pids = tree(child.pid)  # listed now: once the program ends, its descendants cannot be found
            send(pids, signal.SIGTERM)
            try:
                child.wait(10)
            except subprocess.TimeoutExpired:
                pass
            send(pids, signal.SIGKILL)
        elif t >= HOT:
            if not pauses:
                print(f"[guard] {t:.0f} C: program paused until the card is down to {COOL} C (later pauses are silent)", file=sys.stderr)
            pauses += 1
            a = time.monotonic()
            send(tree(child.pid), signal.SIGSTOP)
            while COOL < (t := temp()) < 999:
                highest = max(highest, t)
                time.sleep(STEP)
            send(tree(child.pid), signal.SIGCONT)
            paused += time.monotonic() - a
            recent.clear()
        try:
            child.wait(STEP)
        except subprocess.TimeoutExpired:
            pass
    total = time.monotonic() - start
    print(f"[guard] max {highest} C, pauses {pauses}, {paused / total:.0%} of the time", file=sys.stderr)
    return child.returncode if child.returncode >= 0 else 128 - child.returncode


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    f = sensor()
    if not f:
        print("[guard] no temperature sensor found, running without protection", file=sys.stderr)
        os.execvp(sys.argv[1], sys.argv[1:])
    sys.exit(guard(sys.argv[1:], reader(f)))
