"""Checks the guard with made-up temperatures, without load on the card.   python3 tests/gpu_guard_test.py"""
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gpu_guard as z

COUNT = "import time\nfor i in range(30): time.sleep(0.1)"


def run(temperatures, command):
    """Each sensor reading takes the next temperature, the last one stays."""
    t = list(temperatures)
    a = time.monotonic()
    return z.guard(command, lambda: t.pop(0) if len(t) > 1 else t[0]), time.monotonic() - a


r, s = run([60], [sys.executable, "-c", COUNT])
assert r == 0 and s < 4, (r, s)
r, s = run([60] * 6 + [94] + [60], [sys.executable, "-c", COUNT])  # a short spike does not pause
assert r == 0 and s < 4, (r, s)
r, s = run([90] * 8 + [88, 86, 84, 82, 80, 78, 76, 74, 60], [sys.executable, "-c", COUNT])  # pause, then run to the end
assert r == 0 and s > 4.5, (r, s)
r, s = run([101], ["sleep", "20"])  # stop
assert r == 128 + signal.SIGTERM and s < 4, (r, s)
r, s = run([101], ["bash", "-c", "trap '' TERM; sleep 32.7 & wait; wait"])  # descendants of a stopped program too
assert s < 15 and subprocess.run(["pgrep", "-xf", "sleep 32.7"], capture_output=True).returncode == 1, (r, s)
class Sensor:
    values = iter(["90000", None, "91000"])
    def read_text(self):
        if (v := next(self.values, None)) is None: raise OSError
        return v
temp = z.reader(Sensor())
assert [temp() for _ in range(4)] == [90, 90, 91, 91]  # a failed reading repeats the last one
assert [temp() for _ in range(40)][-1] >= z.STOP  # a dead sensor stops the program
r, _ = run([60], [sys.executable, "-c", "raise SystemExit(7)"])
assert r == 7, r
# descendants must stop too, and a killed guard must not leave the program unwatched
p = subprocess.Popen(["bash", "-c", "sleep 30 & sleep 30"])
time.sleep(0.3)
z.send(z.tree(p.pid), signal.SIGSTOP)
time.sleep(0.1)
states = [open(f"/proc/{x}/stat").read().rsplit(")", 1)[1].split()[0] for x in z.tree(p.pid)]
assert len(states) == 3 and set(states) == {"T"}, states
z.send(z.tree(p.pid), signal.SIGKILL)
p = subprocess.Popen([sys.executable, z.__file__, "sleep", "31.7"])
time.sleep(0.5)
assert z.sensor() is None or subprocess.run(["pgrep", "-xf", "sleep 31.7"], capture_output=True).returncode == 0
p.kill()
time.sleep(0.3)
assert subprocess.run(["pgrep", "-xf", "sleep 31.7"], capture_output=True).returncode == 1
print("guard: all checks passed")
