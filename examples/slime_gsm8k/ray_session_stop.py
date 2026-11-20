"""Stop the Ray processes of one attempt: those of this user whose command line names RAY_TMPDIR.

Usage: ray_session_stop.py RAY_TMPDIR. `ray stop` would stop every Ray process of the user on the node; this
touches no other session. TERM first, KILL after 20 s.
"""
import os
import sys

import psutil


def main() -> int:
    marker = sys.argv[1]
    if not marker.startswith("/tmp/ray-"):
        print(f"ray_session_stop: refusing marker {marker!r}")
        return 2
    mine, own = [], os.getpid()
    for proc in psutil.process_iter(["pid", "uids", "cmdline"]):
        try:
            if proc.info["uids"].real != os.getuid() or proc.info["pid"] == own:
                continue
            if any(marker in part for part in proc.info["cmdline"] or []):
                mine.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    for proc in mine:
        try:
            proc.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(mine, timeout=20)
    for proc in alive:
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
    print(f"ray_session_stop: {len(mine)} processes of {marker} stopped ({len(alive)} needed KILL)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
