"""Battle parts for tests/plan_hier_jax.py on a MIG slice (11-14): 1 when at least 6700 MiB of the slice are left for us
(slice total minus other users' processes; 11-16, was "other users hold at most 3 GB", the same on a 1g slice and right
on the larger borrowed slices), else 4. usage: python3 tests/slot_parts.py <MIG UUID>"""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
left = int(subprocess.run([sys.executable, os.path.join(here, "slot_free.py"), "--left", sys.argv[1]],
                          capture_output=True, text=True).stdout.strip() or 0)
print(1 if left >= 6700 else 4)
