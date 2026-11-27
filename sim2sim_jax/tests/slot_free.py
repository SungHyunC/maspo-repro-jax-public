"""MiB held by other users' processes on a MIG slice (11-15), or with --left the MiB left for us on it: the slice's total
memory minus the other users' share (11-16, borrowed 3g / 2g slices are used beside other users while memory is left).
Takes the full MIG UUID (as $SLOT_GPU holds it). usage: python3 tests/slot_free.py [--left] <MIG UUID>"""
import re
import subprocess
import sys

left = "--left" in sys.argv[1:]
uuid = [a for a in sys.argv[1:] if a != "--left"][0]
run = lambda *a: subprocess.run(list(a), capture_output=True, text=True).stdout
gi = dict(zip(re.findall(r"UUID: (MIG-[0-9a-f-]+)", run("nvidia-smi", "-L")),
              re.findall(r"GPU Instance ID\s*:\s*(\d+)", run("nvidia-smi", "-q")))).get(uuid)
table = run("nvidia-smi")
other = 0
for line in table[table.find("Processes:"):].splitlines():
    m = re.match(r"\|\s+0\s+(\d+)\s+\d+\s+\d+\s+\w+\s+(\S+)\s+(\d+)MiB", line)
    if m and m.group(1) == gi and m.group(2) != ".venv/bin/python":
        other += int(m.group(3))
if left:
    total = {m.group(1): int(m.group(2)) for m in
             re.finditer(r"\|\s+\d+\s+(\d+)\s+\d+\s+\d+\s+\|\s+\d+MiB\s*/\s*(\d+)MiB", table)}
    print(total.get(gi, 0) - other if gi in total else 0)
else:
    print(other)
