"""Synthetic harness for counted_rack_level (analyze_segment.py).

No video, no models — pure boxes. Verifies the 2026-12-01 port of the
Live Lab counted-set fix (held exclusion >=60% inside a person box;
same-class double-box dedup IoU > 0.30). Run:
  .venv/bin/python scripts/test_counted_rack.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyze_segment import counted_rack_level  # noqa: E402


def box(x0, y0, x1, y1, cls="dumbbell"):
    return (x0, y0, x1, y1, cls)


def person(x0, y0, x1, y1):
    return {"box": (x0, y0, x1, y1)}


fails = []


def check(name, got, want):
    ok = got == want
    print(("PASS " if ok else "FAIL ") + name + f"  got={got} want={want}")
    if not ok:
        fails.append(name)


# 1. Clean full rack, no people: nothing excluded.
rack = [box(100 + i * 30, 100, 120 + i * 30, 130) for i in range(32)]
check("clean full rack", counted_rack_level(rack, []), (32, 0, 0, 0))

# 2. Operator's exact scenario (30 Nov Lab run): 31 on the rack + 1 held
#    in the taker's hand in front of the rack + 1 double box on a
#    neighbour. Raw = 33 -> clamped 32, no take. Counted must be 31.
rack = [box(100 + i * 30, 100, 120 + i * 30, 130) for i in range(31)]
held = box(2000, 100, 2020, 130)      # held dumbbell, away from the rack row
double = box(100, 100, 120, 130)        # exact duplicate of rack box 0
rack2 = rack + [held, double]
# person box tightly contains only the held dumbbell (100% inside)
p = person(1990, 80, 2040, 400)
check("operator scenario: take registers",
      counted_rack_level(rack2, [p]), (31, 0, 1, 1))

# 3. Held threshold: 50% inside person -> kept; 70% inside -> excluded.
item = box(100, 100, 140, 140)  # 40x40
p50 = person(120, 100, 200, 200)   # overlap 20x40 = 50%
p70 = person(112, 100, 200, 200)   # overlap 28x40 = 70%
check("50% inside kept", counted_rack_level([item], [p50]), (1, 0, 0, 0))
check("70% inside held", counted_rack_level([item], [p70]), (0, 0, 1, 0))

# 4. Double-box IoU boundary: IoU 0.6 deduped; IoU ~0.07 kept twice.
a = box(100, 100, 140, 140)
b = box(110, 100, 150, 140)  # IoU = 30*40/(1600+1600-1200) = 0.6
c = box(135, 100, 175, 140)  # IoU vs a = 5*40/(1600+1600-200) = 0.067
check("IoU 0.6 double", counted_rack_level([a, b], []), (1, 0, 0, 1))
check("IoU 0.07 distinct", counted_rack_level([a, c], []), (2, 0, 0, 0))

# 5. Different classes overlapping do NOT dedup each other.
db = box(100, 100, 140, 140, "dumbbell")
bb = box(110, 100, 150, 140, "barbell")
check("dumbbell+barbell overlap kept",
      counted_rack_level([db, bb], []), (1, 1, 0, 0))

# 6. Barbell double deduped; barbell held excluded too.
bb2 = box(110, 100, 150, 140, "barbell")
check("barbell double", counted_rack_level([bb, bb2], []), (0, 1, 0, 1))
check("barbell held", counted_rack_level([bb], [person(90, 80, 200, 200)]),
      (0, 0, 1, 0))

# 7. Documented limit: a person standing at the rack occludes a rack
#    dumbbell (70% inside their box) -> it IS excluded, level dips.
#    That change lands UNCONFIRMED without a carrying START (by design).
rack = [box(100 + i * 30, 100, 120 + i * 30, 130) for i in range(32)]
p = person(90, 80, 130, 400)  # covers rack box 0 (100-120) almost fully
check("occlusion dips (known limit)",
      counted_rack_level(rack, [p]), (31, 0, 1, 0))

print()
print("FAILURES:", fails if fails else "none")
sys.exit(1 if fails else 0)
