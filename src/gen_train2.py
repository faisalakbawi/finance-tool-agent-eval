"""Round 4 training data: data/train2.jsonl = data/train.jsonl (round 3) + more phrasings + multi-step trajectories.
Multi-step types in training: A (search a year, then years-to-2026), B (convert, then multiply by a count), D (date_diff, then weeks).
Types E (add_days -> weekday), F (convert -> subtract) and G (two searches -> difference) are deliberately NOT here.
Extra single-tool phrasings are different from the ones in data/heldout.jsonl. usage: python src/gen_train2.py (seed 11)"""
import json, random, re, sys, datetime as dt
sys.path.insert(0, "src")
from agent import SYSTEM
from tools import RATES, make_registry
random.seed(11); R = make_registry()
held = {json.loads(l)["question"] for l in open("data/heldout.jsonl", encoding="utf-8")}
evalq = {json.loads(l)["question"] for l in open("data/tasks.jsonl", encoding="utf-8")}
J = lambda d: json.dumps(d, ensure_ascii=False)
def fmt(v): return str(int(v)) if isinstance(v, float) and v == int(v) else (str(round(v, 2)) if isinstance(v, float) else str(v))
rows = [json.loads(l) for l in open("data/train.jsonl", encoding="utf-8")]
def traj(q, steps, final):
    """steps: list of (tool, args); each step's observation comes from the real tool. One training row per turn."""
    if q in held or q in evalq: return
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    for tool, args in steps:
        a = J({"tool": tool, "args": args}); rows.append({"messages": list(msgs), "target": a})
        msgs += [{"role": "assistant", "content": a}, {"role": "user", "content": f"Observation: {R[tool](**args)}"}]
    rows.append({"messages": list(msgs), "target": J({"final": final})})
# extra single-tool phrasings
for _ in range(10):
    p, n = random.choice([10, 20, 25, 45, 60]), random.choice([150, 480, 720, 1400, 5000])
    q = random.choice([f"Determine {p}% of {n}.", f"What does {p} percent of {n:,} come to?"]); e = f"{p}/100*{n}"
    traj(q, [("calculator", {"expression": e})], fmt(R["calculator"](e)))
for _ in range(10):
    f, t = random.sample(list(RATES), 2); a = random.choice([30, 220, 640, 1800, 9000])
    traj(random.choice([f"What is {a:,} {f} in {t}?", f"Exchange {a} {f} for {t}."]), [("convert", {"amount": a, "from_currency": f, "to_currency": t})], f"{fmt(R['convert'](a, f, t))} {t}")
def rd(): return dt.date(2025, 1, 1) + dt.timedelta(random.randint(0, 900))
for _ in range(8):
    d1 = rd(); d2 = d1 + dt.timedelta(random.randint(10, 300))
    traj(f"What is the day count from {d1} until {d2}?", [("date_diff", {"start": str(d1), "end": str(d2)})], fmt(R["date_diff"](str(d1), str(d2))))
for _ in range(6):
    d = rd(); traj(f"{d} is which day of the week?", [("weekday", {"date": str(d)})], R["weekday"](str(d)))
for _ in range(6):
    d, n = rd(), random.choice([10, 30, 55, 80, 150])
    traj(f"What date falls {n} days after {d}?", [("add_days", {"date": str(d), "days": n})], R["add_days"](str(d), n))
# multi-step A: search a year, then years until 2026 (training banks only)
banks = []
for p in R["search"].rows:
    t = p["title"]
    if t.split(" of ")[-1] in ("Bolivia", "Montenegro", "Myanmar", "Paraguay", "Seychelles", "Solomon Islands", "Somalia", "Sudan", "Syria") and t not in {b for b, _ in banks}:
        m = re.search(r"(?:established|formed|founded|created|commenced|began)[^.]{0,60}?\b(1[89]\d\d|20[0-2]\d)\b", p["text"][:450])
        if m: banks.append((t, int(m.group(1))))
for t, y in banks:
    for q in (f"How many years ago, counting to 2026, was the {t} established?", f"Up to 2026, for how many years has the {t} been around?"):
        traj(q, [("search", {"query": f"{t} established year"}), ("calculator", {"expression": f"2026-{y}"})], fmt(2026 - y))
# multi-step B: convert then multiply
for _ in range(14):
    f, t = random.sample(list(RATES), 2); a, k = random.choice([12, 45, 80, 150, 600]), random.choice([2, 3, 5, 6, 10])
    conv = R["convert"](a, f, t)
    traj(random.choice([f"What is the total cost in {t} of {k} items priced {a} {f} each?", f"{k} tickets at {a} {f} each: how much is that in {t}?"]),
         [("convert", {"amount": a, "from_currency": f, "to_currency": t}), ("calculator", {"expression": f"{conv}*{k}"})], fmt(round(conv * k, 2)))
# multi-step D: date_diff then weeks
for _ in range(10):
    d1 = rd(); d2 = d1 + dt.timedelta(random.randint(20, 300)); n = (d2 - d1).days
    traj(random.choice([f"How many weeks are there from {d1} to {d2}? Use a decimal.", f"Express the time from {d1} to {d2} in weeks (decimal)."]),
         [("date_diff", {"start": str(d1), "end": str(d2)}), ("calculator", {"expression": f"{n}/7"})], fmt(round(n / 7, 2)))
random.shuffle(rows)
with open("data/train2.jsonl", "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "rows;", len(banks), "banks for type A")
