"""Generate LoRA training data for the tool-call protocol: data/train.jsonl.
Each row is one agent turn: messages so far (system + user + optional tool call/observation) and the target assistant JSON.
Categories: calc, convert, date, search (single tool then final answer). Multi-step tasks are deliberately NOT in training,
so the eval's 'multi' category measures generalisation. Eval tasks (data/tasks.jsonl) are excluded by question text; search
training uses passages whose titles are not used by any eval search task.
usage: python src/gen_train.py   (deterministic, seed 7)"""
import json, random, re, sys, datetime as dt
sys.path.insert(0, "src")
from agent import SYSTEM
from tools import RATES, make_registry
random.seed(7)
R = make_registry()
eval_q = {json.loads(l)["question"] for l in open("data/tasks.jsonl", encoding="utf-8")}
EVAL_TITLES = {"Central Bank of Chile", "Central Bank of the Dominican Republic", "Central Bank of Bahrain", "Central Bank of Aruba", "Michael J. Saylor",
               "Hyperinflation in Zimbabwe", "Central Bank of Nigeria", "Central Bank of the United Arab Emirates", "Central Bank of Oman", "Central Bank of The Bahamas"}
J = lambda d: json.dumps(d, ensure_ascii=False)
def fmt(v): return str(int(v)) if isinstance(v, float) and v == int(v) else str(v)
rows = []
def add(q, tool, args, final_fmt):
    if q in eval_q: return
    obs = R[tool](**args)
    a1 = J({"tool": tool, "args": args})
    fin = final_fmt(obs)
    base = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    rows.append({"messages": base, "target": a1})
    rows.append({"messages": base + [{"role": "assistant", "content": a1}, {"role": "user", "content": f"Observation: {obs}"}], "target": J({"final": fin})})

# calc
for _ in range(34):
    p, n = random.choice([5, 8, 10, 12, 15, 20, 25, 30, 35, 40, 6.5, 12.5]), random.choice([120, 340, 450, 800, 1250, 1600, 2750, 3600, 90, 640])
    add(random.choice([f"What is {p}% of {n:,}?", f"Calculate {p}% of {n}.", f"How much is {p} percent of {n:,}?"]), "calculator", {"expression": f"{p}/100*{n}"}, lambda o: fmt(o))
for _ in range(14):
    a, b = random.randint(3, 29), random.randint(3, 29)
    add(random.choice([f"What is {a} times {b}?", f"Multiply {a} by {b}.", f"What is {a} multiplied by {b}?"]), "calculator", {"expression": f"{a}*{b}"}, lambda o: fmt(o))
for _ in range(8):
    a, b = random.randint(2, 9), random.randint(2, 8)
    add(f"What is {a} to the power of {b}?", "calculator", {"expression": f"{a}**{b}"}, lambda o: fmt(o))
for _ in range(6):
    r_ = random.choice([16, 25, 49, 81, 121, 169, 225, 400, 625, 900])
    add(f"What is the square root of {r_ * 1}?", "calculator", {"expression": f"sqrt({r_})"}, lambda o: fmt(o))
for _ in range(10):
    xs = random.sample(range(5, 90), random.choice([3, 4]))
    add(f"What is the average of {', '.join(map(str, xs[:-1]))} and {xs[-1]}?", "calculator", {"expression": f"({'+'.join(map(str, xs))})/{len(xs)}"}, lambda o: fmt(round(o, 2)) if isinstance(o, float) else fmt(o))
for _ in range(8):
    a, b = random.choice([20, 40, 60, 80, 120, 200]), random.choice([25, 30, 50, 75, 90, 150])
    if b > a:
        add(f"A price went from {a} to {b}. By what percent did it increase?", "calculator", {"expression": f"({b}-{a})/{a}*100"}, lambda o: fmt(round(o, 2)) if isinstance(o, float) else fmt(o))
for _ in range(8):
    y, m = random.choice([600, 960, 1800, 2400, 3600, 4800]), random.choice([4, 6, 12])
    add(f"A yearly cost of {y} is split evenly over {m} payments. What is each payment?", "calculator", {"expression": f"{y}/{m}"}, lambda o: fmt(o))
for _ in range(6):
    p, r_, y = random.choice([500, 2000, 5000]), random.choice([3, 4, 6, 8]), random.choice([2, 3, 4, 5])
    add(f"I invest {p} at {r_}% annual compound interest for {y} years. What is the final amount?", "calculator", {"expression": f"{p}*(1+{r_}/100)**{y}"}, lambda o: fmt(round(o, 2)) if isinstance(o, float) else fmt(o))
# convert
cur = list(RATES)
for _ in range(40):
    f, t = random.sample(cur, 2); a = random.choice([20, 75, 150, 400, 900, 2500, 12000, 50000])
    add(random.choice([f"Convert {a:,} {f} to {t}.", f"How much is {a:,} {f} in {t}?", f"Change {a} {f} into {t}."]), "convert", {"amount": a, "from_currency": f, "to_currency": t}, lambda o, t=t: f"{fmt(o)} {t}")
# dates
def rd(): return dt.date(2025, 1, 1) + dt.timedelta(random.randint(0, 900))
for _ in range(14):
    d1 = rd(); d2 = d1 + dt.timedelta(random.randint(10, 400))
    add(random.choice([f"How many days are there from {d1} to {d2}?", f"How many days from {d1} to {d2}?"]), "date_diff", {"start": str(d1), "end": str(d2)}, lambda o: fmt(o))
for _ in range(12):
    d = rd(); add(random.choice([f"What day of the week is {d}?", f"Which weekday is {d}?"]), "weekday", {"date": str(d)}, lambda o: str(o))
for _ in range(12):
    d, n = rd(), random.choice([7, 14, 45, 60, 90, 120, 200])
    add(random.choice([f"What date is {n} days after {d}?", f"What is the date {n} days after {d}?"]), "add_days", {"date": str(d), "days": n}, lambda o: str(o))
# search: only titles NOT used by eval; answer = year in a 'established/formed/founded/created/commenced' clause, verified in the passage text
seen = set()
for p in R["search"].rows:
    t = p["title"]
    if t in EVAL_TITLES or t in seen: continue
    m = re.search(r"(?:established|formed|founded|created|commenced|began)[^.]{0,60}?\b(1[89]\d\d|20[0-2]\d)\b", p["text"][:450])
    if not m: continue
    seen.add(t)
    name = t
    for q in (f"In which year was the {name} established?", f"When was the {name} founded?"):
        add(q, "search", {"query": f"{name} established year"}, lambda o, y=m.group(1): y)
random.shuffle(rows)
with open("data/train.jsonl", "w", encoding="utf-8") as f:
    for r_ in rows: f.write(json.dumps(r_, ensure_ascii=False) + "\n")
print(len(rows), "turn examples;", "search titles:", sorted(seen))
