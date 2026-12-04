"""Run a policy over data/tasks.jsonl. Resumable: results/<name>.jsonl is appended per task; run again to continue.
usage: python src/eval.py <rule|zeroshot|fewshot> [time budget seconds]   then: python src/eval.py report"""
import json, os, re, sys, time, collections
sys.path.insert(0, os.path.dirname(__file__))
from agent import run_agent
from tools import make_registry

TASKS = os.environ.get("TASKS", "data/tasks.jsonl"); PREFIX = os.environ.get("PREFIX", "")   # e.g. TASKS=data/heldout.jsonl PREFIX=heldout_

def num_ok(final, gold):
    ns = [float(x) for x in re.findall(r"-?\d[\d,]*\.?\d*", (final or "").replace(",", "")) if x not in ("-",)]
    return any(abs(n - gold) <= max(0.01, abs(gold) * 0.005) for n in ns[-1:] ) if ns else False

def correct(task, final):
    if final is None: return False
    if task["kind"] == "num": return num_ok(final, task["gold"])
    return len(final) <= 120 and str(task["gold"]).lower() in final.lower()  # short answers only: pasting a passage does not count

def classify(task, res, ok):
    if ok: return "correct"
    tr = res["trace"]
    if res["final"] is None: return "no_final_answer" if not any(s.get("error") == "invalid_json" for s in tr) else "invalid_json_loop"
    used = {s.get("tool") for s in tr if s.get("tool")}
    if any(str(s.get("error", "")).startswith("tool_error") for s in tr): return "tool_error"
    if not set(task["expected_tools"]) <= used: return "wrong_or_missing_tool"
    return "wrong_answer_despite_tools"

def run(name, budget):
    if name == "rule":
        from policies import RulePolicy
        pol = RulePolicy()
    elif name in ("constrained", "cfewshot"):
        from constrained import ConstrainedPolicy
        pol = ConstrainedPolicy(few_shot=(name == "cfewshot"))
    elif name in ("lora", "lora2"):
        from policies import LoraPolicy
        pol = LoraPolicy(adapter="lora/run1" if name == "lora" else "lora/run2")
    else:
        from policies import LLMPolicy
        pol = LLMPolicy(few_shot=(name == "fewshot"))
    tasks = [json.loads(l) for l in open(TASKS, encoding="utf-8")]
    out = f"results/{PREFIX}{name}.jsonl"; done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    reg, t0 = make_registry(), time.time()
    for t in tasks:
        if t["id"] in done: continue
        if time.time() - t0 > budget: print("budget reached; re-run to continue"); break
        res = run_agent(pol, t["question"], reg); ok = correct(t, res["final"])
        row = {"id": t["id"], "category": t["category"], "question": t["question"], "gold": t["gold"], "final": res["final"], "correct": ok,
               "failure": classify(t, res, ok), "steps": res["steps"], "seconds": round(res["seconds"], 2),
               "tools_used": [s["tool"] for s in res["trace"] if s.get("tool")], "expected_tools": t["expected_tools"],
               "invalid_json": sum(1 for s in res["trace"] if s.get("error") == "invalid_json"), "trace": res["trace"]}
        with open(out, "a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(t["id"], ok, row["failure"], flush=True)

def report():
    summary = {}
    for name in ("rule", "zeroshot", "fewshot", "constrained", "cfewshot", "lora", "lora2"):
        p = f"results/{PREFIX}{name}.jsonl"
        if not os.path.exists(p): continue
        rows = [json.loads(l) for l in open(p)]
        n = len(rows)
        cats = collections.defaultdict(list)
        for r in rows: cats[r["category"]].append(r["correct"])
        tool_ok = sum(set(r["expected_tools"]) <= set(r["tools_used"]) for r in rows) / n
        summary[name] = {"n": n, "accuracy": round(sum(r["correct"] for r in rows) / n, 3),
                         "by_category": {c: f"{sum(v)}/{len(v)}" for c, v in sorted(cats.items())},
                         "expected_tools_used": round(tool_ok, 3),
                         "tasks_with_invalid_json": sum(r["invalid_json"] > 0 for r in rows),
                         "avg_steps": round(sum(r["steps"] for r in rows) / n, 2), "avg_seconds": round(sum(r["seconds"] for r in rows) / n, 2),
                         "failures": dict(collections.Counter(r["failure"] for r in rows))}
    json.dump(summary, open(f"results/{PREFIX}summary.json", "w"), indent=1); print(json.dumps(summary, indent=1))

if __name__ == "__main__":
    report() if sys.argv[1] == "report" else run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1e9)
