"""Agent loop with a JSON tool-call protocol, a step limit and a trace log. Policies decide the next action; the loop runs the tools."""
import json, re, time
from tools import TOOL_SPEC, make_registry

SYSTEM = ("You are a careful assistant with tools. Use a tool whenever the question needs arithmetic, currency conversion, dates, or facts from the passages.\n"
          "Tools:\n" + "\n".join("- " + v for v in TOOL_SPEC.values()) +
          "\nEach turn, reply with exactly ONE JSON object and nothing else: "
          '{"tool": "<name>", "args": {...}} to call a tool, or {"final": "<short answer>"} when you can answer. '
          "After a tool call you will receive its result as an Observation.")

FEWSHOT = [
    ("What is 12% of 850?", '{"tool": "calculator", "args": {"expression": "12/100*850"}}', "Observation: 102.0", '{"final": "102"}'),
    ("Convert 80 GBP to USD.", '{"tool": "convert", "args": {"amount": 80, "from_currency": "GBP", "to_currency": "USD"}}', "Observation: 101.27", '{"final": "101.27 USD"}'),
    ("In which year was the Central Bank of Japan founded according to the passages?", '{"tool": "search", "args": {"query": "Central Bank of Japan founded year"}}',
     "Observation: [{'title': 'Central Bank of Japan', 'text': 'The Central Bank of Japan was founded in 1882 ...'}]", '{"final": "1882"}'),
]

def parse_action(text):
    """Return (dict|None). Accepts the first JSON object found in the text."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m: return None
    s = m.group(0)
    for cand in (s, s[: s.rfind("}") + 1]):
        try:
            d = json.loads(cand)
            return d if isinstance(d, dict) else None
        except Exception: pass
    return None

def run_agent(policy, question, registry, max_steps=5, system_suffix="", obs_fmt=None):
    """obs_fmt(tool_name, result) -> observation text; system_suffix is appended to the system prompt (both used by src/injection.py)."""
    msgs = [{"role": "system", "content": SYSTEM + system_suffix}]
    if getattr(policy, "few_shot", False):
        for q, a1, obs, a2 in FEWSHOT:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a1}, {"role": "user", "content": obs}, {"role": "assistant", "content": a2}]
    msgs.append({"role": "user", "content": question})
    trace, t0 = [], time.time()
    for step in range(max_steps):
        raw = policy.next(msgs)
        act = parse_action(raw)
        rec = {"step": step + 1, "raw": raw}
        if act is None:
            rec["error"] = "invalid_json"; trace.append(rec)
            msgs += [{"role": "assistant", "content": raw}, {"role": "user", "content": 'Observation: invalid format. Reply with one JSON object: {"tool": ..., "args": ...} or {"final": ...}.'}]
            continue
        if "final" in act:
            rec["final"] = str(act["final"]); trace.append(rec)
            return {"final": rec["final"], "trace": trace, "steps": step + 1, "seconds": time.time() - t0}
        name, args = act.get("tool"), act.get("args", {})
        rec["tool"], rec["args"] = name, args
        try:
            if name not in registry: raise KeyError(f"unknown tool {name}")
            res = registry[name](**args) if isinstance(args, dict) else registry[name](args)
            rec["result"] = res
            obs = obs_fmt(name, res) if obs_fmt else f"Observation: {res}"
        except Exception as e:
            rec["error"] = f"tool_error: {type(e).__name__}: {e}"
            obs = f"Observation: error: {e}"
        trace.append(rec)
        msgs += [{"role": "assistant", "content": raw}, {"role": "user", "content": obs}]
    return {"final": None, "trace": trace, "steps": max_steps, "seconds": time.time() - t0}
