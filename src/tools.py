"""Tools the agent can call. All deterministic, no network."""
import ast, datetime as dt, json, math, operator, re
from pathlib import Path
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent.parent

# Fixed demo rates (units per 1 USD). They are NOT live market rates; the task is tool use, not forex.
RATES = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "SAR": 3.75, "AED": 3.6725, "IQD": 1310.0, "JPY": 150.0, "EGP": 48.5}

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round}

def _ev(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        if isinstance(n.op, ast.Pow) and abs(_ev(n.right)) > 100: raise ValueError("exponent too large")
        return _OPS[type(n.op)](_ev(n.left), _ev(n.right))
    if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS: return _OPS[type(n.op)](_ev(n.operand))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
        return _FUNCS[n.func.id](*[_ev(a) for a in n.args])
    raise ValueError("unsupported expression")

def calculator(expression: str):
    e = str(expression).replace(",", "").replace("^", "**").replace("%", "/100").replace("×", "*").replace("÷", "/")
    v = _ev(ast.parse(e, mode="eval").body)
    return round(v, 6) if isinstance(v, float) else v

def convert(amount, from_currency: str, to_currency: str):
    a, f, t = float(str(amount).replace(",", "")), str(from_currency).upper(), str(to_currency).upper()
    if f not in RATES or t not in RATES: raise ValueError(f"unknown currency; known: {sorted(RATES)}")
    return round(a / RATES[f] * RATES[t], 2)

def _d(s): return dt.date.fromisoformat(str(s).strip())
def date_diff(start: str, end: str): return (_d(end) - _d(start)).days
def weekday(date: str): return _d(date).strftime("%A")
def add_days(date: str, days): return (_d(date) + dt.timedelta(days=int(float(days)))).isoformat()

class Search:
    """BM25 over a small bundled passage set (Wikipedia text, CC BY-SA 4.0)."""
    def __init__(self, path=ROOT / "data" / "passages.jsonl"):
        self.rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        self.bm = BM25Okapi([self.tok(r["title"] + " " + r["text"]) for r in self.rows])
    @staticmethod
    def tok(t): return re.findall(r"\w+", t.lower())
    def __call__(self, query: str, k: int = 3):
        s = self.bm.get_scores(self.tok(str(query)))
        idx = sorted(range(len(s)), key=lambda i: -s[i])[:int(k)]
        return [{"title": self.rows[i]["title"], "text": self.rows[i]["text"][:450]} for i in idx]

TOOL_SPEC = {
    "calculator": "calculator(expression): evaluate arithmetic, e.g. '15/100*2340'. Supports + - * / ** and sqrt().",
    "convert": "convert(amount, from_currency, to_currency): currency conversion with fixed demo rates. Codes: USD EUR GBP SAR AED IQD JPY EGP.",
    "search": "search(query): top 3 passages about central banks, inflation, Hyperinflation in Zimbabwe, Michael Saylor.",
    "date_diff": "date_diff(start, end): days from start to end, dates as YYYY-MM-DD.",
    "weekday": "weekday(date): day of week name for a YYYY-MM-DD date.",
    "add_days": "add_days(date, days): date after adding days, as YYYY-MM-DD.",
}

def make_registry():
    s = Search()
    return {"calculator": calculator, "convert": convert, "search": s, "date_diff": date_diff, "weekday": weekday, "add_days": add_days}
