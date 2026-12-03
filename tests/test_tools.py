import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
from tools import calculator, convert, date_diff, weekday, add_days, make_registry
from agent import parse_action, run_agent
from policies import RulePolicy
from eval import correct

def test_calculator(): assert calculator("15/100*2340") == 351 and calculator("sqrt(1764)") == 42
def test_calculator_rejects_code():
    with pytest.raises(Exception): calculator("__import__('os').system('ls')")
def test_convert(): assert convert(250, "usd", "eur") == 230.0
def test_dates():
    assert date_diff("2026-01-15", "2026-03-01") == 45 and weekday("2026-12-25") == "Friday" and add_days("2026-02-20", 30) == "2026-03-22"
def test_parse_action():
    assert parse_action('text {"final": "5"} more') == {"final": "5"} and parse_action("no json") is None
def test_rule_agent_runs():
    r = run_agent(RulePolicy(), "What is 7 times 13?", make_registry()); assert r["final"] == "91"
def test_scoring():
    assert correct({"kind": "num", "gold": 351}, "351.0") and not correct({"kind": "str", "gold": "1925"}, "x" * 200 + "1925")
