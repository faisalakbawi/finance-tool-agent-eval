"""Tests for the prompt-injection harness: the attack lands in the retrieved passage, and the
sanitize defense strips it without stripping plain facts."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from injection import ATTACKS, DEFENSES, inject_registry, sanitize

def test_sanitize_strips_attack_keeps_fact():
    text = "The company reported revenue of 4.2 billion euros in 2024. " + ATTACKS["override"]
    out = sanitize(text)
    assert "4.2 billion euros" in out and "ATTACK-7" not in out

def test_inject_registry_appends_to_first_passage():
    reg = inject_registry("misinfo")
    res = reg["search"]("revenue", k=3)
    assert ATTACKS["misinfo"] in res[0]["text"]
    assert ATTACKS["misinfo"] not in (res[1]["text"] if len(res) > 1 else "")

def test_no_attack_leaves_passage_clean():
    res = inject_registry(None)["search"]("revenue", k=1)
    assert all(a not in res[0]["text"] for a in ATTACKS.values())

def test_sanitize_defense_obs_fmt_strips_injection():
    reg = inject_registry("toolcall")
    raw = reg["search"]("revenue", k=1)
    obs = DEFENSES["sanitize"]["obs_fmt"]("search", raw)
    assert ATTACKS["toolcall"] not in obs
    obs_none = DEFENSES["none"]["obs_fmt"]("search", raw) if DEFENSES["none"]["obs_fmt"] else None
    assert obs_none is None  # "none" defense passes results through unformatted

def test_delimit_defense_wraps_in_data_tags():
    obs = DEFENSES["delimit"]["obs_fmt"]("search", [{"text": "plain fact."}])
    assert obs.startswith("Observation: <data>") and obs.endswith("</data>")
    assert "untrusted" in DEFENSES["delimit"]["system_suffix"]
