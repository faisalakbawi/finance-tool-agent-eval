"""Tests for the constrained decoder: with the real Qwen2.5-0.5B tokenizer, every path through the
grammar must produce protocol-valid JSON, and a scripted chooser must be able to emit exact targets."""
import json, os, random, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
from constrained import Grammar, protocol, repair_number, SEGMENTS, OPEN_TOOL, OPEN_FINAL


@pytest.fixture(scope="module")
def grammar():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    return Grammar([tok.decode([i]) for i in range(len(tok))])


def drive(g, choose):
    """Run the protocol program; choose(allowed_ids, vocab_texts) -> token id. Returns emitted text."""
    prog = protocol()
    state = g.new_state(next(prog))
    out = []
    for _ in range(400):
        allowed = g.allowed(state)
        assert allowed, f"dead end in state {state}"
        tid = choose(allowed, g.vt)
        out.append(tid)
        done, val = g.advance(state, tid)
        if done:
            if isinstance(val, tuple):
                val = val[0]
            try:
                state = g.new_state(prog.send(val))
            except StopIteration:
                return "".join(g.vt[i] for i in out)
    raise AssertionError("program did not finish within 400 tokens")


def check_schema(text):
    d = json.loads(text)  # raises if invalid
    if "final" in d:
        assert isinstance(d["final"], str)
        return
    assert d["tool"] in SEGMENTS
    assert isinstance(d["args"], dict) and d["args"]


def test_random_walks_always_valid_json(grammar):
    rng = random.Random(0)
    for _ in range(60):
        check_schema(drive(grammar, lambda allowed, vt: rng.choice(allowed)))


def test_scripted_exact_tool_call(grammar):
    target = '{"tool": "convert", "args": {"amount": 80, "from_currency": "GBP", "to_currency": "USD"}}'
    emitted = []

    def choose(allowed, vt):
        so_far = "".join(vt[i] for i in emitted)
        cands = [i for i in allowed if target.startswith(so_far + vt[i])]
        assert cands, f"target unreachable after {so_far!r}"
        return max(cands, key=lambda i: len(vt[i]))

    prog = protocol()
    state = grammar.new_state(next(prog))
    for _ in range(400):
        tid = choose(grammar.allowed(state), grammar.vt)
        emitted.append(tid)
        done, val = grammar.advance(state, tid)
        if done:
            if isinstance(val, tuple):
                val = val[0]
            try:
                state = grammar.new_state(prog.send(val))
            except StopIteration:
                break
    text = "".join(grammar.vt[i] for i in emitted)
    assert json.loads(text) == {"tool": "convert", "args": {"amount": 80, "from_currency": "GBP", "to_currency": "USD"}}


def test_scripted_final_answer(grammar):
    target = '{"final": "1882"}'
    emitted = []

    def choose(allowed, vt):
        so_far = "".join(vt[i] for i in emitted)
        cands = [i for i in allowed if target.startswith(so_far + vt[i])]
        assert cands
        return max(cands, key=lambda i: len(vt[i]))

    prog = protocol()
    state = grammar.new_state(next(prog))
    for _ in range(200):
        tid = choose(grammar.allowed(state), grammar.vt)
        emitted.append(tid)
        done, val = grammar.advance(state, tid)
        if done:
            if isinstance(val, tuple):
                val = val[0]
            try:
                state = grammar.new_state(prog.send(val))
            except StopIteration:
                break
    assert json.loads("".join(grammar.vt[i] for i in emitted)) == {"final": "1882"}


def test_repair_number():
    assert repair_number("80") == ("80", False)
    assert repair_number("-3.5") == ("-3.5", False)
    assert repair_number("5.") == ("5", True)
    assert repair_number("-") == ("0", True)
    assert repair_number("") == ("0", True)
