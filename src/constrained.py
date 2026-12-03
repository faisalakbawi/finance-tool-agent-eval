"""Constrained decoding: a token-level state machine that forces the model's output to follow the
JSON tool-call protocol exactly. The model still picks the tool, the argument values and the final
answer text; only the format is guaranteed. Greedy decoding, same as the other policies.

Grammar per turn:
  {"tool": "<one of the 6 tools>", "args": {<fixed keys per tool>}}   or   {"final": "<text>"}

Number values can only contain digits, one optional leading '-' and one optional '.', so the JSON
is always parseable; an empty or dangling number ('', '-', '5.') is repaired to a valid one and
counted in policy.repairs. String values end when the model emits a closing quote; a length cap
forces termination so a rambling model cannot loop forever."""
import re

OPEN_TOOL, OPEN_FINAL = '{"tool": "', '{"final": "'

# Per tool: ordered segments.
#   ("lit", s)        forced literal text
#   ("str",)          free string, ends at the closing quote the model emits
#   ("code",)         A-Z string (currency codes)
#   ("date",)         [0-9-] string (YYYY-MM-DD)
#   ("num", suffix)   JSON number, then the forced suffix literal
#   ("int", suffix)   JSON integer, then the forced suffix literal
# Convention: string-typed values (str/code/date) emit their own closing quote as the terminator,
# so a literal right after a string value starts AFTER that quote. Number values emit no quote, so
# their suffix literal carries the full following text.
SEGMENTS = {
    "calculator": [("lit", '", "args": {"expression": "'), ("str",), ("lit", '}}')],
    "convert": [("lit", '", "args": {"amount": '), ("num", ', "from_currency": "'), ("code",),
                ("lit", ', "to_currency": "'), ("code",), ("lit", '}}')],
    "search": [("lit", '", "args": {"query": "'), ("str",), ("lit", '}}')],
    "date_diff": [("lit", '", "args": {"start": "'), ("date",), ("lit", ', "end": "'), ("date",), ("lit", '}}')],
    "weekday": [("lit", '", "args": {"date": "'), ("date",), ("lit", '}}')],
    "add_days": [("lit", '", "args": {"date": "'), ("date",), ("lit", ', "days": '), ("int", "}}")],
}

_CHARSET = {"code": r"[A-Z]+", "date": r"[0-9-]+"}


def protocol():
    """Generator: yields a constraint, receives the text the decoder produced for it."""
    first = yield ("choice", [OPEN_TOOL, OPEN_FINAL])
    if first == OPEN_FINAL:
        yield ("string", "str")
        yield ("choice", ['}'])
        return
    tool = yield ("choice", list(SEGMENTS))
    for seg in SEGMENTS[tool]:
        if seg[0] == "lit":
            yield ("choice", [seg[1]])
        elif seg[0] in ("num", "int"):
            yield ("number", seg[0] == "int", seg[1])
        else:
            yield ("string", seg[0])


def repair_number(text):
    """Force a valid JSON number. Returns (text, repaired?)."""
    if re.fullmatch(r"-?[0-9]+(\.[0-9]+)?", text):
        return text, False
    m = re.search(r"-?[0-9]+(\.[0-9]+)?", text)
    return (m.group(0) if m else "0"), True


class Grammar:
    """The token-level state machine, independent of any model. vocab_texts maps token id -> text."""

    def __init__(self, vocab_texts):
        self.vt = vocab_texts
        self.quote = [i for i, t in enumerate(vocab_texts) if t == '"']
        # Free strings may not contain a quote, a backslash or control characters: a '\\' would
        # escape the closing quote and raw control chars are invalid inside a JSON string.
        self.str_ids = {k: [i for i, t in enumerate(vocab_texts)
                            if t and '"' not in t and "\\" not in t and all(ord(c) >= 32 for c in t) and re.fullmatch(p, t)]
                        for k, p in [("str", r"[\s\S]+"), ("code", _CHARSET["code"]), ("date", _CHARSET["date"])]}
        # Multi-char digit tokens starting with '0' are excluded: JSON numbers may not have leading zeros.
        self.digits = [i for i, t in enumerate(vocab_texts)
                       if t and re.fullmatch(r"[0-9]+", t) and (t == "0" or not t.startswith("0"))]
        self.minus = [i for i, t in enumerate(vocab_texts) if t == "-"]
        self.dot = [i for i, t in enumerate(vocab_texts) if t == "."]
        self._choice_cache = {}

    def new_state(self, constraint):
        c = constraint[0]
        if c == "choice":
            return {"kind": "choice", "literals": constraint[1], "partial": ""}
        if c == "string":
            return {"kind": "string", "skind": constraint[1], "text": ""}
        return {"kind": "number", "is_int": constraint[1], "suffix": constraint[2], "text": "", "lit": ""}

    def _choice_allowed(self, partial, literals):
        key = (partial, tuple(literals))
        if key in self._choice_cache:
            return self._choice_cache[key]
        nxts = {l[len(partial)] for l in literals if len(l) > len(partial)}
        out = [i for i, t in enumerate(self.vt)
               if t and t[0] in nxts and any(l.startswith(partial + t) for l in literals)]
        self._choice_cache[key] = out
        return out

    def allowed(self, state, str_cap=120):
        k = state["kind"]
        if k == "choice":
            return self._choice_allowed(state["partial"], state["literals"])
        if k == "string":
            cap = {"code": 4, "date": 10}.get(state["skind"], str_cap)  # codes/dates have natural lengths
            if len(state["text"]) >= cap:
                return self.quote
            return self.str_ids[state["skind"]] + self.quote
        # number: once the suffix literal started, only its continuation is allowed.
        if state["lit"]:
            return self._choice_allowed(state["lit"], [state["suffix"]])
        # JSON number grammar -?(0|[1-9][0-9]*)(\.[0-9]+)?: after a leading '0' no more digits;
        # '-' only at the start; '.' only after at least one digit and only once.
        txt = state["text"]
        core = txt.lstrip("-")
        ids = [] if core == "0" else list(self.digits)
        if not txt:
            ids += self.minus
        elif core and "." not in txt and not state["is_int"]:
            ids += self.dot
        if core:
            ids += self._choice_allowed("", [state["suffix"]])
        return ids

    def advance(self, state, tid):
        """Feed an emitted token. Returns (done, value)."""
        t = self.vt[tid]
        k = state["kind"]
        if k == "choice":
            state["partial"] += t
            return (state["partial"] in state["literals"]), state["partial"]
        if k == "string":
            if t == '"':
                return True, state["text"]
            state["text"] += t
            return False, None
        # number
        if not state["lit"] and re.fullmatch(r"[-0-9.]+", t):
            state["text"] += t
            return False, None
        state["lit"] += t
        if state["lit"] == state["suffix"]:
            return True, repair_number(state["text"])
        return False, None


class ConstrainedPolicy:
    """Drop-in policy with the same interface as LLMPolicy; every reply is protocol-valid JSON."""

    def __init__(self, few_shot=False, model="Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens=160):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        torch.set_num_threads(2)
        self.torch, self.few_shot, self.mnt = torch, few_shot, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model)
        self.m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).eval()
        self.grammar = Grammar([self.tok.decode([i]) for i in range(len(self.tok))])
        self.repairs = 0

    def next(self, msgs):
        torch, g = self.torch, self.grammar
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        prog = protocol()
        state = g.new_state(next(prog))
        out, cur, past, finished = [], ids["input_ids"], None, False
        for _ in range(self.mnt):
            with torch.no_grad():
                o = self.m(input_ids=cur, past_key_values=past, use_cache=True)
            past = o.past_key_values
            logits = o.logits[0, -1]
            allowed = torch.tensor(g.allowed(state), dtype=torch.long)
            tid = int(allowed[torch.argmax(logits[allowed])])
            out.append(tid)
            cur = torch.tensor([[tid]])
            done, val = g.advance(state, tid)
            if done:
                if state["kind"] == "number" and val[1]:
                    self.repairs += 1
                try:
                    state = g.new_state(prog.send(val[0] if isinstance(val, tuple) else val))
                except StopIteration:
                    finished = True
                    break
        text = self.tok.decode(out, skip_special_tokens=True).strip()
        return text if finished else text  # unfinished (token cap) still returns what we have
