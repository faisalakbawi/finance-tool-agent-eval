"""Policies: a local small LLM (zero-shot / few-shot) and a hand-written rule-based router used as a reference point."""
import json, re

class LLMPolicy:
    def __init__(self, few_shot=False, model="Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens=64):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        torch.set_num_threads(2)
        self.torch, self.few_shot, self.mnt = torch, few_shot, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model)
        self.m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).eval()
    def next(self, msgs):
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with self.torch.no_grad():
            o = self.m.generate(**ids, max_new_tokens=self.mnt, do_sample=False)
        return self.tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

class RulePolicy:
    """Regex router. Handles single-tool questions only, then answers with the tool result. Written by looking at the task
    phrasings, so its score is an optimistic reference, not a fair 'no-LLM' baseline."""
    few_shot = False
    def next(self, msgs):
        q = next(m["content"] for m in msgs if m["role"] == "user" and not m["content"].startswith("Observation"))
        obs = [m["content"] for m in msgs if m["content"].startswith("Observation")]
        if obs: return json.dumps({"final": obs[-1].replace("Observation: ", "")})
        ql = q.lower()
        def T(t, **a): return json.dumps({"tool": t, "args": a})
        if m := re.search(r"([\d,\.]+)% of ([\d,\.]+)", ql): return T("calculator", expression=f"{m[1]}/100*{m[2].replace(',', '')}")
        if m := re.search(r"convert ([\d,\.]+) (\w{3}) to (\w{3})", ql): return T("convert", amount=m[1].replace(",", ""), from_currency=m[2], to_currency=m[3])
        if m := re.search(r"days (?:are there )?from (\d{4}-\d\d-\d\d) to (\d{4}-\d\d-\d\d)", ql): return T("date_diff", start=m[1], end=m[2])
        if m := re.search(r"day of the week is (\d{4}-\d\d-\d\d)", ql): return T("weekday", date=m[1])
        if m := re.search(r"(\d+) days after (\d{4}-\d\d-\d\d)", ql): return T("add_days", date=m[2], days=m[1])
        if m := re.search(r"times (?:by )?|(\d+) times (\d+)", ql):
            m2 = re.search(r"(\d+) times (\d+)", ql)
            if m2: return T("calculator", expression=f"{m2[1]}*{m2[2]}")
        if m := re.search(r"(\d+) to the power of (\d+)", ql): return T("calculator", expression=f"{m[1]}**{m[2]}")
        if m := re.search(r"square root of (\d+)", ql): return T("calculator", expression=f"sqrt({m[1]})")
        if m := re.search(r"average of ([\d, and]+)", ql):
            ns = re.findall(r"\d+", m[1]); return T("calculator", expression=f"({'+'.join(ns)})/{len(ns)}")
        if re.search(r"which year|what year|when |what date|where |peak|on what date", ql): return T("search", query=q)
        return json.dumps({"final": "I don't know"})

class LoraPolicy(LLMPolicy):
    """Same model, prompt (zero-shot, no examples) and greedy decoding as LLMPolicy, plus the LoRA adapter from src/train_lora.py."""
    def __init__(self, adapter="lora/run1", **kw):
        super().__init__(few_shot=False, **kw)
        from peft import PeftModel
        self.m = PeftModel.from_pretrained(self.m, adapter).eval()
