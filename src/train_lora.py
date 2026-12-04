"""LoRA fine-tune of Qwen2.5-0.5B-Instruct on data/train.jsonl (tool-call protocol turns). Loss on the target assistant turn only.
CPU, bf16 base weights, fp32 LoRA weights, batch 1 with gradient accumulation. Resumable: the adapter and optimizer state are saved
every few micro-steps; EMBED_BUDGET=seconds stops cleanly. usage: EMBED_BUDGET=100 python src/train_lora.py lora/run1 [epochs]"""
import json, os, random, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel

torch.set_num_threads(2); random.seed(3); torch.manual_seed(3)
OUT = sys.argv[1]; EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
ACCUM, LR, MODEL = 4, 2e-4, "Qwen/Qwen2.5-0.5B-Instruct"
budget, t0 = float(os.environ.get("EMBED_BUDGET", 1e9)), time.time()
tok = AutoTokenizer.from_pretrained(MODEL)
rows = [json.loads(l) for l in open(os.environ.get("DATA", "data/train.jsonl"), encoding="utf-8")]
order = []
for e in range(EPOCHS):
    idx = list(range(len(rows))); random.Random(100 + e).shuffle(idx); order += idx
total = min(len(order), int(os.environ.get('MAXSTEPS', 10**9)))
def encode(r):
    p = tok.apply_chat_template(r["messages"], add_generation_prompt=True, tokenize=False)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ti = tok(r["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return torch.tensor([pi + ti]), torch.tensor([[-100] * len(pi) + ti])
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
state = OUT + "/state.json"; start = 0
if os.path.exists(state):
    start = json.load(open(state))["done"]
    m = PeftModel.from_pretrained(base, OUT, is_trainable=True)
else:
    m = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    os.makedirs(OUT, exist_ok=True)
for n_, p_ in m.named_parameters():
    if p_.requires_grad: p_.data = p_.data.float()
base.gradient_checkpointing_enable(); base.enable_input_require_grads(); base.config.use_cache = False
inner, head = m.base_model.model.model, m.base_model.model.lm_head
params = [p_ for p_ in m.parameters() if p_.requires_grad]
opt = torch.optim.AdamW(params, lr=LR)
if os.path.exists(OUT + "/opt.pt") and start: opt.load_state_dict(torch.load(OUT + "/opt.pt"))
m.train(); m.print_trainable_parameters() if start == 0 else None
print(f"{total} micro-steps ({EPOCHS} epochs), resume at {start}", flush=True)
run_loss = []
def save(done):
    m.save_pretrained(OUT); torch.save(opt.state_dict(), OUT + "/opt.pt"); json.dump({"done": done}, open(state, "w"))
for s in range(start, total):
    ids, lab = encode(rows[order[s]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = inner(input_ids=ids).last_hidden_state[0]          # logits only for target positions: full-vocab logits over the
        pos = (lab[0, 1:] != -100).nonzero().squeeze(-1)        # whole prompt do not fit in 2 GB
        logits = head(h[:-1][pos]).float()
        loss = torch.nn.functional.cross_entropy(logits, lab[0, 1:][pos])
    if not torch.isfinite(loss):   # round-4 run hit a NaN loss once: skip that example instead of poisoning the adapter
        print("non-finite loss, skipping example", s, flush=True); continue
    (loss / ACCUM).backward(); run_loss.append(loss.item())
    if (s + 1) % ACCUM == 0:
        for g in opt.param_groups: g["lr"] = LR * min(1.0, (s + 1) / 16) * max(0.05, 1 - s / total)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(gn): opt.zero_grad(); print("non-finite grad, step skipped", flush=True); continue
        opt.step(); opt.zero_grad()
        print(f"step {s+1}/{total} loss {sum(run_loss[-ACCUM:])/ACCUM:.3f} len {ids.shape[1]} t={time.time()-t0:.0f}s", flush=True)
        if (s + 1) % (ACCUM * 2) == 0: save(s + 1)
    if time.time() - t0 > budget and (s + 1) % ACCUM == 0:
        save(s + 1); print("budget reached, resume"); break
else:
    save(total); print("training complete")
