"""Synthetic A/B workload for --conversation-disk-rewrite-tokens. No real data; prints no secrets."""
import json, random, re, time, urllib.request
WT = "/home/rambhatt/.local/opt/Strata-up"
cfg = json.load(open("/home/rambhatt/.local/opt/Strata-up/strata-unsloth-ud-iq4_xs.json"))
KEY, MODEL, LOG = (cfg["api_key"][0] if isinstance(cfg["api_key"], list) else cfg["api_key"]), cfg["model_name"], cfg["log"]
URL = "http://127.0.0.1:8080/v1/chat/completions"
VOCAB = ("river stone market signal harbor copper winter garden ledger engine valley lantern orbit meadow "
         "canvas timber silver thunder archive compass beacon falcon glacier summit quarry harvest pillar").split()
def text(seed, words):
    r = random.Random(seed)
    return " ".join(f"{r.choice(VOCAB)}{r.randint(0, 999)}" if i % 7 == 0 else r.choice(VOCAB) for i in range(words))
def nvme_written():
    return int(open("/sys/class/block/nvme0n1/stat").read().split()[6]) * 512
log_pos = 0
def new_log():
    global log_pos
    with open(LOG, errors="replace") as f:
        f.seek(log_pos); s = f.read(); log_pos = f.tell()
    keep = re.compile(r"prompt \d+ tokens =|conversation (disk|cache):|borrowed|slot \d+ takes|error|fail")
    return [l.strip()[:200] for l in s.splitlines() if keep.search(l)]
def ask(label, messages):
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": 400, "temperature": 0, "stream": False,
                       "chat_template_kwargs": {"enable_thinking": True}}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    w0, t0 = nvme_written(), time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
    dt = time.time() - t0
    time.sleep(3)
    w1 = nvme_written()
    reply = (out["choices"][0]["message"].get("content") or "").strip()
    print(f"\n### {label}: wall {dt:.2f}s, nvme +{(w1 - w0) / 2**30:.2f} GiB, reply_len={len(reply)}")
    for l in new_log(): print("   ", l)
    return reply
open(LOG).close(); log_pos = len(open(LOG, errors="replace").read().encode())
SA = "You are a careful analyst. Answer in one word. " + text(1, 300)
SH = "You are a helpful assistant with many tools. Answer in one word. " + text(2, 12000)
A = [{"role": "system", "content": SA}, {"role": "user", "content": text(3, 30000) + "\n\nQuestion 1: name one word above."}]
def turn(label, msgs): r = ask(label, msgs) or "ok"; msgs.append({"role": "assistant", "content": r})
turn("r1 A cold, thinking (prefill gate)", A)
A.append({"role": "user", "content": "Question 2: " + text(4, 120)}); turn("r2 A turn 2", A)
ask("r3 new chat B (A written)", [{"role": "system", "content": SH}, {"role": "user", "content": "Hello B. " + text(5, 80)}])
A.append({"role": "user", "content": "Question 3: " + text(6, 300)}); turn("r4 back to A (B written)", A)
ask("r5 new chat C (expect A kept)", [{"role": "system", "content": SH}, {"role": "user", "content": "Hello C. " + text(7, 80)}])
A.append({"role": "user", "content": "Question 4: " + text(8, 300)}); turn("r6 back to A (C must be WRITTEN, not kept as B)", A)
ask("r7 new chat D (expect A kept)", [{"role": "system", "content": SH}, {"role": "user", "content": "Hello D. " + text(9, 80)}])
A.append({"role": "user", "content": "Question 5: " + text(10, 300)}); turn("r8 back to A", A)
ask("r9 cold E (prefill gate 2)", [{"role": "system", "content": SA}, {"role": "user", "content": text(11, 45000) + "\n\nName one word above."}])
