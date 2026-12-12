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
QUIET = False
def new_log():
    global log_pos
    with open(LOG, errors="replace") as f:
        f.seek(log_pos); s = f.read(); log_pos = f.tell()
    keep = re.compile(r"prompt \d+ tokens =|conversation (disk|cache):|borrowed|slot \d+ takes|error|fail")
    return [l.strip()[:200] for l in s.splitlines() if keep.search(l)]
def ask(label, messages, think=True, max_tokens=400):
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": False,
                       "chat_template_kwargs": {"enable_thinking": think}}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    w0, t0 = nvme_written(), time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
    dt = time.time() - t0
    time.sleep(3)
    w1 = nvme_written()
    reply = (out["choices"][0]["message"].get("content") or "").strip()
    print(f"\n### {label}: wall {dt:.2f}s, nvme +{(w1 - w0) / 2**30:.2f} GiB, reply_len={len(reply)}")
    for l in new_log():
        if QUIET and "prompt" not in l: continue
        print("   ", l)
    return reply
open(LOG).close(); log_pos = len(open(LOG, errors="replace").read().encode())
import time
U = int(time.time()) % 100000 * 10
SH = "You are a helpful assistant with many tools. Answer in one word. " + text(2, 12000)
H1 = [{"role": "system", "content": SH}, {"role": "user", "content": "Hello H1. " + text(U+5, 300)}]
def turn(label, msgs, **kw): r = ask(label, msgs, **kw) or "ok"; msgs.append({"role": "assistant", "content": r})
turn("s1 H1 cold", H1)
H1.append({"role": "user", "content": "H1 question 2: " + text(U+6, 300)}); turn("s2 H1 turn 2", H1)
QUIET = True
for k in range(14):
    ask(f"s3.{k} filler {k} (evicts H1 from RAM)", [{"role": "system", "content": f"Filler {k}. " + text(U + 100 + k, 900)},
        {"role": "user", "content": text(U + 200 + k, 100)}], think=False, max_tokens=8)
QUIET = False
ask("s4 new chat H2, same system prompt (expect: borrowed from H1 file, file stays)", [{"role": "system", "content": SH}, {"role": "user", "content": "Hello H2. " + text(U+7, 300)}])
ask("s5 new chat H3 (RAM or disk borrow)", [{"role": "system", "content": SH}, {"role": "user", "content": "Hello H3. " + text(U+8, 300)}])
H1.append({"role": "user", "content": "H1 question 3: " + text(U+9, 300)}); turn("s6 back to H1 (expect: H1 file read back whole)", H1)
