#!/usr/bin/env python3
"""A/B for the looped adapter. Synthetic prompts only. usage: loop_ab.py CONFIG LABEL [parts...]"""
import hashlib, json, random, re, sys, time, urllib.request
CFG = json.load(open(sys.argv[1])); LABEL = sys.argv[2]
PARTS = sys.argv[3:] or ["parity", "prefill", "decode", "reason"]
KEY = CFG.get("api_key", ""); KEY = (KEY[0] if isinstance(KEY, list) else KEY).split(",")[0].strip()
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
URL = "http://127.0.0.1:%d" % CFG["port"]
OUT = open("%s.results.jsonl" % LABEL, "a")
WORDS = ("river stone copper lantern orbit maple signal harbor violet engine quiet ladder summit cobalt meadow thunder "
         "pocket marble canyon falcon ember glacier willow anchor prism tundra beacon saddle mosaic quarry").split()

def emit(d):
    d["label"] = LABEL; d["t"] = time.strftime("%H:%M:%S"); print(json.dumps(d), flush=True); OUT.write(json.dumps(d) + "\n"); OUT.flush()

def get(path):
    return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, headers=HDR), timeout=10))

def chat(content, max_tokens, timeout=3600):
    b = {"model": CFG["model_name"], "max_tokens": max_tokens, "temperature": 0, "stream": False,
         "messages": [{"role": "user", "content": content}]}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(b).encode(), headers=HDR), timeout=timeout))
    wall = time.time() - t0
    m = r["choices"][0]["message"]; h = get("/metrics")["requests"][0]
    return {"wall_s": round(wall, 1), "content": m.get("content") or "", "reasoning": m.get("reasoning_content") or m.get("reasoning") or "",
            "usage": r.get("usage"), "finish": r["choices"][0].get("finish_reason"),
            "prompt_read": h.get("prompt_read"), "prompt_ms": h.get("prompt_ms"), "decode_ms": h.get("decode_ms"),
            "decode_tok_s": h.get("decode_tok_s"), "generated": h.get("generated")}

def wait_ready():
    t0 = time.time()
    while True:
        try:
            get("/v1/models"); return round(time.time() - t0, 1)
        except Exception:
            if time.time() - t0 > 900: raise SystemExit("not ready")
            time.sleep(3)

def filler(words, seed):
    r = random.Random(seed); return " ".join("%s-%d" % (r.choice(WORDS), r.randrange(1000)) for _ in range(words))

emit({"ready_after_s": wait_ready()})
if "parity" in PARTS:
    for i, q in enumerate(["Explain in three paragraphs why the sky is blue.",
                           "Write a Python function that returns the n-th prime, with a short docstring.",
                           "List five differences between TCP and UDP."]):
        r = chat(q, 300)
        emit({"part": "parity", "i": i, "sha": hashlib.sha256((r["reasoning"] + "\x00" + r["content"]).encode()).hexdigest()[:16],
              "generated": r["generated"], "completion_tokens": (r.get("usage") or {}).get("completion_tokens"), "decode_tok_s": r["decode_tok_s"], "head": (r["reasoning"] or r["content"])[:160]})
if "prefill" in PARTS:
    for i, words in enumerate([1500, 16000, 16000]):
        r = chat("Case %d. Reference data (ignore): %s\n\nSummarize the reference data in one sentence." % (777000 + i, filler(words, 777000 + i)), 256)
        emit({"part": "prefill", "words": words, "prompt_read": r["prompt_read"], "prompt_s": round((r["prompt_ms"] or 0) / 1000, 2),
              "prefill_tok_s": round(r["prompt_read"] / r["prompt_ms"] * 1000, 1) if r.get("prompt_ms") else None,
              "decode_tok_s_longctx": r["decode_tok_s"], "generated": r["generated"]})
if "decode" in PARTS:
    for i in range(2):
        r = chat("Write a long, detailed technical explanation of how a commercial jet engine works, from intake to exhaust, "
                 "including maintenance. Write continuous prose.", 1500)
        emit({"part": "decode", "i": i, "generated": r["generated"], "decode_tok_s": r["decode_tok_s"], "wall_s": r["wall_s"]})
def boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0: return None
    j = i + 7; d = 1; k = j
    while k < len(text) and d:
        d += {"{": 1, "}": -1}.get(text[k], 0); k += 1
    v = text[j:k - 1].replace(" ", "").replace("\\dfrac", "\\frac")
    m = re.fullmatch(r"\\frac\{(\d+)\}\{(\d+)\}", v)
    return m.group(1) + "/" + m.group(2) if m else v

if "reason" in PARTS:
    probs = [("How many positive integers less than 1000 are divisible by 7 but not by 11?", "130"),
             ("Find the remainder when 3^100 is divided by 13.", "3"),
             ("What is the sum of all positive divisors of 360?", "1170"),
             ("A bag has 5 red and 7 blue balls. Two balls are drawn without replacement. What is the probability both are the same color? Give a reduced fraction.", "31/66"),
             ("How many trailing zeros does 2026! have?", "505"),
             ("In how many ways can a 2x10 board be tiled with 1x2 dominoes?", "89"),
             ("What is the smallest positive integer n such that n! is divisible by 10^10?", "45"),
             ("Every morning Aya goes for a 9-kilometer-long walk and stops at a coffee shop afterwards. When she walks at a constant speed of s kilometers per hour, the walk takes her 4 hours, including t minutes spent in the coffee shop. When she walks s+2 kilometers per hour, the walk takes her 2 hours and 24 minutes, including t minutes spent in the coffee shop. Suppose Aya walks at s+1/2 kilometers per hour. Find the number of minutes the walk takes her, including the t minutes spent in the coffee shop.", "204"),
             ("There exist real numbers x and y, both greater than 1, such that log_x(y^x) = log_y(x^(4y)) = 10. Find xy.", "25"),
             ("Jen enters a lottery by picking 4 distinct numbers from S={1,2,3,...,9,10}. 4 numbers are randomly chosen from S. She wins a prize if at least two of her numbers were 2 of the randomly chosen numbers, and wins the grand prize if all four of her numbers were the randomly chosen numbers. The probability of her winning the grand prize given that she won a prize is m/n where m and n are relatively prime positive integers. Find m+n.", "116"),
             ("Among the 900 residents of Aimeville, there are 195 who own a diamond ring, 367 who own a set of golf clubs, and 562 who own a garden spade. In addition, each of the 900 residents owns a bag of candy hearts. There are 437 residents who own exactly two of these things, and 234 residents who own exactly three of these things. Find the number of residents of Aimeville who own all four of these things.", "73")]
    tot = {"tokens": 0, "wall": 0.0, "ok": 0}
    for i, (q, ans) in enumerate(probs):
        r = chat(q + " Put the final answer in \\boxed{}.", 24000)
        got = boxed(r["content"]) or boxed(r["reasoning"])
        ct = (r.get("usage") or {}).get("completion_tokens")
        tot["tokens"] += ct or 0; tot["wall"] += r["wall_s"]; tot["ok"] += got == ans
        emit({"part": "reason", "i": i, "ok": got == ans, "got": got, "want": ans, "completion_tokens": ct,
              "decode_tok_s": r["decode_tok_s"], "wall_s": r["wall_s"], "finish": r["finish"]})
    emit({"part": "reason_total", "ok": tot["ok"], "n": len(probs), "completion_tokens": tot["tokens"], "wall_s": round(tot["wall"], 1)})
