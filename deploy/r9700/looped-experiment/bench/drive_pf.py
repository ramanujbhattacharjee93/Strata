import json, random, sys, time, urllib.request
cfg = json.load(open(sys.argv[1])); start = float(open(sys.argv[2]).read()); age = float(sys.argv[3])
K = cfg["api_key"]; K = (K[0] if isinstance(K, list) else K).split(",")[0].strip()
H = {"Content-Type": "application/json", "Authorization": "Bearer " + K}; U = "http://127.0.0.1:%d" % cfg["port"]
W = ("river stone copper lantern orbit maple signal harbor violet engine quiet ladder summit cobalt meadow thunder "
     "pocket marble canyon falcon ember glacier willow anchor prism tundra beacon saddle mosaic quarry").split()
r = random.Random(777001); fill = " ".join("%s-%d" % (r.choice(W), r.randrange(1000)) for _ in range(16000))
while True:
    try: urllib.request.urlopen(urllib.request.Request(U + "/v1/models", headers=H), timeout=5); break
    except Exception: time.sleep(2)
ready = time.time() - start
while time.time() < start + age: time.sleep(0.2)
t0 = time.time()
b = {"model": cfg["model_name"], "max_tokens": 8, "temperature": 0, "messages": [{"role": "user", "content": "Case 777001. Reference data (ignore): " + fill + "\n\nSummarize the reference data in one sentence."}]}
urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(b).encode(), headers=H), timeout=900).read()
h = json.load(urllib.request.urlopen(urllib.request.Request(U + "/metrics", headers=H), timeout=10))["requests"][0]
print(json.dumps({"ready_age_s": round(ready, 1), "req_from_age": round(t0 - start, 1), "req_to_age": round(time.time() - start, 1),
                  "prompt_read": h.get("prompt_read"), "prefill_tok_s": round(h["prompt_read"] / h["prompt_ms"] * 1000, 1)}))
