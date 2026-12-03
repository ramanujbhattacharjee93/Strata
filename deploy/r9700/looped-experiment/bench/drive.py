import json, sys, time, urllib.request
cfg = json.load(open(sys.argv[1])); start = float(open(sys.argv[2]).read()); age = float(sys.argv[3])
K = cfg["api_key"]; K = (K[0] if isinstance(K, list) else K).split(",")[0].strip()
H = {"Content-Type": "application/json", "Authorization": "Bearer " + K}; U = "http://127.0.0.1:%d" % cfg["port"]
while True:
    try: urllib.request.urlopen(urllib.request.Request(U + "/v1/models", headers=H), timeout=5); break
    except Exception: time.sleep(2)
ready = time.time() - start
while time.time() < start + age: time.sleep(0.2)
t0 = time.time()
b = {"model": cfg["model_name"], "max_tokens": 1800, "temperature": 0, "messages": [{"role": "user", "content":
     "Write a long, detailed technical explanation of how a commercial jet engine works, from intake to exhaust, including maintenance. Write continuous prose."}]}
r = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(b).encode(), headers=H), timeout=900))
print(json.dumps({"ready_age_s": round(ready, 1), "req_from_age": round(t0 - start, 1), "req_to_age": round(time.time() - start, 1), "tokens": r["usage"]["completion_tokens"]}))
