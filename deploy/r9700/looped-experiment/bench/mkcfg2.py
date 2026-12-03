import json, os, copy
D = os.path.expanduser("~/.local/state/strata-bench/loop-20261202")
def mk(src, dst, env=None, exe=None, log=None):
    c = json.load(open(f"{D}/{src}.json"))
    c["env"] = {**c["env"], **(env or {})}
    if exe: c["exe"] = exe
    c["log"] = log or f"{D}/{dst}.log"
    p = f"{D}/{dst}.json"; json.dump(c, open(p, "w"), indent=1); os.chmod(p, 0o600)
mk("A-stock", "A-devhits", {"STRATA_VERIFY_DEVICE_HITS": "1"})
mk("C-loop-T2", "C-devhits", {"STRATA_VERIFY_DEVICE_HITS": "1"})
for L, src in (("B", "B-loopbin-noadapter"), ("C", "C-loop-T2")):
    os.makedirs(f"{D}/prof2", exist_ok=True)
    w = f"{D}/prof2/wrap-{L}.sh"
    open(w, "w").write(f"""#!/bin/sh
date +%s.%N > {D}/prof2/start-{L}
exec /opt/rocm/core-10.1/bin/rocprofv3 --kernel-trace --memory-copy-trace --output-format csv -P 200:15:1 -d {D}/prof2/out-{L} -o prof -- /home/rambhatt/.local/opt/Strata-loop/bin/strata-loop "$@"
""")
    os.chmod(w, 0o755)
    c = json.load(open(f"{D}/{src}.json")); c["exe"] = w; c["log"] = f"{D}/prof2/{L}.log"
    c["env"] = {**c["env"], "STRATA_PREFILL_TIMING": "1"}
    p = f"{D}/prof2/{L}.json"; json.dump(c, open(p, "w"), indent=1); os.chmod(p, 0o600)
