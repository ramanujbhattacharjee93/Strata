import json, os
D = os.path.expanduser("~/.local/state/strata-bench/loop-20261202")
for name, frac in (("A-pf050", "0.5"), ("A-pf100", "1.0")):
    c = json.load(open(f"{D}/A-stock.json")); c["args"] = c["args"] + ["--pcie-frac", frac]; c["log"] = f"{D}/{name}.log"
    p = f"{D}/{name}.json"; json.dump(c, open(p, "w"), indent=1); os.chmod(p, 0o600)
