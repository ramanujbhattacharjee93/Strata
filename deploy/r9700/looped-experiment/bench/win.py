import re, sys
for L in sys.argv[1:]:
    reqs = []; cur = None
    for s in open(L + ".log", errors="replace"):
        m = re.search(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?(\d+) generated in (\d+) ms .*?drafts accepted (\d+) of (\d+)", s)
        if m: cur = dict(zip("prompt reused read pms gen dms acc dr".split(), map(int, m.groups()))); reqs.append(cur); continue
        m = re.search(r"decode expert cache hit rate: ([\d.]+)%", s)
        if m and cur: cur["hit"] = float(m.group(1))
    for name, sl in (("decode x2", reqs[-13:-11]), ("reason x11", reqs[-11:])):
        g = sum(r["gen"] for r in sl); ms = sum(r["dms"] for r in sl); a = sum(r["acc"] for r in sl); win = g - a
        hit = sum(r.get("hit", 0) for r in sl) / len(sl)
        print(f"{L:12s} {name}: {g} tok {ms/1000:.1f}s {g/ms*1000:.1f} tok/s | tok/window {g/win:.2f} | ms/window {ms/win:.1f} | hit {hit:.1f}%")
