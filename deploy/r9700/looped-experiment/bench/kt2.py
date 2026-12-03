import csv, glob, sys, collections
def union(iv):
    iv.sort(); t = 0; cs = ce = None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None: t += ce - cs
            cs, ce = s, e
        else: ce = max(ce, e)
    return t + (ce - cs if cs is not None else 0)
for L in sys.argv[1:]:
    rows = list(csv.DictReader(open(glob.glob(f"prof/out-{L}/**/*kernel_trace.csv", recursive=True)[0])))
    t0 = min(int(r["Start_Timestamp"]) for r in rows); t1 = max(int(r["End_Timestamp"]) for r in rows); span = (t1 - t0) / 1e9
    waits = [(int(r["Start_Timestamp"]), int(r["End_Timestamp"])) for r in rows if "wait_copy_i32" in r["Kernel_Name"]]
    real = [(int(r["Start_Timestamp"]), int(r["End_Timestamp"])) for r in rows if "wait_copy_i32" not in r["Kernel_Name"]]
    q = collections.Counter((r["Queue_Id"], r["Stream_Id"]) for r in rows if "wait_copy_i32" in r["Kernel_Name"])
    qr = collections.Counter((r["Queue_Id"], r["Stream_Id"]) for r in rows if "wait_copy_i32" not in r["Kernel_Name"])
    print(f"== {L}: span {span:.2f}s | real-kernel GPU busy {union(real)/1e9:.2f}s ({union(real)/1e9/span*100:.0f}%) | waits {len(waits)} total {sum(e-s for s,e in waits)/1e9:.2f}s")
    print("   wait queues/streams:", q.most_common(4)); print("   real queues/streams:", qr.most_common(4))
    # timeline: real busy per 1s bucket
    b = collections.defaultdict(list)
    for s, e in real: b[(s - t0) // 10**9].append((s, e))
    print("   real busy per second:", [round(union(b[k]) / 1e9, 2) for k in sorted(b)])
    names = collections.Counter(r["Kernel_Name"].split("<")[0].replace("void ", "").replace("strata::kernels::", "").replace("(anonymous namespace)::", "").split("(")[0] for r in rows)
    print("   per-window markers:", {k: names[k] for k in names if any(x in k for x in ("argmax", "sample", "lm_head", "mtp", "head_mix", "verify_accept", "accept"))})
