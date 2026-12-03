import csv, glob, re, sys, collections
ADAPTER = re.compile(r"grouped_rmsnorm_kernel|lora_proj_a_f32_kernel|lora_proj_a_f16_kernel|workspace_proj_a_kernel|lora_proj_b_add_kernel|workspace_combine_kernel|mixer_combine_kernel|f16_to_f32_rows_kernel|workspace_combine_delta_kernel|mixer_combine_delta_kernel|gdn_ab_epilogue_kernel|loop_cd_hidden_kernel")
for L in sys.argv[1:]:
    f = glob.glob(f"prof/out-{L}/**/*kernel_trace.csv", recursive=True)
    if not f: print(L, "no trace"); continue
    rows = list(csv.DictReader(open(f[0])))
    ks = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]) for r in rows)
    t0, t1 = ks[0][0], max(k[1] for k in ks); span = (t1 - t0) / 1e9
    busy = 0; cs = ce = None
    for s, e, _ in ks:
        if cs is None or s > ce:
            if cs is not None: busy += ce - cs
            cs, ce = s, e
        else: ce = max(ce, e)
    busy += ce - cs
    cat = collections.Counter(); cnt = collections.Counter(); byname = collections.Counter(); bycnt = collections.Counter()
    for s, e, n in ks:
        c = "adapter" if ADAPTER.search(n) else ("hipblas/Cijk" if n.startswith("Cijk") or "gemm" in n.lower() and "sgemm" in n.lower() else "engine")
        cat[c] += e - s; cnt[c] += 1; nm = n.replace("(anonymous namespace)::", ""); nm = re.sub(r"^void ", "", nm).split("(")[0]; byname[nm[:90]] += e - s; bycnt[nm[:90]] += 1
    print(f"== {L}: span {span:.2f}s, kernels {len(ks)}, GPU busy {busy/1e9:.2f}s ({busy/1e9/span*100:.0f}%), idle {(span-busy/1e9):.2f}s")
    for c in cat: print(f"   {c:14s} {cat[c]/1e9:6.3f}s  {cnt[c]:7d} launches  avg {cat[c]/cnt[c]/1e3:6.1f} us")
    print("   top kernels:"); [print(f"     {v/1e9:6.3f}s {bycnt[k]:7d}x {v/bycnt[k]/1e3:8.1f}us  {k}") for k, v in byname.most_common(22)]
