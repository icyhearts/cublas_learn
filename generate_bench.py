lines = ["M N K ta tb abc_dtype acc_dtype"]
sizes = [2**x for x in range(1, 16)]
for ta in [0, 1]:
    for tb in [0, 1]:
        for abc_dtype in ["fp16", "fp32"]:
            for acc_dtype in ["fp32"]:
                for M in sizes:
                    for N in sizes:
                        for K in sizes:
                            if abc_dtype == "fp32" and acc_dtype == "fp16":
                                pass
                            lines.append(f"{M} {N} {K} {ta} {tb} {abc_dtype} {acc_dtype}")

bench_txt = "auto_bench.txt"
open(bench_txt, 'w').write("\n".join(lines))
