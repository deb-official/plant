import re, glob
A = "$STORE/artifacts"; P = "$WORK/replant/pulled"
def best(path):
    try:
        t = open(path, errors="ignore").read()
    except Exception:
        return None
    v = [float(x) for x in re.findall(r"eval_ndcg@25.: ([0-9.]+)", t)]
    return (max(v), len(v)) if v else None
for llm, ms, seeds, pat in (("mistral", "mistral7b", range(1, 8), A + "/CODIESP-SEEDS-2026-11-22/h100-*/box/codiesp_logs_s%d/stage4.log"),
                            ("llama", "llama8b", range(1, 6), A + "/RQ6-CODIESP-2026-11-25/box-*/box/codiesp_logs_s%d/stage4.log")):
    for k in seeds:
        g = glob.glob(pat % k)
        lora = best(g[0]) if g else None
        fz = best("%s/%s_s%d/rp_%s_s%d/stage4f.log" % (P, ms, k, llm, k))
        if lora and fz:
            d = lora[0] - fz[0]
            print("%-7s s%d: LoRA-trained best %.4f (%d evals) | frozen best %.4f (%d evals) | diff %+.4f -> %s"
                  % (llm, k, lora[0], lora[1], fz[0], fz[1], d, "R2 keeps the LoRA planting" if d >= 0.01 else "frozen"))
        else:
            print("%-7s s%d: missing log (lora %s, frozen %s)" % (llm, k, lora, fz))
