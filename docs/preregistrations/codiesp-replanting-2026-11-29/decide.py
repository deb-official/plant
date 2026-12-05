"""Pre-registered dev decision (PREREG_CODIESP_REPLANT_2026-11-29.md, rule 1), from build_desc_keys.py --check_dev outputs.
Replace PLANT + D by re-planted PLANT + D in panel 9 iff, for BOTH LLMs, the seed-mean dev note-level R-precision on all
codes of re-planted PLANT + D (gamma 0.5 or 1, whichever is higher on dev, design 2.2) beats stored PLANT + D (gamma 1)."""
import json, re, statistics as st, time, hashlib, os
pat = re.compile(r'^(\S+)\s+(alone|rule gamma=0\.5|rule gamma=1)\s+never seen\s+([\d.]+)\s+seen 1-7\s+([\d.]+)\s+seen 8\+\s+([\d.]+)\s+all\s+([\d.]+)')
def load(path):
    rows = {}
    for line in open(path):
        m = pat.match(line.strip())
        if m:
            rows.setdefault(m.group(2), {})[m.group(1)] = dict(zip(("never", "1-7", "8+", "all"), map(float, m.group(3, 4, 5, 6))))
    return rows
mean = lambda rows, key="all": round(st.mean(r[key] for r in rows.values()), 2)
out, lines = {}, []
for llm, n in (("mistral", 7), ("llama", 5)):
    old, new = load(f"dev/stored_{llm}.txt"), load(f"dev/new_{llm}.txt")
    for v in ("alone", "rule gamma=0.5", "rule gamma=1"):
        assert len(old[v]) == n and len(new[v]) == n, (llm, v, len(old.get(v, {})), len(new.get(v, {})))
    g05, g1 = mean(new["rule gamma=0.5"]), mean(new["rule gamma=1"])
    gamma = 1.0 if g1 >= g05 else 0.5
    newd = new["rule gamma=1" if gamma == 1.0 else "rule gamma=0.5"]
    o = dict(seeds=n, stored_plant_d=mean(old["rule gamma=1"]), replant_d=mean(newd), replant_gamma=gamma,
             replant_d_gamma05=g05, replant_d_gamma1=g1, stored_plant_noD=mean(old["alone"]), replant_noD=mean(new["alone"]),
             by_group={k: dict(stored_plant_d=mean(old["rule gamma=1"], k), replant_d=mean(newd, k),
                               stored_plant_noD=mean(old["alone"], k), replant_noD=mean(new["alone"], k)) for k in ("never", "1-7", "8+", "all")},
             per_seed_all=dict(stored_plant_d=[r["all"] for r in old["rule gamma=1"].values()], replant_d=[r["all"] for r in newd.values()]))
    o["replant_wins"] = o["replant_d"] > o["stored_plant_d"]
    out[llm] = o
out["decision"] = "REPLACE" if all(out[l]["replant_wins"] for l in ("mistral", "llama")) else "KEEP"
out["written"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
out["prereg_md5"] = hashlib.md5(open("PREREG_CODIESP_REPLANT_2026-11-29.md", "rb").read()).hexdigest()
json.dump(out, open("DECISION.json", "w"), indent=1)
print(json.dumps(out, indent=1))
