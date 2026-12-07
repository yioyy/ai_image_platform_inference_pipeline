"""Host python3 (no nibabel needed): the two full-path runs side by side.   python3 fp_cmp.py FP_ROOT TAG_SINGLE TAG_ENS"""
import json
import os
import re
import sys

root, ts, te = sys.argv[1:4]


def load(tag):
    res = {}
    for r in json.load(open(os.path.join(root, tag, "full_path.json"))):
        st = {}
        p = os.path.join(root, tag, r["case"] + ".log")
        if os.path.exists(p):
            for line in open(p, errors="replace"):
                for key, pat in (("A", r"\[A\] done \((\d+)s\)"), ("B", r"\[B\] done \((\d+)s\)"), ("B2", r"\[B2\] Vessel 16-label done \((\d+)s\)"),
                                 ("C", r"\[C\] r3b done \((\d+)s\)"), ("reslice", r"\[D\] Reslice done \((\d+)s\)"), ("mip", r"\[D\] MIP done \((\d+)s\)"),
                                 ("all", r"All done \((\d+)s total")):
                    m = re.search(pat, line)
                    if m:
                        st[key] = int(m.group(1))
        r["stages"] = st
        res[r["case"]] = r
    return res


S, E = load(ts), load(te)
tot = {"single": [], "ens4": []}
for c in sorted(set(S) | set(E)):
    for name, R in (("single", S), ("ens4", E)):
        r = R.get(c)
        if not r:
            continue
        g = r.get("gate") or {}
        T = g.get("timing") or {}
        les = [(round(l["prob_max"], 3), l["territory"], "above" if l["above"] else "below", l.get("lora_votes"), l.get("final_label")) for l in g.get("lesions") or []]
        whole = r.get("pre_s", 0) + r.get("inf_s", 0) + r.get("post_s", 0)
        if r.get("pre") and r.get("inf") and r.get("post"):
            tot[name].append(dict(whole=whole, pre=r["pre_s"], inf=r["inf_s"], post=r["post_s"], predict_c=T.get("predict_c"), total_c=T.get("total_c"),
                                  lora=T.get("lora"), A=r["stages"].get("A"), B=r["stages"].get("B"), B2=r["stages"].get("B2")))
        print("%s %-6s pre=%s inf=%s post=%s | whole %.1f s = pre %.1f + inf %.1f + post %.1f | stages %s | C: %s | ens %s | model %s %s | detections %s | lesions %s" % (
            c, name, r.get("pre"), r.get("inf"), r.get("post"), whole, r.get("pre_s", 0), r.get("inf_s", 0), r.get("post_s", 0), r["stages"], T,
            g.get("ens_timing"), g.get("model"), g.get("model_note") or "", r.get("detections"), les))
print()
for name in ("single", "ens4"):
    v = tot[name]
    if v:
        m = lambda k: sum(x[k] for x in v if x[k] is not None) / max(1, sum(1 for x in v if x[k] is not None))  # noqa: E731
        print("%-6s n=%d complete | whole mean %.1f s (pre %.1f, inference %.1f, post %.1f) | A %.1f, B %.1f, B2 %.1f, predict_c %.1f, lora %.1f, total_c %.1f" % (
            name, len(v), m("whole"), m("pre"), m("inf"), m("post"), m("A"), m("B"), m("B2"), m("predict_c"), m("lora"), m("total_c")))
print("FP_CMP_DONE")
