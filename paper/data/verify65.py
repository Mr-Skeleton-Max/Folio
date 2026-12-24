"""Verify the frozen joint checkpoint panels, shared streams, and file traffic."""
from pathlib import Path
import json, csv, math, statistics as st

data = Path(__file__).resolve().parent
def records(name):
    with (data / ("65_" + name + ".csv")).open() as f:
        return list(csv.DictReader(f))
def ppl(values):
    return math.exp(st.mean(float(v) for v in values))

paper = " ".join(" ".join(s.read_text() for s in (data.parent/"sections").glob("*.tex")).split())
def check(row):
    assert " & ".join(row) + r"\\" in paper, row

speeds = records("speed")
gens = records("free")
align = records("alignment")
assert len(speeds)==16 and len(align)==len(gens)==8
assert len({s["input"] for s in speeds})==8
def timing_rows():
    intervals=json.loads((data/"70_intervals.json").read_text())
    F,A=intervals["ssd"][1:],intervals["full"][1:]
    assert len(F)==len(A)==8
    assert sum(r["sectors"][2] for r in F)==80472032
    assert sum(sum(r[k][:2])*8 for r in F for k in ("prefill_io","decode_io"))==80466560
    peak=[0.,0.]
    for j,(f,a) in enumerate(zip(F,A)):
        assert f["k"]==a["k"]==2**(j+3)==int(gens[j]["k"])
        assert f["digest"]==a["digest"]==align[j]["digest"]
        assert f["n"]==a["n"]==256 and f["pre_n"]==a["pre_n"]
        io=f["decode_io"]
        assert sum(io[2:])*4/256==18 and sum(io[:2])*4/256<=80
        peak=[max(x,r["peak"]) for x,r in zip(peak,(f,a))]
        fields=["1M" if j==7 else str(f["k"])+"k"]
        for key,fmt in (("pre_rate",",.0f"),("rate",".2f"),("p95",".1f")):
            fields.extend(format(r[key],fmt) for r in (f,a))
        fields.extend(format(x,",.0f") for x in peak)
        fields.append(format(sum(io[:2])*4/256,".2f"))
        yield fields
def verify():
    assert sum(int(x["read_sectors"]) for x in speeds[:8])==89211040
    for row in timing_rows():check(row)
    for col in ("chunk_nll","disk_nll"):
        assert format(ppl(r[col] for r in align),".2f") in paper
    tasks=records("tasks")
    for k,n in [(8,64),(128,16)]:
        rs={r["kind"]:r for r in tasks if r["k"]==str(k) and r["texts"]==str(n)}
        fields=["1M" if k==1024 else str(k)+"k"]
        for key in ("copy","many","update"):
            r=rs[key]
            if key!="update":
                fields.append(f"{int(r['correct']):,}/{int(r['targets']):,}")
            fields.append(f"{int(r['exact']):,}/{int(r['n']):,}")
        check(fields)
    for tag in ("continuous","packed"):
        table=[r for r in records("quality") if r["panel"]==tag]
        fields=[]
        for col in ("lm","joint"):
            for row in table:
                pair=[r for r in records("paired") if r["panel"]==tag and r["k"]==row["k"]]
                assert len(pair)==int(row["n"])
                v=ppl(r[col] for r in pair)
                assert abs(v-float(row[col]))<1e-7
                fields.append(format(v,".2f"))
        check(fields)
    for mode in ("off_low","off_high"):
        r=[v for v in records("ablation") if v["mode"]==mode]
        assert len(r)==7 and format(ppl(v["after"] for v in r),".2f") in paper
    r=[x for x in records("replay") if x["k"]=="1024"]
    assert [(x["mode"],int(x["exact"]),int(x["visible"])) for x in r[:2]]==[("actual",3,173),("gold",3,473)]
    assert r[0]["seen_at_error"]==r[0]["agree_at_error"]==r[0]["n_err"]=="13"
    assert sum(int(x["exact"]) for x in r[2:])==11
    for cut in ("keep8192","keep131072"):
        a=[x for x in records("age") if x["mode"]==cut]
        assert len(a)==7 and format(ppl(x["after"] for x in a),".2f") in paper
    print("Verified 8 paired timing rows, 8 generation panels, 5 retrieval panels, 25 paired language endings and 14 interventions.")
if __name__=="__main__":verify()
