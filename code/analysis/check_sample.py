"""Course-only descriptive replay. Never runs the archived estimators."""
from pathlib import Path
import collections, csv, hashlib, math, subprocess, sys
root = Path(__file__).resolve().parents[2]
tables = root / "results/tables"
sample = root / "data/processed/annotated_GAB_220.csv"

def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def require(ok, message):
    if not ok:
        raise ValueError(message)

require(hashlib.sha256(sample.read_bytes()).hexdigest() ==
        "4157a1bc63c275076c3facd7318bc41266cdd0e0f5b84cb07e02314bc3891059", "sample changed")
data = rows(sample)
for key, expected in [("vowel_id",220), ("word_token_id",125), ("lexical_item_id",15)]:
    require(len(data)==220 and len({r[key] for r in data})==expected, key)
for r in data:
    require(abs(12*math.log2(float(r["mean_central_hz"]))-float(r["central_ST"]))<1e-6,r["vowel_id"])
keys = ["origin","position","modifier_type","speaker_id"]
def cell(r):
    return tuple(r[k] for k in keys)
observed = collections.Counter(map(cell,data))
reference = rows(tables/"phase7_support_cells_GAB.csv")
require(observed==collections.Counter({cell(r):int(r["Freq"]) for r in reference}),"support mismatch")
print("Verified sample, identifiers, semitone conversion and support cells.")
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=False)
counts = out/"counts.csv"
with counts.open("w",newline="",encoding="utf8") as f:
    writer=csv.writer(f)
    writer.writerow(keys+["Freq"])
    for r in reference:
        writer.writerow([*cell(r),observed[cell(r)]])
vis=root/"code/visualization"
subprocess.run([sys.executable,vis/"frequency.py",counts,out/"frequency.tex"],check=True)
if "--plots" in sys.argv:
    import shutil
    (out/"figures").mkdir()
    for phase,folder,files in [(15,"phase15_bayesian_analysis",["posterior_contrasts"]),
                               (16,"phase16_robust_bayesian",["contrasts","predictions"])]:
        (out/folder).mkdir()
        for file in files:
            shutil.copyfile(tables/f"phase{phase}_{file}.csv",out/folder/(file+".csv"))
    subprocess.run([sys.executable,vis/"paper_figures/render.py",out],cwd=out,check=True)
print("Descriptive replay complete",out)
