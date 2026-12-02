"""Download the omics sources of the benchmark (data only, no modelling). Safe to re-run: finished files are skipped.

  python fetch_omics.py --out ../data            # everything
  python fetch_omics.py --out ../data --only geuvadis

Sources
- DepMap 24Q4 Public, figshare doi:10.25452/figshare.plus.27993248.v1, CC BY 4.0 (checked against figshare MD5)
- CCLE proteomics (Nusinov et al., Cell 2020), Gygi lab; no licence stated on the page: do not redistribute
- GDSC2 fitted dose response, release 8.5 (cancerrxgene.org); academic, non-commercial terms
- GEUVADIS (Lappalainen et al., Nature 2013), ArrayExpress E-GEUV-1, open: expression, cis-eQTL tables, sample sheet
  (genotypes are fetched per variant by fetch_geuvadis_genotypes.py, not as 46 GB of VCF files)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import urllib.request

DEPMAP_ARTICLE = 27993248
DEPMAP_FILES = ["README.txt", "Model.csv", "ModelCondition.csv", "OmicsProfiles.csv", "OmicsCNGene.csv",
                "OmicsExpressionProteinCodingGenesTPMLogp1.csv", "OmicsSomaticMutationsMatrixHotspot.csv",
                "OmicsSomaticMutationsMatrixDamaging.csv"]
OTHER = {
    "depmap/protein_quant_current_normalized.csv.gz":
        "https://gygi.hms.harvard.edu/data/ccle/protein_quant_current_normalized.csv.gz",
    "depmap/GDSC2_fitted_dose_response_27Oct23.xlsx":
        "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC2_fitted_dose_response_27Oct23.xlsx",
}
GEUV = "https://ftp.ebi.ac.uk/pub/databases/microarray/data/experiment/GEUV/E-GEUV-1"
GEUVADIS = {f"geuvadis/{n}": f"{GEUV}/analysis_results/{n}" for n in (
    "GD462.GeneQuantRPKM.50FN.samplename.resk10.txt.gz", "EUR373.gene.cis.FDR5.best.rs137.txt.gz",
    "EUR373.gene.cis.FDR5.all.rs137.txt.gz", "YRI89.gene.cis.FDR5.best.rs137.txt.gz",
    "YRI89.gene.cis.FDR5.all.rs137.txt.gz", "GeuvadisRNASeqAnalysisFiles_README.txt", "README")}
GEUVADIS["geuvadis/E-GEUV-1.sdrf.txt"] = f"{GEUV}/E-GEUV-1.sdrf.txt"


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get(url: str, path: str, want_md5: str | None = None, size: int | None = None) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and (size is None or os.path.getsize(path) == size):
        if not want_md5 or md5(path) == want_md5:
            return "have"
    part = path + ".part"       # curl resumes a partial file; a finished file is renamed
    r = subprocess.run(["curl", "-sSL", "-C", "-", "--retry", "30", "--retry-delay", "10", "--retry-all-errors",
                        "-o", part, url])
    if r.returncode:
        return f"FAILED (curl {r.returncode})"
    if want_md5 and md5(part) != want_md5:
        return "FAILED (checksum)"
    os.replace(part, path)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data")
    ap.add_argument("--only", choices=["depmap", "geuvadis"], default=None)
    a = ap.parse_args()
    jobs = []
    if a.only in (None, "geuvadis"):
        jobs += [(u, os.path.join(a.out, p), None, None) for p, u in GEUVADIS.items()]
    if a.only in (None, "depmap"):
        jobs += [(u, os.path.join(a.out, p), None, None) for p, u in OTHER.items()]
        with urllib.request.urlopen(f"https://api.figshare.com/v2/articles/{DEPMAP_ARTICLE}", timeout=60) as r:
            art = json.load(r)
        files = {f["name"]: f for f in art["files"]}
        for n in sorted(DEPMAP_FILES, key=lambda n: files[n]["size"]):       # small files first
            f = files[n]
            jobs.append((f["download_url"], os.path.join(a.out, "depmap", n), f.get("computed_md5"), f["size"]))
    for url, path, m, size in jobs:
        print(f"{os.path.relpath(path, a.out):70s} {get(url, path, m, size)}", flush=True)


if __name__ == "__main__":
    main()
