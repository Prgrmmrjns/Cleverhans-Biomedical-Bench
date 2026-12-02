"""Genotypes for the GEUVADIS lead cis-eQTL variants, fetched variant by variant.

The GEUVADIS genotype VCFs are 46 GB without an index. The same individuals are in 1000 Genomes
phase 3 (GRCh37, as GEUVADIS), whose VCFs are tabix-indexed, so single positions can be read remotely.

  uv run --no-project --python 3.12 --with pysam --with pandas --with pyarrow \
      python fetch_geuvadis_genotypes.py --out ../data/geuvadis

Writes lead_variants.parquet (one row per gene-variant pair, with the reported effect) and
lead_dosage.parquet (variants x 2,504 samples, alternative-allele count 0/1/2, -1 = missing).
The reported r is relative to the GEUVADIS coding of the allele; check its sign against the data.
"""
from __future__ import annotations

import argparse
import gzip
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pysam

KG = ("https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/"
      "ALL.chr{c}.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz")
GEUV = "https://ftp.ebi.ac.uk/pub/databases/microarray/data/experiment/GEUV/E-GEUV-1/analysis_results"
COLS = ["snp_id", "id2", "gene_id", "probe_id", "chr_snp", "chr_gene", "snp_pos", "tss_pos", "distance",
        "r", "p", "log10p"]


def best(out: str, pop: str) -> pd.DataFrame:
    name = f"{pop}.gene.cis.FDR5.best.rs137.txt.gz"
    path = os.path.join(out, name)
    if not os.path.exists(path):
        urllib.request.urlretrieve(f"{GEUV}/{name}", path)
    d = pd.read_csv(gzip.open(path, "rt"), sep="\t", names=COLS)
    d["population"] = pop[:3]
    return d


def fetch_chrom(c: str, positions: list[int], tbi_dir: str):
    """{pos: (id, ref, alt, dosage)} for the biallelic SNP at each position (None if absent)."""
    os.chdir(tbi_dir)                       # htslib stores the downloaded index in the working directory
    v = pysam.VariantFile(KG.format(c=c))
    res = {}
    for pos in positions:
        hit = None
        for attempt in range(4):
            try:
                recs = [r for r in v.fetch(c, pos - 1, pos) if r.pos == pos and len(r.alts or ()) == 1]
                break
            except OSError:
                recs = []
                v = pysam.VariantFile(KG.format(c=c))
        snps = [r for r in recs if len(r.ref) == 1 and len(r.alts[0]) == 1] or recs
        if snps:
            r = snps[0]
            g = np.array([-1 if None in s.allele_indices else sum(s.allele_indices) for s in r.samples.values()],
                         np.int8)
            hit = (r.id, r.ref, r.alts[0], g)
        res[pos] = hit
    return c, res, list(v.header.samples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data/geuvadis")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    tbi = os.path.join(out, "_tbi")
    os.makedirs(tbi, exist_ok=True)
    lead = pd.concat([best(out, "EUR373"), best(out, "YRI89")], ignore_index=True)
    lead["chr_snp"] = lead.chr_snp.astype(str)
    todo = {c: sorted(set(g.snp_pos)) for c, g in lead.groupby("chr_snp") if c in {str(i) for i in range(1, 23)}}
    print(f"{len(lead)} gene-variant pairs, {sum(map(len, todo.values()))} positions on {len(todo)} chromosomes",
          flush=True)
    rows, dos, samples = [], [], None
    with ThreadPoolExecutor(a.workers) as ex:
        for c, res, smp in ex.map(lambda kv: fetch_chrom(kv[0], kv[1], tbi), todo.items()):
            samples = samples or smp
            found = {p: h for p, h in res.items() if h is not None}
            print(f"chr{c}: {len(found)}/{len(res)} positions found", flush=True)
            for p, (rid, ref, alt, g) in found.items():
                rows.append(dict(chr_snp=c, snp_pos=p, kg_id=rid, ref=ref, alt=alt))
                dos.append(g)
    var = pd.DataFrame(rows)
    var["variant"] = var.chr_snp + ":" + var.snp_pos.astype(str)
    lead.merge(var, on=["chr_snp", "snp_pos"], how="left").to_parquet(os.path.join(out, "lead_variants.parquet"))
    pd.DataFrame(np.vstack(dos), index=var.variant, columns=samples).to_parquet(
        os.path.join(out, "lead_dosage.parquet"))
    print(f"wrote {len(var)} variants x {len(samples)} samples", flush=True)


if __name__ == "__main__":
    main()
