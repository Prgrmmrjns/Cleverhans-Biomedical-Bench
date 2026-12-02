"""Download (once) every VitalDB track the anaesthesia tasks need into the cache.

  python prefetch_vitaldb.py --meta ../data/vitaldb_meta --cache ../data/vitaldb_cache

Only data download, no modelling. Safe to interrupt and re-run: cached tracks are
skipped. Failed tracks are retried 3 times and listed at the end.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from tasks import vitaldb as V

PROPOFOL_TRACKS = [V.BIS, V.SQI, V.SR, V.PPF_CE, V.PPF_CT, V.PPF_RATE, V.ART_MBP, V.NIBP_MBP,
                   V.HR, V.EXP_SEVO, V.EXP_DES, *V.RFTN_CE]
PHEN_TRACKS = [V.ART_MBP, V.HR, V.PHEN_RATE, V.NEPI_RATE, V.PPF_CE, V.BIS, V.MAC, *V.RFTN_CE]
# benchmark candidates (--set benchmark): ventilation -> end-tidal CO2, volatile agent -> BIS,
# remifentanil -> heart rate / pressure, inspired oxygen -> SpO2. All cases that have the outcome track.
VENT_TRACKS = ["Primus/ETCO2", "Primus/MV", "Primus/RR_CO2", "Primus/TV", "Primus/FIO2", "Primus/PEEP_MBAR",
               "Solar8000/PLETH_SPO2", V.HR, V.ART_MBP, V.NIBP_MBP, "Solar8000/BT"]
VOLATILE_TRACKS = [V.BIS, V.SQI, V.EXP_SEVO, V.EXP_DES, V.MAC, V.PPF_CE, V.HR, V.ART_MBP, V.NIBP_MBP, *V.RFTN_CE]


def fetch(store: V.TrackStore, caseid: int, tname: str) -> str | None:
    for attempt in range(3):
        try:
            store.track(caseid, tname)
            return None
        except Exception as e:  # network hiccup: back off and retry
            err = f"{caseid} {tname}: {e}"
            time.sleep(2 ** attempt)
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="../data/vitaldb_meta")
    ap.add_argument("--cache", default="../data/vitaldb_cache")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--set", choices=["registered", "benchmark"], default="registered")
    a = ap.parse_args()
    store = V.TrackStore(a.meta, a.cache)
    jobs = set()
    if a.set == "registered":
        for c in V.phenylephrine_case_ids(store):
            jobs |= {(c, n) for n in PHEN_TRACKS if store.has(c, n)}
        for c in V.propofol_case_ids(store):
            jobs |= {(c, n) for n in PROPOFOL_TRACKS if store.has(c, n)}
    else:
        for c in store.cases_with("Primus/ETCO2", "Primus/MV"):
            jobs |= {(c, n) for n in VENT_TRACKS if store.has(c, n)}
        for c in store.cases_with(V.BIS) & (store.cases_with(V.EXP_SEVO) | store.cases_with(V.EXP_DES)):
            jobs |= {(c, n) for n in VOLATILE_TRACKS if store.has(c, n)}
    jobs = sorted(jobs)
    print(f"{len(jobs)} tracks for {len({c for c, _ in jobs})} cases", flush=True)
    failed, t0 = [], time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch, store, c, n) for c, n in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            if (err := f.result()):
                failed.append(err)
            if i % 1000 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} done, {len(failed)} failed, {time.time() - t0:.0f}s", flush=True)
    print("failed:", *failed, sep="\n  ") if failed else print("all tracks cached")


if __name__ == "__main__":
    main()
