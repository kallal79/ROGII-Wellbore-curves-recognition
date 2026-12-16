"""CASMI 2026 - library search by neutral mass + spectral similarity.

Candidates = train structures within PPM of the molecule's neutral mass (so other
adducts in the library still count), ranked by modified cosine + entropy
similarity, deduped on tautomer-canonical InChIKey14 like the metric.

    python solution.py --data DIR [--out FILE] [--validate N]
    python solution.py --check submission.csv [--data DIR]
"""
from __future__ import annotations

import argparse
import glob
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def _ensure_rdkit():
    # kaggle image has no rdkit -> install the wheel from metric/rdkit-2026-3-3-wheel
    try:
        import rdkit  # noqa: F401
        return
    except ImportError:
        pass
    import os
    import subprocess
    import sys
    tag = f"-cp{sys.version_info.major}{sys.version_info.minor}-"
    wheels = sorted(w for w in glob.glob("/kaggle/input/**/rdkit-*.whl", recursive=True) if tag in os.path.basename(w))
    if wheels:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", wheels[-1]], check=False)


_ensure_rdkit()
try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt

    RDLogger.DisableLog("rdApp.*")
except Exception:  # no rdkit: masses fall back to library precursors
    Chem = None

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
MZ_COL, INT_COL = "ms2_mzs", "ms2_normalized_intensities"
TOP_K = 25
PPM = 10.0              # candidate window on neutral mass
MZ_TOL = 0.02           # Da
MAX_PEAKS = 60
INTENSITY_FLOOR = 0.01
LIB_PER_STRUCTURE = 8   # per polarity
W_COSINE = 0.5          # rest = entropy sim
W_PRIOR = 0.01
W_MASS = 0.02
MAX_PRECURSOR_ERROR_PPM = 25.0
VALIDATE_N = 300
NP_LIB = "enveda-np-examples"  # timsTOF, closest to test
SEED = 0

LN2 = math.log(2.0)
ELECTRON = 0.000548579909
GROUPS = {  # monoisotopic masses
    "H": 1.00782503207, "Li": 7.01600455, "Na": 22.9897692809, "K": 38.96370668,
    "NH4": 18.03437413, "NH3": 17.0265491, "H2O": 18.0105646837, "Cl": 34.96885268,
    "Br": 78.9183371, "HCOO": 44.99765383, "FA": 46.0054793, "HCOOH": 46.0054793,
    "CH2O2": 46.0054793, "CH3COO": 59.0133039, "Hac": 60.02113, "ACN": 41.0265491,
    "CH3OH": 32.02621475, "MeOH": 32.02621475, "CO2": 43.98982924, "CO": 27.99491462,
}
ADDUCT_RE = re.compile(r"^\[(\d*)M(.*)\](\d*)([+-])$")
TERM_RE = re.compile(r"([+-])(\d*)([A-Za-z][A-Za-z0-9]*)")
EMPTY = (np.zeros(0), np.zeros(0), np.zeros(0))


def parse_adduct(text):
    # "[M+H]+" -> (mult, charge, delta) with mz = (mult*M + delta) / |charge|
    if not isinstance(text, str):
        return None
    s = text.replace(" ", "").rstrip("*")
    m = ADDUCT_RE.match(s)
    if not m:
        return None
    mult = int(m.group(1) or 1)
    charge = int(m.group(3) or 1)
    sign = 1 if m.group(4) == "+" else -1
    body, pos, delta = m.group(2), 0, 0.0
    for term in TERM_RE.finditer(body):
        if term.start() != pos or term.group(3) not in GROUPS:
            return None
        pos = term.end()
        delta += (1 if term.group(1) == "+" else -1) * int(term.group(2) or 1) * GROUPS[term.group(3)]
    if pos != len(body):
        return None
    return mult, sign * charge, delta - sign * charge * ELECTRON


def adduct_or_default(adduct, mode):
    parsed = parse_adduct(adduct)
    if parsed is None:  # unknown -> [M+H]+ / [M-H]- by charge sign, else by mode
        text = adduct.strip() if isinstance(adduct, str) else ""
        mode = mode.strip().lower() if isinstance(mode, str) else ""
        negative = text.endswith("-") or (not text.endswith("+") and mode.startswith("neg"))
        parsed = parse_adduct("[M-H]-" if negative else "[M+H]+")
    return parsed


def adduct_signature(adduct, mode):
    # [M+FA-H]-, [M+HCOO]- and [M+CH2O2-H]- should compare equal
    mult, charge, delta = adduct_or_default(adduct, mode)
    return f"{mult}|{charge}|{delta:.3f}"


def neutral_mass(mz, adduct, mode=None):
    mult, charge, delta = adduct_or_default(adduct, mode)
    return (float(mz) * abs(charge) - delta) / mult, charge > 0


_TAUTOMERS = None


def metric_key(smiles):
    # same key the scorer uses: tautomer canonical -> inchikey[:14]
    global _TAUTOMERS
    if Chem is None or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        if _TAUTOMERS is None:
            from rdkit.Chem.MolStandardize import rdMolStandardize
            _TAUTOMERS = rdMolStandardize.TautomerEnumerator()
        mol = _TAUTOMERS.Canonicalize(mol)
    except Exception:
        pass
    key = Chem.MolToInchiKey(mol)
    return key[:14] if key else None


def clean_peaks(mzs, intensities, precursor):
    # returns (mz sorted, sqrt-intensity unit norm, intensity summing to 1)
    mz = np.asarray(mzs if mzs is not None else [], dtype=np.float64).ravel()
    it = np.asarray(intensities if intensities is not None else [], dtype=np.float64).ravel()
    n = min(mz.size, it.size)
    mz, it = mz[:n], it[:n]
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    if precursor is not None and np.isfinite(precursor) and precursor > 0:
        ok &= mz <= precursor + 1.0
    mz, it = mz[ok], it[ok]
    if mz.size == 0:
        return EMPTY
    it = it / it.max()
    keep = it >= INTENSITY_FLOOR
    mz, it = mz[keep], it[keep]
    if mz.size > MAX_PEAKS:
        top = np.argpartition(it, -MAX_PEAKS)[-MAX_PEAKS:]
        mz, it = mz[top], it[top]
    order = np.argsort(mz)
    mz, it = mz[order], it[order]
    root = np.sqrt(it)
    return mz, root / np.linalg.norm(root), it / it.sum()


def similarity(a, b, shift=0.0):
    # modified cosine + unweighted entropy similarity (Li 2021); shift = prec_a - prec_b
    mz_a, s_a, p_a = a
    mz_b, s_b, p_b = b
    if mz_a.size == 0 or mz_b.size == 0:
        return 0.0
    diff = mz_a[:, None] - mz_b[None, :]
    hit = np.abs(diff) <= MZ_TOL
    if abs(shift) > MZ_TOL:
        hit |= np.abs(diff - shift) <= MZ_TOL
    ii, jj = np.nonzero(hit)
    if ii.size == 0:
        return 0.0
    if ii.size > 1:  # greedy 1:1 matching
        order = np.argsort(-(s_a[ii] * s_b[jj]), kind="stable")
        ii, jj = ii[order], jj[order]
        used_a = np.zeros(mz_a.size, dtype=bool)
        used_b = np.zeros(mz_b.size, dtype=bool)
        keep = np.zeros(ii.size, dtype=bool)
        for k in range(ii.size):
            i, j = ii[k], jj[k]
            if not used_a[i] and not used_b[j]:
                used_a[i] = used_b[j] = keep[k] = True
        ii, jj = ii[keep], jj[keep]
    cosine = min(float(np.dot(s_a[ii], s_b[jj])), 1.0)
    pa, pb = p_a[ii], p_b[jj]
    mixed = pa + pb
    matched = float(np.sum(pa * np.log(pa) + pb * np.log(pb) - mixed * np.log(mixed / 2.0)))
    unmatched = 2.0 - float(pa.sum()) - float(pb.sum())
    entropy = 1.0 - (LN2 * unmatched + matched) / (2.0 * LN2)
    return W_COSINE * cosine + (1.0 - W_COSINE) * min(max(entropy, 0.0), 1.0)


def _text(series):
    return series.astype(object).where(series.notna(), None).to_numpy()


class Library:
    def __init__(self, train_path):
        t0 = time.time()
        self.pf = pq.ParquetFile(train_path)
        names = set(self.pf.schema_arrow.names)
        missing = {"precursor_mz", "normalized_smiles", MZ_COL, INT_COL} - names
        if missing:
            raise SystemExit(f"{train_path} lacks columns {sorted(missing)}; it has {sorted(names)}")
        wanted = ["precursor_mz", "normalized_smiles", "inchikey14", "adduct", "ionization_mode",
                  "ingest_lib", "precursor_error_ppm"]
        meta = self.pf.read(columns=[c for c in wanted if c in names]).to_pandas()

        smiles = _text(meta["normalized_smiles"])
        prec = pd.to_numeric(meta["precursor_mz"], errors="coerce").to_numpy(np.float64)
        keys = _text(meta["inchikey14"]) if "inchikey14" in meta else self._keys_from_smiles(smiles)
        ok = np.array([bool(s) and bool(k) for s, k in zip(smiles, keys)]) & np.isfinite(prec)
        if "precursor_error_ppm" in meta:
            err = pd.to_numeric(meta["precursor_error_ppm"], errors="coerce").to_numpy(np.float64)
            bad = np.abs(err) > MAX_PRECURSOR_ERROR_PPM  # NaN kept
            print(f"library: dropping {int((bad & ok).sum()):,} spectra with precursor error > {MAX_PRECURSOR_ERROR_PPM:g} ppm")
            ok &= ~bad
        self.row_ids = np.flatnonzero(ok)  # parquet row numbers
        smiles, keys, prec = smiles[ok], keys[ok], prec[ok]
        none = np.full(int(ok.sum()), None, dtype=object)
        adducts = _text(meta["adduct"])[ok] if "adduct" in meta else none
        modes = _text(meta["ionization_mode"])[ok] if "ionization_mode" in meta else none
        self.row_lib = _text(meta["ingest_lib"])[ok] if "ingest_lib" in meta else none
        del meta

        # parse each distinct (adduct, mode) once
        pairs = pd.Series(list(zip(adducts, modes)))
        codes, uniq = pd.factorize(pairs)
        table = np.array([adduct_or_default(a, m) for a, m in uniq], dtype=np.float64).reshape(-1, 3)
        mult, charge, delta = table[codes, 0], table[codes, 1], table[codes, 2]
        row_mass = (prec * np.abs(charge) - delta) / mult
        self.row_prec = prec
        self.row_pos = charge > 0
        self.row_adduct = adducts
        self.row_mode = modes
        signatures = np.array([adduct_signature(a, m) for a, m in uniq], dtype=object)
        self.row_sig = signatures[codes]

        self.row_struct, s_keys = pd.factorize(pd.Series(keys, dtype=object))
        self.s_key = np.asarray(s_keys, dtype=object)
        n_struct = len(self.s_key)
        counts = (pd.DataFrame({"s": self.row_struct, "smi": smiles})
                  .value_counts().reset_index().drop_duplicates("s").sort_values("s"))
        self.s_smiles = counts["smi"].to_numpy(dtype=object)  # most common smiles per key

        fallback = pd.Series(row_mass).groupby(self.row_struct).median().to_numpy()
        self.s_mass = fallback.copy()
        if Chem is not None:
            for s, smi in enumerate(self.s_smiles):
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:  # ExactMolWt drops electrons for charged mols, add back
                    self.s_mass[s] = ExactMolWt(mol) + Chem.GetFormalCharge(mol) * ELECTRON
        self.mass_order = np.argsort(self.s_mass)
        self.sorted_mass = self.s_mass[self.mass_order]

        self.struct_order = np.argsort(self.row_struct, kind="stable")
        self.struct_start = np.searchsorted(self.row_struct[self.struct_order], np.arange(n_struct + 1))
        self._metric_keys = {}
        print(f"library: {len(self.row_ids):,} spectra, {n_struct:,} structures, "
              f"RDKit masses={'yes' if Chem is not None else 'no'} ({time.time() - t0:.0f}s)")

    @staticmethod
    def _keys_from_smiles(smiles):
        if Chem is None:
            return smiles
        cache = {}
        for smi in set(s for s in smiles if s):
            mol = Chem.MolFromSmiles(smi)
            cache[smi] = Chem.MolToInchiKey(mol)[:14] if mol is not None else smi
        return np.array([cache.get(s) for s in smiles], dtype=object)

    def struct_rows(self, s):
        return self.struct_order[self.struct_start[s]:self.struct_start[s + 1]]

    def metric_key(self, s):
        key = self._metric_keys.get(s)
        if key is None:
            key = self._metric_keys[s] = metric_key(self.s_smiles[s]) or self.s_key[s]
        return key

    def top_unique(self, ranked, mass):
        # ranked first, then nearest by mass; skip keys already used
        picks, seen, skip = [], set(), set()
        for pool in (ranked, None):
            if pool is None:
                pool = self.nearest(mass, 3 * TOP_K, skip)
            for s in pool:
                skip.add(s)
                key = self.metric_key(s)
                if key in seen:
                    continue
                seen.add(key)
                picks.append(s)
                if len(picks) == TOP_K:
                    return picks
        return picks

    def window(self, mass, ppm=PPM):
        tol = mass * ppm * 1e-6
        lo, hi = np.searchsorted(self.sorted_mass, [mass - tol, mass + tol + 1e-12])
        return self.mass_order[lo:hi]

    def nearest(self, mass, n, skip):
        pos = int(np.searchsorted(self.sorted_mass, mass))
        lo, hi = max(0, pos - n - len(skip)), min(len(self.sorted_mass), pos + n + len(skip))
        near = self.mass_order[lo:hi]
        near = near[np.argsort(np.abs(self.s_mass[near] - mass), kind="stable")]
        return [int(s) for s in near if int(s) not in skip][:n]

    def read_rows(self, local_rows, raw=False):
        local_rows = np.unique(np.asarray(list(local_rows), dtype=np.int64))
        wanted = self.row_ids[local_rows]  # sorted
        out, start = {}, 0
        if wanted.size == 0:
            return out
        for batch in self.pf.iter_batches(batch_size=50_000, columns=[MZ_COL, INT_COL]):
            lo, hi = np.searchsorted(wanted, [start, start + batch.num_rows])
            if hi > lo:
                part = batch.take(wanted[lo:hi] - start)
                mzs, ints = part.column(0).to_pylist(), part.column(1).to_pylist()
                for k in range(hi - lo):
                    r = int(local_rows[lo + k])
                    out[r] = (mzs[k], ints[k]) if raw else clean_peaks(mzs[k], ints[k], self.row_prec[r])
            start += batch.num_rows
            if start > wanted[-1]:
                break
        return out

    def predict(self, queries, exclude=None, log=True):
        # -> [(molecule_id, smiles list, key list)]; exclude = rows hidden for hold-out
        t0 = time.time()
        excluded = np.zeros(len(self.row_ids), dtype=bool) if exclude is None else exclude
        n_spec = np.bincount(self.row_struct[~excluded], minlength=len(self.s_key))
        plans, needed = [], set()
        for mol_id, group in queries.groupby("molecule_id", sort=False):
            spectra, masses = [], []
            for rec in group.itertuples(index=False):
                prec = float(rec.precursor_mz)
                adduct = getattr(rec, "adduct", None)
                mass, positive = neutral_mass(prec, adduct, getattr(rec, "ionization_mode", None))
                mode = getattr(rec, "ionization_mode", None)
                spectra.append((prec, positive, adduct_signature(adduct, mode),
                                clean_peaks(getattr(rec, MZ_COL), getattr(rec, INT_COL), prec)))
                masses.append(mass)
            mass = float(np.median(masses))
            cands = set()
            for m in masses:
                cands.update(int(s) for s in self.window(m))
            polarities = {sp[1] for sp in spectra}
            query_sigs = {sp[2] for sp in spectra}
            lib = {}
            for s in cands:
                rows = [int(r) for r in self.struct_rows(s) if not excluded[r]]
                rows.sort(key=lambda r: self.row_sig[r] not in query_sigs)  # same adduct first
                lib[s] = [r for p in polarities for r in [x for x in rows if self.row_pos[x] == p][:LIB_PER_STRUCTURE]]
                needed.update(lib[s])
            plans.append((mol_id, mass, spectra, lib))

        peaks = self.read_rows(needed) if needed else {}
        results = []
        for i, (mol_id, mass, spectra, lib) in enumerate(plans, 1):
            scored = []
            for s, rows in lib.items():
                spec_score = 0.0
                if rows:
                    best = []
                    for prec, positive, _, q in spectra:
                        best.append(max([similarity(q, peaks[r], prec - self.row_prec[r])
                                         for r in rows if self.row_pos[r] == positive] or [0.0]))
                    spec_score = float(np.mean(best))
                err = abs(self.s_mass[s] - mass) / (mass * PPM * 1e-6)
                scored.append((spec_score + W_PRIOR * math.log1p(n_spec[s]) - W_MASS * err, s))
            scored.sort(key=lambda t: (-t[0], self.s_key[t[1]]))
            picks = self.top_unique([s for _, s in scored], mass)
            results.append((mol_id, [self.s_smiles[s] for s in picks], [self.metric_key(s) for s in picks]))
            if log and (i % 100 == 0 or i == len(plans)):
                print(f"  ranked {i}/{len(plans)} molecules ({time.time() - t0:.0f}s)")
        return results


def mrr_at_k(truth_keys, predicted_keys):
    for rank, key in enumerate(predicted_keys[:TOP_K], 1):
        if key == truth_keys:
            return 1.0 / rank
    return 0.0


def _holdout_score(lib, groups, exclude):
    # groups: {mol_id: (structure, query rows)}
    query_rows = [(mol, int(r)) for mol, (_, rows) in groups.items() for r in rows]
    raw = lib.read_rows([r for _, r in query_rows], raw=True)
    queries = pd.DataFrame([{
        "molecule_id": mol, "precursor_mz": lib.row_prec[r], "adduct": lib.row_adduct[r],
        "ionization_mode": lib.row_mode[r], MZ_COL: raw[r][0], INT_COL: raw[r][1]} for mol, r in query_rows])
    return [mrr_at_k(lib.metric_key(groups[mol][0]), keys)
            for mol, _, keys in lib.predict(queries, exclude=exclude, log=False)]


def validate(lib, n, seed=SEED):
    # NP: hide enveda-np-examples spectra and query with them
    # A:  hide 1-4 spectra of a structure, keep the rest
    # B:  hide all spectra of a structure (mass + prior only)
    rng = np.random.default_rng(seed)
    summary, t0 = {}, time.time()
    np_rows = np.flatnonzero(lib.row_lib == NP_LIB)
    if np_rows.size:
        structs = np.unique(lib.row_struct[np_rows])
        structs = rng.choice(structs, size=min(n, structs.size), replace=False)
        chosen = set(int(s) for s in structs)
        exclude = np.zeros(len(lib.row_ids), dtype=bool)
        groups = {}
        for r in np_rows:
            s = int(lib.row_struct[r])
            if s in chosen:
                exclude[r] = True
                groups.setdefault(f"np_{s}", (s, []))[1].append(int(r))
        for mol in groups:  # test has max 16 spectra/molecule
            groups[mol] = (groups[mol][0], groups[mol][1][:16])
        found_elsewhere = np.mean([bool(np.any(~exclude[lib.struct_rows(s)])) for s, _ in groups.values()])
        scores = _holdout_score(lib, groups, exclude)
        summary["NP"] = float(np.mean(scores))
        print(f"hold-out NP  (enveda-np-examples hidden, n={len(scores)}): MRR@25={summary['NP']:.4f}  "
              f"[{found_elsewhere:.0%} still have spectra in other libraries]")

    counts = np.bincount(lib.row_struct, minlength=len(lib.s_key))
    eligible = np.flatnonzero(counts >= 2)
    if eligible.size:
        picks = rng.choice(eligible, size=min(n, eligible.size), replace=False)
        for scenario, part in (("A", picks[0::3].tolist() + picks[1::3].tolist()), ("B", picks[2::3].tolist())):
            exclude = np.zeros(len(lib.row_ids), dtype=bool)
            groups = {}
            for s in part:
                rows = rng.permutation(lib.struct_rows(s))
                q = rows[:min(4, max(1, len(rows) // 2))]
                exclude[rows if scenario == "B" else q] = True
                groups[f"{scenario}_{s}"] = (int(s), [int(r) for r in q])
            if groups:
                scores = _holdout_score(lib, groups, exclude)
                summary[scenario] = float(np.mean(scores))
                label = "other spectra kept" if scenario == "A" else "all spectra hidden"
                print(f"hold-out {scenario}   ({label}, n={len(scores)}): MRR@25={summary[scenario]:.4f}")
    if not summary:
        print("validate: no usable hold-out; skipped")
    else:
        print(f"validation took {time.time() - t0:.0f}s")
    return summary


def check_submission(sub, expected_ids=None):
    # empty list = ok
    problems = []
    if list(sub.columns[:2]) != ["molecule_id", "smiles"] or len(sub.columns) != 2:
        problems.append(f"columns must be exactly molecule_id,smiles (got {list(sub.columns)})")
        return problems
    if sub.empty:
        problems.append("submission is empty")
    if sub.isna().any().any():
        problems.append("contains empty values")
    if sub["molecule_id"].duplicated().any():
        problems.append("duplicate molecule_id rows")
    guesses = sub["smiles"].fillna("").astype(str).str.split(";")
    if (guesses.map(len) > TOP_K).any():
        problems.append(f"a row has more than {TOP_K} guesses")
    if guesses.map(lambda g: any(not x.strip() for x in g)).any():
        problems.append("a row contains an empty guess")
    if expected_ids is not None:
        missing = set(expected_ids) - set(sub["molecule_id"])
        extra = set(sub["molecule_id"]) - set(expected_ids)
        if missing:
            problems.append(f"{len(missing)} test molecules missing")
        if extra:
            problems.append(f"{len(extra)} molecule_ids not in test")
    return problems


def find_data_dir(arg):
    if arg:
        return Path(arg)
    hits = sorted(glob.glob("/kaggle/input/**/test.parquet", recursive=True),
                  key=lambda p: (COMPETITION.lower() not in p.lower(), len(p)))
    if hits:
        return Path(hits[0]).parent
    return Path("data/raw")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder with train.parquet and test.parquet")
    ap.add_argument("--out", help="submission path")
    ap.add_argument("--validate", type=int, help="hold-out size (default: %d on Kaggle, 0 locally)" % VALIDATE_N)
    ap.add_argument("--check", help="only check an existing submission file")
    args, _ = ap.parse_known_args(argv)  # jupyter passes -f
    data = find_data_dir(args.data)
    test_path = data / "test.parquet"

    if args.check:
        ids = pd.read_parquet(test_path, columns=["molecule_id"])["molecule_id"].unique() if test_path.exists() else None
        problems = check_submission(pd.read_csv(args.check), ids)
        print("\n".join(problems) if problems else f"{args.check}: format OK")
        return 1 if problems else 0

    on_kaggle = Path("/kaggle/working").exists()
    out = Path(args.out) if args.out else Path("/kaggle/working/submission.csv" if on_kaggle else "outputs/submission.csv")
    n_val = args.validate if args.validate is not None else (VALIDATE_N if on_kaggle else 0)
    print(f"data: {data}")
    lib = Library(data / "train.parquet")
    if n_val:
        try:  # don't lose the submission over validation
            validate(lib, n_val)
        except Exception as exc:
            print(f"validation skipped after error: {exc!r}")
    test = pd.read_parquet(test_path)
    print(f"test: {len(test):,} spectra, {test['molecule_id'].nunique():,} molecules")
    results = lib.predict(test)
    sub = pd.DataFrame({"molecule_id": [m for m, _, _ in results],
                        "smiles": [";".join(smiles) for _, smiles, _ in results]})
    problems = check_submission(sub, test["molecule_id"].unique())
    if problems:
        raise SystemExit("submission failed checks: " + "; ".join(problems))
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"wrote {out} ({len(sub)} molecules, format OK)")
    return 0


if __name__ == "__main__":
    status = main()
    if status:
        raise SystemExit(status)
