import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solution as S  # noqa: E402

PROTON = 1.007276466812
# theophylline / theobromine / paraxanthine are isomers (C7H8N4O2): mass alone cannot separate them
ISOMERS = {"theophylline": "Cn1c(=O)c2[nH]cnc2n(C)c1=O",
           "theobromine": "Cn1cnc2c1c(=O)[nH]c(=O)n2C",
           "paraxanthine": "Cn1cnc2c1c(=O)n(C)c(=O)[nH]2"}
OTHERS = {"tyramine": "NCCc1ccc(O)cc1", "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"}
FILLERS = {f"alkanol{k}": "C" * k + "O" for k in range(1, 31)}


def ik14(smi):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smi))[:14]


def fake_peaks(rng, prec, n=12):
    return np.sort(rng.uniform(20, max(prec - 5, 25), n)).round(4), rng.uniform(0.05, 1, n).round(4)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    rng = np.random.default_rng(7)
    root = tmp_path_factory.mktemp("data")
    train, test = [], []
    for name, smi in {**ISOMERS, **OTHERS, **FILLERS}.items():
        prec = ExactMolWt(Chem.MolFromSmiles(smi)) + PROTON
        mz, it = fake_peaks(rng, prec)
        copies = 3 if name in ISOMERS or name in OTHERS else 1
        for c in range(copies):
            lib = "enveda-np-examples" if c == 0 and name in ("theophylline", "tyramine") else "fixture"
            train.append({"spectrum_id": f"{name}_{c}", "molecule_id": name, "precursor_mz": prec,
                          "adduct": "[M+H]+", "ionization_mode": "positive", "normalized_smiles": smi,
                          "inchikey14": ik14(smi), "ingest_lib": lib, "precursor_error_ppm": 0.5,
                          "ms2_mzs": mz + rng.normal(0, 0.002, mz.size),
                          "ms2_normalized_intensities": it * rng.uniform(0.8, 1.2, it.size)})
        if name in ("theophylline", "tyramine"):
            # unknown: two noisy spectra of the same molecule, one as a sodium adduct
            test.append({"spectrum_id": f"t_{name}_h", "molecule_id": f"m_{name}", "precursor_mz": prec,
                         "adduct": "[M+H]+", "ionization_mode": "positive",
                         "ms2_mzs": mz + rng.normal(0, 0.003, mz.size),
                         "ms2_normalized_intensities": it * rng.uniform(0.7, 1.3, it.size)})
            na = prec - PROTON + 22.989221
            test.append({"spectrum_id": f"t_{name}_na", "molecule_id": f"m_{name}", "precursor_mz": na,
                         "adduct": "[M+Na]+", "ionization_mode": "positive",
                         "ms2_mzs": mz + (na - prec), "ms2_normalized_intensities": it})
    pd.DataFrame(train).to_parquet(root / "train.parquet", row_group_size=16)
    pd.DataFrame(test).to_parquet(root / "test.parquet")
    return root


def test_adduct_masses():
    assert S.parse_adduct("[M+H]+") == pytest.approx((1, 1, 1.007276), abs=1e-5)
    assert S.parse_adduct("[M-H]-") == pytest.approx((1, -1, -1.007276), abs=1e-5)
    assert S.parse_adduct("[M+Na]+")[2] == pytest.approx(22.989221, abs=1e-5)
    assert S.parse_adduct("[M+FA-H]-")[2] == pytest.approx(44.998203, abs=1e-5)
    assert S.parse_adduct("[M+HCOO]-")[2] == pytest.approx(44.998203, abs=1e-5)
    assert S.parse_adduct("[M+H-H2O]+")[2] == pytest.approx(1.007276 - 18.010565, abs=1e-5)
    assert S.parse_adduct("[2M+H]+")[0] == 2
    assert S.parse_adduct("[M+2H]2+")[1] == 2
    assert S.parse_adduct("[M+Xyz]+") is None and S.parse_adduct(None) is None


def test_all_ten_official_test_adducts():
    # (adduct, m/z of a neutral of mass 300.0) computed from standard ion masses
    expected = {"[M+H]+": 301.007276, "[M+NH4]+": 318.033826, "[M-H2O+H]+": 282.996712,
                "[M-2H2O+H]+": 264.986147, "[M+Na]+": 322.989221, "[M+K]+": 338.963158,
                "[M-H]-": 298.992724, "[M-H2O-H]-": 280.982159, "[M+CH2O2-H]-": 344.998203,
                "[M+Cl]-": 334.969402}
    for adduct, mz in expected.items():
        mult, z, d = S.parse_adduct(adduct)
        assert (mult * 300.0 + d) / abs(z) == pytest.approx(mz, abs=2e-6), adduct
        assert S.neutral_mass(mz, adduct)[0] == pytest.approx(300.0, abs=2e-6)
        assert S.neutral_mass(mz, adduct)[1] == adduct.endswith("+")


def test_metric_key_merges_tautomers_like_the_scorer():
    keto, enol = "CC(C)=O", "C=C(C)O"
    assert ik14(keto) != ik14(enol)  # plain InChIKey14 differs...
    assert S.metric_key(keto) == S.metric_key(enol)  # ...the metric treats them as one answer
    glucose = ("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "OCC1OC(O)C(O)C(O)C1O")
    assert S.metric_key(glucose[0]) == S.metric_key(glucose[1]) == "WQZGKKKJIJFFOK"  # example from the rules
    assert S.metric_key("not a smiles") is None


def test_tautomer_duplicates_use_one_slot(tmp_path):
    rng = np.random.default_rng(3)
    rows = []
    for name, smi in {"acetone": "CC(C)=O", "enol": "C=C(C)O", "propanal": "CCC=O", **FILLERS}.items():
        prec = ExactMolWt(Chem.MolFromSmiles(smi)) + PROTON
        mz, it = fake_peaks(rng, prec, 6)
        rows.append({"molecule_id": name, "precursor_mz": prec, "adduct": "[M+H]+", "normalized_smiles": smi,
                     "inchikey14": ik14(smi), "ms2_mzs": mz, "ms2_normalized_intensities": it})
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    lib = S.Library(tmp_path / "train.parquet")
    query = pd.DataFrame([{**rows[0], "molecule_id": "q"}])
    [(_, smiles, keys)] = lib.predict(query, log=False)
    assert len(keys) == len(set(keys)) == 25
    assert sum(s in ("CC(C)=O", "C=C(C)O") for s in smiles) == 1
    assert S.metric_key(smiles[0]) == S.metric_key("CC(C)=O") and "CCC=O" in smiles[:3]


def test_unknown_adduct_polarity():
    pos, neg = S.parse_adduct("[M+H]+"), S.parse_adduct("[M-H]-")
    assert S.adduct_or_default(None, None) == pos  # missing mode is not "negative"
    assert S.adduct_or_default("[M+H-C6H10O5]+", None) == pos  # unparsed but clearly positive
    assert S.adduct_or_default("[M+Hex-H]-", "positive") == neg  # stated charge sign wins
    assert S.adduct_or_default(None, "Negative") == neg
    assert S.adduct_or_default(float("nan"), float("nan")) == pos
    assert S.adduct_signature("[M+FA-H]-", None) == S.adduct_signature("[M+HCOO]-", None) \
        == S.adduct_signature("[M+CH2O2-H]-", "negative")


def _spectrum_row(smi, mz, it, adduct, **extra):
    mult, z, d = S.parse_adduct(adduct)
    mol = Chem.MolFromSmiles(smi)
    mass = ExactMolWt(mol) + Chem.GetFormalCharge(mol) * S.ELECTRON
    return {"precursor_mz": (mult * mass + d) / abs(z), "adduct": adduct, "normalized_smiles": smi,
            "inchikey14": ik14(smi), "ms2_mzs": np.asarray(mz, float), "ms2_normalized_intensities": np.asarray(it, float),
            **extra}


def test_negative_queries_keep_negative_library_spectra(tmp_path):
    # true structure: 10 positive spectra stored before its 2 negative ones; isomer matches both ~60%
    true, iso = ISOMERS["theophylline"], ISOMERS["theobromine"]
    pos = ([60.0, 80.0, 100.0, 120.0, 140.0], [1, 1, 1, 1, 1])
    neg = ([65.0, 85.0, 105.0, 125.0, 145.0], [1, 1, 1, 1, 1])
    half_pos = ([60.0, 80.0, 100.0, 51.0, 53.0], [1, 1, 1, 1, 1])
    half_neg = ([65.0, 85.0, 105.0, 57.0, 59.0], [1, 1, 1, 1, 1])
    rows = [_spectrum_row(true, *pos, "[M+H]+") for _ in range(10)]
    rows += [_spectrum_row(true, *neg, "[M-H]-") for _ in range(2)]
    rows += [_spectrum_row(iso, *half_pos, "[M+H]+"), _spectrum_row(iso, *half_neg, "[M-H]-")]
    rows += [_spectrum_row(smi, [30.0], [1.0], "[M+H]+") for smi in FILLERS.values()]
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    lib = S.Library(tmp_path / "train.parquet")
    query = pd.DataFrame([{**rows[0], "molecule_id": "q"}, {**rows[10], "molecule_id": "q"}])
    [(_, smiles, _)] = lib.predict(query, log=False)
    assert ik14(smiles[0]) == ik14(true)


def test_charged_structure_found_by_mass(tmp_path):
    quat = "C[N+](C)(C)C"
    rows = [_spectrum_row(quat, [58.0655], [1.0], "[M]+")]
    rows += [_spectrum_row(smi, [30.0], [1.0], "[M+H]+") for smi in FILLERS.values()]
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    lib = S.Library(tmp_path / "train.parquet")
    assert len(lib.window(S.neutral_mass(rows[0]["precursor_mz"], "[M]+")[0], ppm=2)) == 1
    [(_, smiles, _)] = lib.predict(pd.DataFrame([{**rows[0], "molecule_id": "q"}]), log=False)
    assert smiles[0] == quat


def test_mislabelled_library_spectra_dropped(tmp_path):
    rows = [{"precursor_mz": 181.07, "normalized_smiles": "Cn1c(=O)c2[nH]cnc2n(C)c1=O", "inchikey14": "X",
             "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0], "precursor_error_ppm": e}
            for e in (1.0, -3.0, 80.0, None)]
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    assert len(S.Library(tmp_path / "train.parquet").row_ids) == 3


def test_neutral_mass_round_trip():
    m = ExactMolWt(Chem.MolFromSmiles(OTHERS["caffeine"]))
    for adduct in ("[M+H]+", "[M+Na]+", "[M-H]-", "[M+2H]2+", "[2M+H]+"):
        mult, z, d = S.parse_adduct(adduct)
        mass, positive = S.neutral_mass((mult * m + d) / abs(z), adduct)
        assert mass == pytest.approx(m, abs=1e-6) and positive == (z > 0)
    assert S.neutral_mass(195.0877, "weird", "negative")[1] is False


def test_similarity_bounds_and_shift():
    rng = np.random.default_rng(1)
    mz, it = fake_peaks(rng, 300)
    a = S.clean_peaks(mz, it, 300)
    assert S.similarity(a, a) == pytest.approx(1.0)
    assert S.similarity(a, S.clean_peaks(mz + 7.3, it, 300)) == 0.0
    shifted = S.clean_peaks(mz + 21.98, it, 321.98)
    assert S.similarity(shifted, a, shift=21.98) == pytest.approx(1.0)
    assert S.similarity(a, S.EMPTY) == 0.0
    noisy = S.clean_peaks(mz + 0.004, it * 1.1, 300)
    assert 0.95 < S.similarity(a, noisy) <= 1.0


def test_clean_peaks_filters():
    mz, s, p = S.clean_peaks([50, 100, 150, 400, np.nan], [0.9, 100, 0.5, 50, 3], 200)
    assert list(mz) == [100]  # 50 below 1% floor, 150 below floor, 400 above precursor, NaN dropped
    assert p.sum() == pytest.approx(1) and np.linalg.norm(s) == pytest.approx(1)


def test_end_to_end_picks_right_isomer(dataset, tmp_path):
    out = tmp_path / "submission.csv"
    assert S.main(["--data", str(dataset), "--out", str(out)]) == 0
    sub = pd.read_csv(out).set_index("molecule_id")
    for name, smi in (("theophylline", ISOMERS["theophylline"]), ("tyramine", OTHERS["tyramine"])):
        guesses = sub.loc[f"m_{name}", "smiles"].split(";")
        assert len(guesses) == 25
        assert ik14(guesses[0]) == ik14(smi)
        assert len({ik14(g) for g in guesses}) == 25  # no slot wasted on duplicates
    theo = sub.loc["m_theophylline", "smiles"].split(";")
    assert {ik14(g) for g in theo[:3]} == {ik14(s) for s in ISOMERS.values()}  # isomers ranked next
    assert S.main(["--check", str(out), "--data", str(dataset)]) == 0


def test_validation_runs(dataset):
    lib = S.Library(dataset / "train.parquet")
    summary = S.validate(lib, 50)
    assert summary["NP"] == pytest.approx(1.0)  # hidden enveda-np spectra found via other libraries
    assert summary["A"] == pytest.approx(1.0)  # held-out spectra find their own structure
    assert 0.0 <= summary["B"] <= 1.0


def test_check_submission_catches_errors():
    ok = pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["C;CC", "O"]})
    assert S.check_submission(ok, ["a", "b"]) == []
    assert S.check_submission(pd.concat([ok, ok.head(1)]))
    assert S.check_submission(pd.DataFrame({"molecule_id": ["a"], "smiles": [";".join(["C"] * 26)]}))
    assert S.check_submission(pd.DataFrame({"molecule_id": ["a"], "smiles": [None]}))
    assert S.check_submission(ok, ["a", "b", "c"])
    assert S.check_submission(pd.DataFrame({"id": ["a"], "smiles": ["C"]}))
