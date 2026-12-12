"""Phase 6: check the numbers of the manuscript against the stored results.

1. Every table of manuscript/manuscript.md (Tables 2 to 7) and manuscript/supplementary.md (Tables S1 to S5) is rebuilt
   from the result files with src/faz6_tablolar.py and has to be present, character for character.
2. A list of statements in the text is checked: every listed value has to occur in the paragraph that starts with
   the given words.

Nothing is changed; the exit code is 1 when a mismatch is found.

    python src\\faz6_dogrula.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import faz6_tablolar as T

ROOT = Path(__file__).resolve().parents[1]
MAIN_TABLES = ("models", "primary", "tests", "external", "mamba", "snn")
SUPP_TABLES = ("s_internal", "s_sens", "s_seeds", "s_tol", "s_hparams")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="faz5")
    args = ap.parse_args()
    D = T.load(args.tag)
    r = D["r"]
    M, E, S, EFF = r["models"], r["exploratory"], r["sensitivity"], r["efficiency"]
    text = (ROOT / "manuscript" / "manuscript.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    supp_path = ROOT / "manuscript" / "supplementary.md"
    supp = supp_path.read_text(encoding="utf-8").replace("\r\n", "\n") if supp_path.exists() else None
    f3, f2, n0, pv = T.f3, T.f2, T.n0, T.pv
    bad: list[str] = []
    n = 0

    # ---- 1. tables
    for name in MAIN_TABLES:
        n += 1
        if T.TABLES[name](D) not in text:
            bad.append(f"Makale: '{name}' tablosu sonuç dosyalarından üretilen tabloyla aynı değil")
    if supp is None:
        bad.append("manuscript/supplementary.md bulunamadı")
    else:
        for name in SUPP_TABLES:
            n += 1
            if T.TABLES[name](D) not in supp:
                bad.append(f"Ek dosya: '{name}' tablosu sonuç dosyalarından üretilen tabloyla aynı değil")

    # ---- 2. statements in the text
    paras = text.split("\n\n")

    def inside(start: str, values: dict[str, str]) -> None:
        nonlocal n
        hit = [p for p in paras if p.startswith(start)]
        if len(hit) != 1:
            bad.append(f"Metin: '{start}' ile başlayan paragraf sayısı {len(hit)}")
            return
        for what, v in values.items():
            n += 1
            if v not in hit[0]:
                bad.append(f"Metin ({start[:45]}...): {what} = {v} paragrafta yok")

    def bd(m: str, d: str) -> dict:
        return M[m]["by_dataset"][d]

    def dev(k: str) -> dict:
        return T.dev_row(D, k)

    def pp(m: str, rule: str, key: str) -> float:
        return S["postprocessing"][m][rule][key]

    H1, H3 = r["tests"]["H1"], r["tests"]["H3"]
    H2 = {t["b"]: t for t in r["tests"]["H2"]}
    rest = [t["diff"] for b, t in H2.items() if b not in ("crnn", "transformer", "rr_lstm")]

    inside("**Results.** Duration-level F1", {
        "H1 P2 farkı": f3(H1[1]["diff"]), "alt": f3(H1[1]["ci"][0]), "üst": f3(H1[1]["ci"][1]),
        "mamba - rr_lstm": f3(H1[3]["diff"]), "alt2": f3(H1[3]["ci"][0]), "üst2": f3(H1[3]["ci"][1]),
        "snn - rr_lstm": f3(H3["diff"]), "alt3": f3(H3["ci"][0]), "üst3": f3(H3["ci"][1])})
    inside("On the development data (Table 2)", {f"kat dışı U, {k}": f3(dev(k)["oof_U"])
                                                for k in ("rr_lstm", "crnn", "unet", "transformer", "mamba", "snn")})
    inside("Table 3 gives the primary endpoints", {
        **{f"P1 {k}": f3(M[k]["P1"]) for k in ("crnn", "rr_lstm", "mamba")},
        **{f"P2 {k}": f3(M[k]["P2"]) for k in ("rr_lstm", "mamba", "crnn", "transformer", "snn", "unet")}})
    inside("Table 4 lists all pre-specified tests", {
        "H1 P2": f3(H1[1]["diff"]), "H1 P1": f3(H1[0]["diff"]), "H1 P1 alt": f3(H1[0]["ci"][0]), "H1 P1 üst": f3(H1[0]["ci"][1]),
        "p": pv(H1[0]["p"]), "Holm p": pv(H1[0]["p_holm"]), "mamba - rr P1": f3(H1[2]["diff"]), "mamba - rr P2": f3(H1[3]["diff"])})
    inside("H2 was supported for nine of ten baselines", {
        "crnn": f3(H2["crnn"]["diff"]), "crnn Holm": pv(H2["crnn"]["p_holm"]), "transformer": f3(H2["transformer"]["diff"]),
        "transformer Holm": pv(H2["transformer"]["p_holm"]), "en küçük": f3(min(rest)), "en büyük": f3(max(rest))})
    inside("H3 was not supported", {"fark": f3(-H3["diff"]), "alt sınır": f3(H3["lower_one_sided_95"]),
                                    "GA alt": f3(H3["ci"][0]), "GA üst": f3(H3["ci"][1])})
    inside("At the episode level the same predictions were poor", {
        **{f"SHDB-AF tahmin atak sayısı, {k}": n0(bd(k, "SHDB-AF")["n_pred_ep"]) for k in ("rr_lstm", "mamba", "crnn", "mamba_ctx30s")},
        "PÖD en düşük": f3(min(bd(k, "SHDB-AF")["ep_ppv"] for k in T.MAIN)),
        "PÖD en yüksek": f3(max(bd(k, "SHDB-AF")["ep_ppv"] for k in T.MAIN))})
    inside("Exploratory analyses, run after the primary results were seen", {
        **{f"10 sn P2 {k}": f3(pp(k, "10s_10s", "P2")) for k in ("rr_lstm", "mamba", "crnn", "snn")},
        **{f"10 sn P1 {k}": f3(pp(k, "10s_10s", "P1")) for k in ("rr_lstm", "mamba", "crnn", "snn")},
        **{f"klinik P2 {k}": f3(S["clinical"][k]["P2"]) for k in ("rr_lstm", "mamba", "snn", "crnn")}})
    inside("Context length had the largest effect", {
        **{f"P2 {k}": f3(M[k]["P2"]) for k in ("mamba_ctx30s", "mamba_ctx5min", "mamba_ctx30min", "mamba")},
        "5 dk - tam": f3(E["mamba_ctx5min__vs__mamba"]["P2"]["diff"]),
        **{f"SHDB-AF atak, {k}": n0(bd(k, "SHDB-AF")["n_pred_ep"]) for k in ("mamba_ctx30s", "mamba_ctx5min", "mamba")},
        "NSRDB 30 sn": f2(bd("mamba_ctx30s", "NSRDB")["ep_per_hour"]), "NSRDB tam": f2(bd("mamba", "NSRDB")["ep_per_hour"])})
    inside("The other ablations were smaller", {
        "çift yönlü P1": f3(M["mamba_bidir"]["P1"]), "çift yönlü fark": f3(E["mamba_bidir__vs__mamba"]["P2"]["diff"]),
        "RR P2": f3(M["mamba_rr"]["P2"]), "EKG+RR P2": f3(M["mamba_ecgrr"]["P2"]),
        "2 blok": f3(E["mamba_layers_a__vs__mamba"]["P2"]["diff"]), "6 blok": f3(E["mamba_layers_b__vs__mamba"]["P2"]["diff"])})
    inside("The ranking of the models depended on the database", {
        **{f"{d} {k}": f3(bd(k, d)["ep_f1"]) for d in T.EXT for k in ("rr_lstm", "mamba")},
        "AFDB snn": f3(bd("snn", "AFDB")["ep_f1"]), "LTAFDB < 30 sn": n0(bd("mamba", "LTAFDB")["n_lt30"]),
        "mamba %": f"{100 * bd('mamba', 'LTAFDB')['se_lt30']:.0f}%", "rr_lstm %": f"{100 * bd('rr_lstm', 'LTAFDB')['se_lt30']:.0f}%"})
    inside("The same contrast appeared on the internal test set", {
        **{f"kısa atak duyarlılığı, {k}": f2(bd(k, "CPSC2021")["se_lt30"]) for k in ("mamba", "crnn", "rr_lstm", "snn")},
        **{f"AF dışı kayıt özgüllüğü, {k}": f2(bd(k, "CPSC2021")["af_sp"]) for k in ("rr_lstm", "snn", "crnn", "mamba")}})
    inside("In NSRDB (384.7 scored hours", {
        **{f"yanlış AF dk/saat, {k}": f2(bd(k, "NSRDB")["fa_min_per_hour"]) for k in ("crnn", "transformer", "mamba", "snn", "rr_lstm")},
        **{f"atak/saat, {k}": f2(bd(k, "NSRDB")["ep_per_hour"]) for k in ("rr_lstm", "crnn", "mamba", "snn")}})
    inside("On the test data the primary spiking network", {
        "ateşleme oranı": f3(EFF["snn"]["energy"]["firing_rate"]), "nJ snn": f"{EFF['snn']['energy']['nj_per_beat']:.1f}",
        "nJ rr_lstm": n0(EFF["rr_lstm"]["nj_per_beat"]),
        **{f"P2 {k}": f3(M[k]["P2"]) for k in ("rr_lstm_h8", "rr_lstm_h16", "rr_lstm_h32", "snn")},
        **{f"nJ {k}": f"{EFF[k]['nj_per_beat']:.1f}" for k in ("rr_lstm_h8", "rr_lstm_h16", "rr_lstm_h32")},
        **{f"P1 {k}": f3(M[k]["P1"]) for k in ("rr_lstm_h8", "rr_lstm_h16", "rr_lstm_h32", "snn")}})
    inside("Among the ablations, the unidirectional network", {
        **{f"fark {k}": f3(E[f"{k}__vs__snn"]["P2"]["diff"]) for k in ("snn_uni", "snn_reg05", "snn_distill", "snn_reg0")},
        "ateşleme, ceza yok": f3(EFF["snn_reg0"]["energy"]["firing_rate"]), "nJ, ceza yok": f"{EFF['snn_reg0']['energy']['nj_per_beat']:.1f}",
        "kat dışı U, ceza yok": f3(D["fb"]["snn_reg0"]["oof_U"]), "kat dışı U": f3(D["fb"]["snn"]["oof_U"]), "P2 snn_ecg": f3(M["snn_ecg"]["P2"])})
    inside("The conclusions did not depend on the rule for flutter", {
        **{f"H3 {k}": f3(S[k]["H3"]["diff"]) for k in ("afl_pos", "afl_neg", "clinical", "afdb_common")},
        "klinik alt sınır": f3(S["clinical"]["H3"]["lower_one_sided_95"]),
        **{f"tohum en düşük {k}": f3(min(M[k]["seeds"]["P2"])) for k in ("rr_lstm", "mamba", "snn")},
        **{f"tohum en yüksek {k}": f3(max(M[k]["seeds"]["P2"])) for k in ("rr_lstm", "mamba", "snn")}})

    print(f"Kontrol edilen öğe: {n} (11 tablo ve metindeki değerler)")
    if bad:
        print(f"UYUŞMAYAN: {len(bad)}")
        for b in bad:
            print("  - " + b)
        return 1
    print("Bütün değerler sonuç dosyalarıyla uyuşuyor.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
