"""論文用の表2・表3を results/ の CSV から作る（Markdown と CSV）。表1はデータセットの記述で本文側に手書きする。
使い方（plan4 直下で）: python paper/make_tables.py [suffix]   suffix 既定は ""（主解析）
"""
import sys
from pathlib import Path

import pandas as pd

RES = Path("results")
OUT = Path("paper/tables")
OUT.mkdir(parents=True, exist_ok=True)
SUF = sys.argv[1] if len(sys.argv) > 1 else ""
DS = {"chaksu": "Chákṣu", "refuge_test": "REFUGE test set", "papila": "PAPILA"}
MODELS = {"unet_best": "U-Net", "nnunet": "nnU-Net", "retfound_frozen": "RETFound-Frozen",
          "retfound_lora": "RETFound-LoRA", "medsam2_auto": "MedSAM2-auto", "medsam2_oracle": "MedSAM2-oracle"}
METRIC = {"pct_change_ne_0": "Change from conventional to LOGO ratio, %",
          "hard_extreme_disc_loa": "Extreme disc size, LoA difference",
          "threshold_disagreement_0.6": "Disagreement at vCDR 0.6, difference",
          "threshold_disagreement_0.7": "Disagreement at vCDR 0.7, difference",
          "bias_and_inferior": "vCDR bias, model − consensus"}


def ci(p, lo, hi, nd=3):
    return f"{p:.{nd}f} ({lo:.{nd}f} to {hi:.{nd}f})".replace("-0.000", "0.000")


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ---- Table 2: per-model summary ----
rows = []
for ds, dl in DS.items():
    acc = pd.read_csv(RES / f"h3a_across_models_{ds}{SUF}.csv").set_index("model")
    fail = pd.read_csv(RES / f"model_failures_{ds}{SUF}.csv")
    fail = fail[fail.scope == "ALL"].set_index("model")
    ni = pd.read_csv(RES / f"h3c_noninferiority_{ds}{SUF}.csv")
    ni = ni[ni.scope == "ALL"].set_index("model")
    h3b = pd.read_csv(RES / f"h3b_logo_shift_{ds}{SUF}.csv").set_index("model")
    for m, ml in MODELS.items():
        rows.append({"Data set": dl, "Model": ml, "n": int(acc.loc[m, "n"]),
                     "Mean Dice": f"{acc.loc[m, 'dice_mean']:.3f}",
                     "Model LoA": f"{acc.loc[m, 'loa_model_median']:.3f}",
                     "Human LoA": f"{ni.loc[m, 'loa_human_median']:.3f}",
                     "Conventional ratio": f"{h3b.loc[m, 'ratio_naive']:.2f}" if m in h3b.index else "–",
                     "LOGO ratio": f"{ni.loc[m, 'ratio_logo']:.2f}",
                     "Failures, n (%)": f"{int(fail.loc[m, 'n_failed'])} ({100 * fail.loc[m, 'failure_rate']:.1f})"})
t2 = pd.DataFrame(rows)
t2.to_csv(OUT / f"Table2{SUF}.csv", index=False)
(OUT / f"Table2{SUF}.md").write_text(t2.to_markdown(index=False), encoding="utf-8")

# ---- Table 3: confirmatory family (17 tests per data set) ----
rows = []
for ds, dl in DS.items():
    h = pd.read_csv(RES / f"confirmatory_holm_{ds}{SUF}.csv")
    h3b = pd.read_csv(RES / f"h3b_logo_shift_{ds}{SUF}.csv").set_index("model")
    ni = pd.read_csv(RES / f"h3c_noninferiority_{ds}{SUF}.csv")
    h3d = pd.read_csv(RES / f"h3d_hard_and_threshold_{ds}{SUF}.csv").set_index(["model", "metric"])
    h3e = pd.read_csv(RES / f"h3e_medsam2_bias_{ds}{SUF}.csv").set_index("model")
    for _, r in h.iterrows():
        if r.hypothesis == "H3b":
            x = h3b.loc[r.model]
            est = ci(x["pct_change"], x.pct_change_ci_low, x.pct_change_ci_high, 1)
            label = METRIC[r.metric]
        elif r.hypothesis == "H3c":
            scope = r.metric.replace("noninferior_", "")
            scope = "ALL" if scope == "all" else scope
            x = ni[(ni.model == r.model) & (ni.scope == scope)].iloc[0]
            est = ci(x.loa_diff, x.loa_diff_ci_low, x.loa_diff_ci_high)
            label = "LoA difference, model − human"
        elif r.hypothesis == "H3d":
            x = h3d.loc[(r.model, r.metric)]
            est = ci(x.diff_point, x.ci_low, x.ci_high)
            label = METRIC[r.metric]
        else:
            x = h3e.loc[r.model]
            est = ci(x.bias, x.bias_ci_low, x.bias_ci_high)
            label = METRIC[r.metric]
        rows.append({"Hypothesis": r.hypothesis, "Model": MODELS[r.model], "Quantity": label,
                     "Data set": dl, "Estimate (95% CI)": est, "Holm-adjusted p": pfmt(r.p_holm),
                     "Rejected": "yes" if r.reject_holm else "no"})
t3 = pd.DataFrame(rows)
t3["_m"] = t3.Model.map({v: i for i, v in enumerate(MODELS.values())})
t3 = t3.sort_values(["Hypothesis", "_m"], kind="stable").drop(columns="_m")
t3.to_csv(OUT / f"Table3_long{SUF}.csv", index=False)
wide = t3.pivot_table(index=["Hypothesis", "Model", "Quantity"], columns="Data set",
                      values=["Estimate (95% CI)", "Holm-adjusted p"], aggfunc="first", sort=False)
order = list(DS.values())
cols = [(v, d) for d in order for v in ["Estimate (95% CI)", "Holm-adjusted p"]]
wide = wide.reindex(columns=cols)
wide.columns = [f"{d}: {v}" for v, d in wide.columns]
wide = wide.reset_index()
wide.to_csv(OUT / f"Table3{SUF}.csv", index=False)
(OUT / f"Table3{SUF}.md").write_text(wide.to_markdown(index=False), encoding="utf-8")
print(t2.to_string(index=False))
print(wide.to_string(index=False))
