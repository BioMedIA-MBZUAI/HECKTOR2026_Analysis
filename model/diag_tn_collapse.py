"""Diagnose why the T/N heads output a constant class.

Loads last.pt of a LOCO fold, runs a few validation patients (picked to cover several T and N classes)
and prints: T/N logits & probabilities, how much deep_feat / mask_props / EHR inputs vary between patients,
and how the head output reacts to each input group (ablation by zeroing / shuffling).
"""
import argparse, json, os
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Subset

import ehr_prep
from ehr_prep import EHRPreprocessConfig
import run_loco as RL
from helpers_data import BatchMaskPropsExtractor
from train_multi import get_spacing_from_batch, get_sizes_x_from_batch
from seg_model import UNet3DWithFeatures
from tn_model_deep import TNHeadUnifiedDeep

p = argparse.ArgumentParser()
p.add_argument("--fold_dir", required=True)
p.add_argument("--n", type=int, default=10)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--device", default="cpu")
a = p.parse_args()
torch.set_num_threads(a.threads)

ehr_prep.MERGE_T0_INTO_T1 = True
fold = a.fold_dir
sp = json.load(open(f"{fold}/split.json"))
ehr = pd.read_csv("../data/ehr_combined_2026_all_regenerated.csv"); ehr["PatientID"] = ehr["PatientID"].astype(str)
paths = pd.read_csv("../data/paths_2026_all_regenerated.csv"); paths["PatientID"] = paths["PatientID"].astype(str)
ehr = ehr[ehr.PatientID.isin(paths.PatientID)]
ehr = ehr[RL.eligible_mask(ehr)]
pool = ehr[ehr.PatientID.isin(set(sp["train_pids"]) | set(sp["val_pids"]))]
cfg = EHRPreprocessConfig(label_T="T-stage", label_N="N-stage", label_RFS="RFS", label_Relapse="Relapse",
                          num_cols=["Age"], cat_cols=["Gender", "Tobacco Consumption", "Alcohol Consumption",
                                                      "Performance Status", "HPV Status", "Treatment"])
ds_tr, ds_va, pre = RL.build_unified_datasets(df_ehr=pool, paths_df=paths, preprocessor_config=cfg, seed=42, val_frac=0.15,
                                              spatial_size=(160, 160, 224), train_pids=sp["train_pids"], val_pids=sp["val_pids"])
card = [len(pre.cat_maps[c]) for c in pre.config.cat_cols]
mpe = BatchMaskPropsExtractor(use_soft=False)
dev = a.device
seg = UNet3DWithFeatures(in_channels=2, out_channels=3).to(dev)
tn = TNHeadUnifiedDeep(agg_feat_dim=seg.agg_feat_dim, ehr_num_dim=ds_tr.num_dim, ehr_cat_cardinalities=card,
                       mask_props_dim=mpe.props_dim, num_T=4, num_N=4).to(dev)
ck = torch.load(f"{fold}/last.pt", map_location="cpu", weights_only=False)
seg.load_state_dict(ck["seg_model"]); tn.load_state_dict(ck["tnm_model"]); seg.eval(); tn.eval()
print("checkpoint epoch:", ck.get("epoch"), "| agg_feat_dim", seg.agg_feat_dim, "| mask_props_dim", mpe.props_dim)

# pick patients covering different T and N classes
yT, yN = np.asarray(ds_va.yT), np.asarray(ds_va.yN)
rng = np.random.default_rng(0); idx = []
for c in range(4):
    for arr in (yT, yN):
        cand = [i for i in np.where(arr == c)[0] if i not in idx]
        if cand: idx.append(int(rng.choice(cand)))
idx = idx[: a.n]
print("val indices:", idx, "| yT", yT[idx].tolist(), "| yN", yN[idx].tolist())

rows = []
with torch.no_grad():
    for i in idx:
        b = DataLoader(Subset(ds_va, [i]), batch_size=1)
        batch = next(iter(b))
        img = batch["image"].to(dev)
        out = seg(img)
        deep = out["agg_feat"]
        mp = mpe(out["seg_logits"], get_spacing_from_batch(batch), get_sizes_x_from_batch(batch), batch["pid"])
        num, cat = batch["ehr_num"].to(dev), batch["ehr_cat"].to(dev)
        lg = tn(deep, num, cat, mp)
        pT = torch.softmax(lg["T"] if isinstance(lg, dict) else lg[0], -1)[0].cpu().numpy()
        pN = torch.softmax(lg["N"] if isinstance(lg, dict) else lg[1], -1)[0].cpu().numpy()
        # ablations
        abl = {}
        for name, args_ in {
            "no_img": (torch.zeros_like(deep), num, cat, mp),
            "no_mask": (deep, num, cat, torch.zeros_like(mp)),
        }.items():
            l2 = tn(*args_)
            abl[name] = (torch.softmax(l2["T"] if isinstance(l2, dict) else l2[0], -1)[0].cpu().numpy().round(3).tolist())
        rows.append(dict(pid=batch["pid"][0], yT=int(yT[i]), yN=int(yN[i]), pT=pT.round(3).tolist(), pN=pN.round(3).tolist(),
                         deep_mean=float(deep.mean()), deep_std=float(deep.std()),
                         mp=mp[0].cpu().numpy().round(2).tolist(), pT_no_img=abl["no_img"], pT_no_mask=abl["no_mask"],
                         pred_vox=int((out["seg_logits"].argmax(1) > 0).sum())))
        print(json.dumps(rows[-1]), flush=True)

D = np.array([[r["deep_mean"], r["deep_std"]] for r in rows])
print("\nacross-patient spread of pT:", np.std([r["pT"] for r in rows], axis=0).round(4).tolist())
print("across-patient spread of pN:", np.std([r["pN"] for r in rows], axis=0).round(4).tolist())
MP = np.array([r["mp"] for r in rows])
print("mask_props: per-feature std across patients:", MP.std(0).round(2).tolist())
print("mask_props: per-feature mean:", MP.mean(0).round(2).tolist())
