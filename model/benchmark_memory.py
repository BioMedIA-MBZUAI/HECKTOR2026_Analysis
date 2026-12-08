#!/usr/bin/env python3
"""
Peak GPU memory / speed of one training step for several spatial sizes (random data, real model + AMP).
Mirrors the LOCO training step: UNet3DWithFeatures -> on-the-fly mask props -> TN + Cox heads, dice+CE loss.

    sbatch slurm_job_benchmark          # or: python benchmark_memory.py --batch_size 2
"""
import argparse
import time

import torch
import torch.nn.functional as F

from helpers_data import BatchMaskPropsExtractor
from losses_all import dice_loss_gtvp_gtvn
from prog_model_deep import CoxPHUnifiedDeep
from seg_model import UNet3DWithFeatures
from tn_model_deep import TNHeadUnifiedDeep


def blob_labels(B, size):
    """Random GT with a GTVp-like and a GTVn-like blob so the loss / mask-props paths are non-trivial."""
    y = torch.zeros(B, *size, dtype=torch.long)
    for b in range(B):
        cz, cy, cx = [s // 2 for s in size]
        y[b, cz - 10:cz + 10, cy - 10:cy + 10, cx - 10:cx + 10] = 1
        y[b, cz + 20:cz + 30, cy - 8:cy + 8, cx - 8:cx + 8] = 2
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--sizes", nargs="+", default=["128,128,128", "160,160,160", "160,160,192", "160,160,224",
                                                  "192,192,192", "192,192,224"],
                    help="x,y,z sizes (image layout is [D,H,W] = [x,y,z] as in unified_dataset)")
    args = ap.parse_args()
    dev = "cuda"
    print(torch.cuda.get_device_name(0), "| total GB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
    ehr_num, ehr_cat_card = 6, [2, 2, 3, 3, 4]

    for s in args.sizes:
        size = tuple(int(v) for v in s.split(","))
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            extractor = BatchMaskPropsExtractor(use_soft=False)
            seg = UNet3DWithFeatures(in_channels=2, out_channels=3).to(dev)
            tn = TNHeadUnifiedDeep(agg_feat_dim=seg.agg_feat_dim, ehr_num_dim=ehr_num,
                                   ehr_cat_cardinalities=ehr_cat_card, mask_props_dim=extractor.props_dim).to(dev)
            prog = CoxPHUnifiedDeep(agg_feat_dim=seg.agg_feat_dim, ehr_num_dim=ehr_num,
                                    ehr_cat_cardinalities=ehr_cat_card, mask_props_dim=extractor.props_dim,
                                    use_tn_preds=True, num_T=4, num_N=4).to(dev)
            params = list(seg.parameters()) + list(tn.parameters()) + list(prog.parameters())
            opt = torch.optim.AdamW(params, lr=2e-4)
            scaler = torch.amp.GradScaler("cuda")
            B = args.batch_size
            x = torch.randn(B, 2, *size, device=dev)
            y = blob_labels(B, size).to(dev)
            en = torch.randn(B, ehr_num, device=dev)
            ec = torch.zeros(B, len(ehr_cat_card), dtype=torch.long, device=dev)
            times = []
            for i in range(args.iters):
                torch.cuda.synchronize(); t0 = time.time()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    out = seg(x)
                    props = extractor(out["seg_logits"], [(1.0, 1.0, 1.0)] * B, [size[2]] * B, [f"p{i}"] * B)
                    tnl = tn(out["agg_feat"], en, ec, props)
                    risk = prog(out["agg_feat"], en, ec, props, tn_logits=tnl)
                    Ldice, _ = dice_loss_gtvp_gtvn(out["seg_logits"], y, classes=(1, 2), hard=False)
                    loss = Ldice + F.cross_entropy(out["seg_logits"], y) + 1e-3 * risk.float().mean() \
                        + 1e-3 * sum(v.float().mean() for v in tnl.values())
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                torch.cuda.synchronize(); times.append(time.time() - t0)
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"size {size}  voxels {size[0]*size[1]*size[2]/1e6:5.2f}M  bs {B}  peak {peak:5.1f} GB  "
                  f"step {sum(times[2:]) / max(1, len(times) - 2):5.2f} s", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"size {size}  bs {args.batch_size}  OUT OF MEMORY", flush=True)
        finally:
            for n in ("seg", "tn", "prog", "opt", "x", "y", "out", "loss"):
                globals().pop(n, None)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
