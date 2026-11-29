"""
infer.py – Standalone batch inference script for Pix2Pix.

Usage:
  python src/infer.py --config configs/config.yaml --checkpoint checkpoints/best_model.pth
  python src/infer.py --config configs/config.yaml --checkpoint checkpoints/best_model.pth --input path/to/single.jpg
"""

import os
import sys
import glob
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from dataset import LLVIPDataset, compute_edge_map, preprocess_thermal
from models import UNetGenerator
from gated_models import GatedUNetGenerator


def tensor_to_bgr(t):
    img = t.detach().cpu().float().numpy()
    img = ((img + 1.0) / 2.0 * 255).clip(0, 255).astype(np.uint8)
    img = img.transpose(1, 2, 0)              # RGB
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def infer_single(netG, device, ir_path, out_path, img_size=(256, 256)):
    gray, ir_t = preprocess_thermal(ir_path, image_size=img_size)
    edge = compute_edge_map(gray)

    ir_t   = ir_t.unsqueeze(0).to(device)
    edge_t = torch.from_numpy(edge).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        fake = netG(torch.cat([ir_t, edge_t], dim=1))[0]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, tensor_to_bgr(fake))
    print(f"Saved: {out_path}")


def infer_dataset(netG, device, cfg, max_samples=None):
    pairs_csv = cfg["dataset"].get("pairs_csv")
    if pairs_csv and os.path.exists(pairs_csv):
        ds = LLVIPDataset(
            csv_file=pairs_csv,
            split="test",
            image_size=tuple(cfg["dataset"]["image_size"]),
            augment=False,
            max_samples=max_samples,
        )
    else:
        ds = LLVIPDataset(
            ir_dir=cfg["dataset"]["test_ir"],
            vis_dir=cfg["dataset"]["test_vis"],
            image_size=tuple(cfg["dataset"]["image_size"]),
            augment=False,
            max_samples=max_samples,
        )
    out_dir = cfg["paths"].get("results_pix2pix", f"results/{cfg.get('experiment', {}).get('name', 'infer')}")
    out_dir = os.path.join(out_dir, "test_gen")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Inferring {len(ds)} test images → {out_dir}")
    with torch.no_grad():
        for i, sample in enumerate(ds):
            ir   = sample["ir"].unsqueeze(0).to(device)
            edge = sample["edge"].unsqueeze(0).to(device)
            fake = netG(torch.cat([ir, edge], dim=1))[0]
            out_path = os.path.join(out_dir, f"{sample['filename']}.jpg")
            cv2.imwrite(out_path, tensor_to_bgr(fake))
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(ds)}")

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone Inference for E1-E4 Thermal Colorization")
    parser.add_argument("--exp",        default=None, choices=["E1", "E2", "E3", "E4"],
                        help="Experiment shortcut (auto-selects config and best_model.pth)")
    parser.add_argument("--config",     default="configs/config.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--arch",       default=None, choices=["original_unet", "gated_unet"],
                        help="Generator architecture (auto-detected if omitted)")
    parser.add_argument("--input",      default=None,
                        help="Single IR image path; omit for full test-set inference")
    parser.add_argument("--output",     default=None,
                        help="Output path for single-image mode")
    parser.add_argument("--max",        type=int, default=None)
    args = parser.parse_args()

    exp_defaults = {
        "E1": ("configs/E1_baseline.yaml", "experiments/E1_baseline/checkpoints/best_model.pth"),
        "E2": ("configs/E2_sobel.yaml",    "experiments/E2_sobel/checkpoints/best_model.pth"),
        "E3": ("configs/E3_gated.yaml",    "experiments/E3_gated/checkpoints/best_model.pth"),
        "E4": ("configs/E4_proposed.yaml", "experiments/E4_proposed/checkpoints/best_model.pth"),
    }
    if args.exp:
        default_cfg, default_ckpt = exp_defaults[args.exp]
        if args.config == "configs/config.yaml":
            args.config = default_cfg
        if args.checkpoint is None:
            args.checkpoint = default_ckpt

    if args.checkpoint is None:
        parser.error("Provide --checkpoint or --exp {E1,E2,E3,E4}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt_obj = torch.load(args.checkpoint, map_location=device)
    state_dict = ckpt_obj["netG"] if "netG" in ckpt_obj else ckpt_obj

    # Auto-detect architecture from args, config, or state_dict keys
    arch = args.arch or cfg.get("experiment", {}).get("generator_type")
    if arch is None:
        arch = "gated_unet" if any(".gate." in k for k in state_dict.keys()) else "original_unet"

    ngf = cfg.get("experiment", {}).get("ngf") or cfg.get("model", {}).get("ngf", 64)
    in_ch = cfg.get("experiment", {}).get("in_channels_G", 2)
    out_ch = cfg.get("experiment", {}).get("out_channels_G", 3)

    if arch == "gated_unet":
        netG = GatedUNetGenerator(in_channels=in_ch, out_channels=out_ch, ngf=ngf).to(device)
    else:
        netG = UNetGenerator(in_channels=in_ch, out_channels=out_ch, ngf=ngf).to(device)

    netG.load_state_dict(state_dict)
    netG.eval()
    print(f"Loaded {arch} from {args.checkpoint}")

    if args.input:
        out = args.output or os.path.splitext(args.input)[0] + "_generated.jpg"
        infer_single(netG, device, args.input, out,
                     img_size=tuple(cfg["dataset"]["image_size"]))
    else:
        infer_dataset(netG, device, cfg, max_samples=args.max)
