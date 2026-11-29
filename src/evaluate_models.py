"""
src/evaluate_models.py – Benchmark evaluation on LLVIP test set (N=3,463) for E1, E2, E3, and E4.

Usage:
  python src/evaluate_models.py
  python src/evaluate_models.py --save_visuals --num_visuals 20
  python src/evaluate_models.py --exp E2 --checkpoint checkpoints/best_model.pth
"""

import os
import sys
import time
import json
import csv
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

sys.path.insert(0, str(Path(__file__).parent))
from dataset import LLVIPDataset, compute_edge_map
from models import UNetGenerator
from gated_models import GatedUNetGenerator


def compute_edge_metrics(pred_gray: np.ndarray, gt_gray: np.ndarray):
    def get_binary_edges(img):
        blurred = cv2.GaussianBlur(img, (3, 3), 0)
        edges = cv2.Canny(blurred, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dilated = cv2.dilate(edges, kernel, iterations=1)
        return dilated > 0

    p_e = get_binary_edges(pred_gray)
    g_e = get_binary_edges(gt_gray)

    tp = int((p_e & g_e).sum())
    fp = int((p_e & ~g_e).sum())
    fn = int((~p_e & g_e).sum())

    prec = float(tp / (tp + fp + 1e-8))
    rec = float(tp / (tp + fn + 1e-8))
    f1 = float(2.0 * prec * rec / (prec + rec + 1e-8))
    return prec, rec, f1


def compute_edge_f1(pred_gray: np.ndarray, gt_gray: np.ndarray) -> float:
    return compute_edge_metrics(pred_gray, gt_gray)[2]


def compute_image_metrics(pred_bgr: np.ndarray, gt_bgr: np.ndarray) -> dict:
    pred_rgb = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2RGB)
    gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
    pred_gray = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2GRAY)
    gt_gray = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2GRAY)

    # Grayscale metrics (preserved for backward compatibility)
    mse_gray = np.mean((pred_gray.astype(np.float64) - gt_gray.astype(np.float64)) ** 2)
    gray_psnr = 100.0 if mse_gray == 0 else float(10.0 * np.log10(255.0 ** 2 / mse_gray))
    gray_ssim = float(ssim_fn(pred_gray, gt_gray, data_range=255))

    # RGB metrics
    mse_rgb = np.mean((pred_rgb.astype(np.float64) - gt_rgb.astype(np.float64)) ** 2)
    rgb_psnr = 100.0 if mse_rgb == 0 else float(10.0 * np.log10(255.0 ** 2 / mse_rgb))
    rgb_ssim = float(ssim_fn(pred_rgb, gt_rgb, channel_axis=2, data_range=255))

    # Edge metrics
    edge_prec, edge_rec, edge_f1 = compute_edge_metrics(pred_gray, gt_gray)

    return {
        "psnr": gray_psnr,
        "ssim": gray_ssim,
        "rgb_psnr": rgb_psnr,
        "rgb_ssim": rgb_ssim,
        "edge_precision": edge_prec,
        "edge_recall": edge_rec,
        "edge_f1": edge_f1,
    }


def tensor_to_bgr(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().float().numpy()
    arr = ((arr + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
    arr = arr.transpose(1, 2, 0)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def load_model(exp_id: str, ckpt_path: str, device: torch.device):
    if exp_id in ["E3", "E4"]:
        model = GatedUNetGenerator(in_channels=2, out_channels=3, ngf=64).to(device)
    else:
        model = UNetGenerator(in_channels=2, out_channels=3, ngf=64).to(device)

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found for {exp_id}: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["netG"] if "netG" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def evaluate_single_model(model, test_ds, device, exp_id="", batch_size=16, warmup=50):
    metric_keys = ["psnr", "ssim", "rgb_psnr", "rgb_ssim", "edge_precision", "edge_recall", "edge_f1"]
    accum = {k: [] for k in metric_keys}
    per_image_rows = []

    # Benchmark single-image latency (batch size 1)
    latencies = []
    dummy = torch.randn(1, 2, 256, 256, device=device)
    for _ in range(warmup):
        with torch.no_grad():
            _ = model(dummy)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    for _ in range(100):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(dummy)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    # Evaluate test set in batches
    from torch.utils.data import DataLoader
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    total_samples = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            ir_t = batch["ir"].to(device)
            edge_t = batch["edge"].to(device)
            vis_t = batch["vis"]
            filenames = batch["filename"]
            inp = torch.cat([ir_t, edge_t], dim=1)

            preds = model(inp).cpu()

            for b in range(preds.shape[0]):
                pred_bgr = tensor_to_bgr(preds[b])
                gt_bgr = tensor_to_bgr(vis_t[b])
                m = compute_image_metrics(pred_bgr, gt_bgr)
                for k in metric_keys:
                    accum[k].append(m[k])
                per_image_rows.append({
                    "experiment": exp_id,
                    "filename": filenames[b],
                    **{k: round(m[k], 6) for k in metric_keys},
                })
                total_samples += 1

            if (batch_idx + 1) % 25 == 0 or total_samples >= len(test_ds):
                print(
                    f"    Evaluated {total_samples}/{len(test_ds)} images | "
                    f"RGB PSNR: {np.mean(accum['rgb_psnr']):.4f} | RGB SSIM: {np.mean(accum['rgb_ssim']):.4f} | "
                    f"Gray PSNR: {np.mean(accum['psnr']):.4f} | Gray SSIM: {np.mean(accum['ssim']):.4f} | "
                    f"Edge F1: {np.mean(accum['edge_f1']):.4f}",
                    flush=True,
                )

    avg_lat = float(np.mean(latencies))
    summary = {k: float(np.mean(accum[k])) for k in metric_keys}
    summary["latency_ms"] = avg_lat
    summary["fps"] = float(1000.0 / avg_lat) if avg_lat > 0 else 0.0
    return summary, per_image_rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate Colorization Models on LLVIP")
    parser.add_argument("--save_visuals", action="store_true", default=True)
    parser.add_argument("--num_visuals", type=int, default=15)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running LLVIP evaluation on device: {device}", flush=True)

    test_ds = LLVIPDataset(csv_file="datasets/llvip_pairs.csv", split="test", image_size=(256, 256))
    print(f"Test samples: {len(test_ds)}", flush=True)

    experiments = [
        {"id": "E1", "name": "Baseline (No Sobel)", "ckpt": "experiments/E1_baseline/checkpoints/best_model.pth"},
        {"id": "E2", "name": "Original + Sobel", "ckpt": "experiments/E2_sobel/checkpoints/best_model.pth"},
        {"id": "E3", "name": "Gated U-Net (No Sobel)", "ckpt": "experiments/E3_gated/checkpoints/best_model.pth"},
        {"id": "E4", "name": "Gated U-Net + Sobel", "ckpt": "experiments/E4_proposed/checkpoints/best_model.pth"},
    ]

    # Check fallback for E2 if baseline best_model.pth is available
    if not os.path.exists(experiments[1]["ckpt"]) and os.path.exists("checkpoints/best_model.pth"):
        experiments[1]["ckpt"] = "checkpoints/best_model.pth"

    results = {}
    loaded_models = {}
    all_per_image = []

    for exp in experiments:
        exp_id = exp["id"]
        ckpt = exp["ckpt"]
        print(f"\n[{exp_id}] {exp['name']}", flush=True)
        if not os.path.exists(ckpt):
            print(f"  --> Checkpoint not found: {ckpt} (Skipping until trained)", flush=True)
            continue

        model = load_model(exp_id, ckpt, device)
        loaded_models[exp_id] = model
        params_m = sum(p.numel() for p in model.parameters()) / 1e6

        metrics, per_img_rows = evaluate_single_model(model, test_ds, device, exp_id=exp_id)
        metrics["params_m"] = round(params_m, 2)
        results[exp_id] = metrics
        all_per_image.extend(per_img_rows)

        print(
            f"  RGB PSNR: {metrics['rgb_psnr']:.4f} dB | RGB SSIM: {metrics['rgb_ssim']:.4f} | "
            f"Gray PSNR: {metrics['psnr']:.4f} dB | Gray SSIM: {metrics['ssim']:.4f} | "
            f"Edge P/R/F1: {metrics['edge_precision']:.4f}/{metrics['edge_recall']:.4f}/{metrics['edge_f1']:.4f} | "
            f"Latency: {metrics['latency_ms']:.2f} ms ({metrics['fps']:.1f} FPS) | Params: {metrics['params_m']} M",
            flush=True,
        )

    # Save visual comparison panels (spread across test set for representative scenes)
    if args.save_visuals and len(loaded_models) > 0:
        vis_dir = Path("results/visual_comparisons")
        vis_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nGenerating {args.num_visuals} visual comparison panels -> {vis_dir}")

        step = max(1, len(test_ds) // max(1, args.num_visuals))
        indices = [i * step for i in range(min(args.num_visuals, len(test_ds)))]
        for idx in indices:
            sample = test_ds[idx]
            stem = sample["filename"]
            ir_t = sample["ir"].unsqueeze(0).to(device)
            edge_t = sample["edge"].unsqueeze(0).to(device)
            vis_t = sample["vis"]
            inp = torch.cat([ir_t, edge_t], dim=1)

            ir_bgr = cv2.cvtColor(((ir_t[0, 0].cpu().numpy() + 1.0) / 2.0 * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            gt_bgr = tensor_to_bgr(vis_t)

            # Build labeled panels
            col_labels = ["Thermal IR", "Ground Truth", "E1: Baseline", "E2: Original+Sobel", "E3: Gated U-Net", "E4: Proposed"]
            panels = [ir_bgr, gt_bgr]
            for exp_id in ["E1", "E2", "E3", "E4"]:
                if exp_id in loaded_models:
                    with torch.no_grad():
                        pred = loaded_models[exp_id](inp)
                    panels.append(tensor_to_bgr(pred[0]))
                else:
                    placeholder = np.zeros((256, 256, 3), dtype=np.uint8)
                    cv2.putText(placeholder, "Pending Train", (45, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 1, cv2.LINE_AA)
                    panels.append(placeholder)

            # Draw header bar with title labels
            header_height = 36
            total_width = 256 * len(panels)
            header_bar = np.zeros((header_height, total_width, 3), dtype=np.uint8) + 30
            for col_idx, label in enumerate(col_labels):
                cv2.putText(header_bar, label, (col_idx * 256 + 15, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

            images_row = np.hstack(panels)
            grid = np.vstack([header_bar, images_row])
            cv2.imwrite(str(vis_dir / f"{stem}_comparison.jpg"), grid)

    # Save Per-Image CSV
    if all_per_image:
        out_csv = Path("results/llvip_per_image_metrics.csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_per_image[0].keys())
            writer.writeheader()
            writer.writerows(all_per_image)
        print(f"Saved per-image LLVIP metrics -> {out_csv}")

    # Save Summary Table
    out_json = Path("results/llvip_evaluation_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 115)
    print("Table 1: LLVIP Test Results Summary (RGB + Grayscale + Edge)")
    print("=" * 115)
    print(
        f"{'Model':<6} | {'RGB PSNR':<9} | {'RGB SSIM':<9} | {'Gray PSNR':<10} | {'Gray SSIM':<10} | "
        f"{'Edge P':<8} | {'Edge R':<8} | {'Edge F1':<8} | {'Lat(ms)':<8} | {'FPS':<6} | {'Params(M)':<9}"
    )
    print("-" * 115)
    for exp_id, m in results.items():
        print(
            f"{exp_id:<6} | {m['rgb_psnr']:<9.4f} | {m['rgb_ssim']:<9.4f} | {m['psnr']:<10.4f} | {m['ssim']:<10.4f} | "
            f"{m['edge_precision']:<8.4f} | {m['edge_recall']:<8.4f} | {m['edge_f1']:<8.4f} | "
            f"{m['latency_ms']:<8.2f} | {m['fps']:<6.1f} | {m['params_m']:<9.2f}"
        )
    print("=" * 115)


if __name__ == "__main__":
    main()
