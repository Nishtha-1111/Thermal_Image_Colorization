"""
src/evaluate_kaist.py – Zero-Shot Cross-Dataset Evaluation on KAIST Multispectral Dataset.

Scientific constraints:
  - DO NOT train on KAIST.
  - DO NOT fine-tune on KAIST.
  - DO NOT select checkpoints based on KAIST results.
  - Evaluates models trained strictly on LLVIP.

Usage:
  python src/evaluate_kaist.py --kaist_dir KAIST
  python src/evaluate_kaist.py --kaist_dir KAIST --max_samples 500 --save_visuals
"""

import os
import sys
import time
import json
from pathlib import Path
import argparse

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

sys.path.insert(0, str(Path(__file__).parent))
import csv
from dataset import compute_edge_map, preprocess_thermal, preprocess_visible
from evaluate_models import load_model, compute_image_metrics, tensor_to_bgr


def find_kaist_pairs(kaist_root: Path):
    """
    Robustly locate paired (LWIR/thermal, Visible) images from any KAIST structure:
    - Standard hierarchical: setXX/V00X/lwir/I00000.jpg <-> setXX/V00X/visible/I00000.jpg
    - Subdirectory layout: KAIST/lwir/ <-> KAIST/visible/
    - Flat naming: stem_lwir.jpg <-> stem_visible.jpg
    """
    pairs = []
    seen = set()

    # Strategy 1: Path keyword replacement (hierarchical layout)
    for ext in ("*.jpg", "*.png", "*.jpeg"):
        for ir_path in kaist_root.rglob(ext):
            if ir_path.name.startswith("._") or "/._" in str(ir_path).replace("\\", "/"):
                continue
            p_str = str(ir_path)
            for tag in ["lwir", "thermal", "infrared", "ir"]:
                if f"/{tag}/" in p_str.replace("\\", "/") or f"\\{tag}\\" in p_str:
                    for vis_tag in ["visible", "vis", "rgb"]:
                        cand_str = p_str.replace(f"/{tag}/", f"/{vis_tag}/").replace(f"\\{tag}\\", f"\\{vis_tag}\\")
                        if cand_str != p_str and os.path.exists(cand_str) and not os.path.basename(cand_str).startswith("._") and p_str not in seen:
                            stem = ir_path.stem
                            pairs.append((p_str, cand_str, stem))
                            seen.add(p_str)
                            break
                    break

    # Strategy 2: Common stem matching between visible and lwir directories
    if not pairs:
        ir_files = {}
        vis_files = {}
        for ext in ("*.jpg", "*.png", "*.jpeg"):
            for f in kaist_root.rglob(ext):
                if f.name.startswith("._"):
                    continue
                p_lower = str(f).lower().replace("\\", "/")
                if any(k in p_lower for k in ["lwir", "thermal", "infrared"]):
                    ir_files[f.stem] = str(f)
                elif any(k in p_lower for k in ["visible", "vis", "rgb"]):
                    vis_files[f.stem] = str(f)

        common_stems = sorted(set(ir_files.keys()).intersection(vis_files.keys()))
        for s in common_stems:
            pairs.append((ir_files[s], vis_files[s], s))

    return sorted(pairs, key=lambda x: x[0])


class KAISTDataset(Dataset):
    def __init__(self, pairs, image_size=(256, 256)):
        self.pairs = pairs
        self.image_size = image_size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ir_path, vis_path, stem = self.pairs[idx]

        # 1. Thermal IR
        ir_bgr = cv2.imread(ir_path)
        if ir_bgr is None:
            raise FileNotFoundError(f"Failed to read IR: {ir_path}")
        ir_gray = cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2GRAY)
        ir_resized = cv2.resize(ir_gray, self.image_size, interpolation=cv2.INTER_AREA)
        ir_tensor = torch.from_numpy(ir_resized.astype(np.float32) / 127.5 - 1.0).unsqueeze(0)

        # 2. Canny Edge Map directly on resized thermal
        edge_map = compute_edge_map(ir_resized)
        edge_tensor = torch.from_numpy(edge_map.astype(np.float32)).unsqueeze(0)

        # 3. Ground Truth Visible RGB
        vis_bgr = cv2.imread(vis_path)
        if vis_bgr is None:
            raise FileNotFoundError(f"Failed to read Visible: {vis_path}")
        vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        vis_resized = cv2.resize(vis_rgb, self.image_size, interpolation=cv2.INTER_AREA)
        vis_tensor = torch.from_numpy(vis_resized.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)

        return {
            "ir": ir_tensor,
            "edge": edge_tensor,
            "vis": vis_tensor,
            "filename": stem,
            "ir_path": ir_path,
            "vis_path": vis_path,
        }


def main():
    parser = argparse.ArgumentParser(description="Zero-shot KAIST Cross-Dataset Evaluation")
    parser.add_argument("--kaist_dir", type=str, default="KAIST", help="Root folder of KAIST dataset")
    parser.add_argument("--max_samples", type=int, default=1000, help="Max test images to evaluate")
    parser.add_argument("--save_visuals", action="store_true", default=True, help="Save visual comparison panels")
    parser.add_argument("--num_visuals", type=int, default=20, help="Number of visual panels to save")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 75, flush=True)
    print("PHASE 4: ZERO-SHOT CROSS-DATASET EVALUATION ON KAIST", flush=True)
    print(f"Device: {device} | KAIST path: {args.kaist_dir}", flush=True)
    print("=" * 75, flush=True)

    kaist_path = Path(args.kaist_dir)
    if not kaist_path.exists():
        print(f"\n[NOTE] KAIST dataset directory '{args.kaist_dir}' does not exist yet.", flush=True)
        print("Please download KAIST and place it inside the workspace folder 'KAIST/'.", flush=True)
        print("Expected formats supported automatically:", flush=True)
        print("  1. Standard KAIST archive: KAIST/setXX/V00X/lwir/*.jpg and KAIST/setXX/V00X/visible/*.jpg")
        print("  2. Flat directory: KAIST/lwir/*.jpg and KAIST/visible/*.jpg")
        return

    pairs = find_kaist_pairs(kaist_path)
    if not pairs:
        print(f"[ERROR] No paired IR/Visible images found in '{args.kaist_dir}'.", flush=True)
        print("Please check that both thermal (lwir/thermal/ir) and visible (visible/vis) files are present.", flush=True)
        return

    if args.max_samples and len(pairs) > args.max_samples:
        print(f"Subsampling {args.max_samples} pairs from total {len(pairs)} KAIST pairs...", flush=True)
        # Uniform sampling across the dataset
        step = max(1, len(pairs) // args.max_samples)
        pairs = pairs[::step][:args.max_samples]

    print(f"Loaded {len(pairs)} verified KAIST image pairs for zero-shot testing.\n", flush=True)

    test_ds = KAISTDataset(pairs, image_size=(256, 256))

    experiments = [
        {"id": "E1", "name": "Baseline (No Sobel)", "ckpt": "experiments/E1_baseline/checkpoints/best_model.pth"},
        {"id": "E2", "name": "Original + Sobel", "ckpt": "experiments/E2_sobel/checkpoints/best_model.pth"},
        {"id": "E3", "name": "Gated U-Net (No Sobel)", "ckpt": "experiments/E3_gated/checkpoints/best_model.pth"},
        {"id": "E4", "name": "Gated U-Net + Sobel", "ckpt": "experiments/E4_proposed/checkpoints/best_model.pth"},
    ]

    # Fallback for E2 if baseline best_model.pth is available
    if not os.path.exists(experiments[1]["ckpt"]) and os.path.exists("checkpoints/best_model.pth"):
        experiments[1]["ckpt"] = "checkpoints/best_model.pth"

    results = {}
    loaded_models = {}
    all_per_image = []
    metric_keys = ["psnr", "ssim", "rgb_psnr", "rgb_ssim", "edge_precision", "edge_recall", "edge_f1"]

    for exp in experiments:
        exp_id = exp["id"]
        ckpt = exp["ckpt"]
        print(f"\n[{exp_id}] {exp['name']}", flush=True)
        if not os.path.exists(ckpt):
            print(f"  --> Checkpoint missing: {ckpt} (Skipping until trained)", flush=True)
            continue

        model = load_model(exp_id, ckpt, device)
        loaded_models[exp_id] = model
        params_m = sum(p.numel() for p in model.parameters()) / 1e6

        # Warmup and latency benchmark
        latencies = []
        dummy = torch.randn(1, 2, 256, 256, device=device)
        for _ in range(30):
            with torch.no_grad():
                _ = model(dummy)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        for _ in range(50):
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(dummy)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

        # Batch evaluation
        loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
        accum = {k: [] for k in metric_keys}

        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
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
                    all_per_image.append({
                        "experiment": exp_id,
                        "filename": filenames[b],
                        **{k: round(m[k], 6) for k in metric_keys},
                    })

                evaluated_count = len(accum["psnr"])
                if (batch_idx + 1) % 10 == 0 or evaluated_count >= len(test_ds):
                    print(
                        f"    Evaluated {evaluated_count}/{len(test_ds)} KAIST pairs | "
                        f"RGB PSNR: {np.mean(accum['rgb_psnr']):.4f} | RGB SSIM: {np.mean(accum['rgb_ssim']):.4f} | "
                        f"Gray PSNR: {np.mean(accum['psnr']):.4f} | Gray SSIM: {np.mean(accum['ssim']):.4f} | "
                        f"Edge F1: {np.mean(accum['edge_f1']):.4f}",
                        flush=True,
                    )

        avg_lat = float(np.mean(latencies))
        metrics = {k: float(np.mean(accum[k])) for k in metric_keys}
        metrics["latency_ms"] = avg_lat
        metrics["fps"] = float(1000.0 / avg_lat) if avg_lat > 0 else 0.0
        metrics["params_m"] = round(params_m, 2)
        metrics["num_samples"] = len(test_ds)
        results[exp_id] = metrics
        print(
            f"  --> Final KAIST Zero-Shot: RGB PSNR: {metrics['rgb_psnr']:.4f} dB | RGB SSIM: {metrics['rgb_ssim']:.4f} | "
            f"Gray PSNR: {metrics['psnr']:.4f} dB | Gray SSIM: {metrics['ssim']:.4f} | "
            f"Edge P/R/F1: {metrics['edge_precision']:.4f}/{metrics['edge_recall']:.4f}/{metrics['edge_f1']:.4f} | "
            f"Latency: {metrics['latency_ms']:.2f} ms ({metrics['fps']:.1f} FPS)",
            flush=True,
        )

    # Save visual comparison panels (uniformly spread across KAIST)
    if args.save_visuals and len(loaded_models) > 0:
        vis_dir = Path("results/kaist_visual_comparisons")
        vis_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nGenerating {args.num_visuals} KAIST comparison panels -> {vis_dir}", flush=True)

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

            col_labels = ["KAIST IR", "Ground Truth", "E1: Baseline", "E2: Original+Sobel", "E3: Gated U-Net", "E4: Proposed"]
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

            header_height = 36
            total_width = 256 * len(panels)
            header_bar = np.zeros((header_height, total_width, 3), dtype=np.uint8) + 30
            for col_idx, label in enumerate(col_labels):
                cv2.putText(header_bar, label, (col_idx * 256 + 15, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

            images_row = np.hstack(panels)
            grid = np.vstack([header_bar, images_row])
            cv2.imwrite(str(vis_dir / f"kaist_{stem}_comparison.jpg"), grid)

    # Save Per-Image KAIST CSV
    if all_per_image:
        out_csv = Path("results/kaist_per_image_metrics.csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_per_image[0].keys())
            writer.writeheader()
            writer.writerows(all_per_image)
        print(f"Saved per-image KAIST metrics -> {out_csv}", flush=True)

    # Save KAIST summary JSON
    out_json = Path("results/kaist_zero_shot_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print Table 2
    print("\n" + "=" * 115, flush=True)
    print("Table 2: KAIST Zero-Shot Cross-Dataset Results (RGB + Grayscale + Edge)", flush=True)
    print("=" * 115, flush=True)
    print(
        f"{'Model':<6} | {'RGB PSNR':<9} | {'RGB SSIM':<9} | {'Gray PSNR':<10} | {'Gray SSIM':<10} | "
        f"{'Edge P':<8} | {'Edge R':<8} | {'Edge F1':<8} | {'Lat(ms)':<8} | {'FPS':<6} | {'Params(M)':<9}",
        flush=True,
    )
    print("-" * 115, flush=True)
    for exp_id, m in results.items():
        print(
            f"{exp_id:<6} | {m['rgb_psnr']:<9.4f} | {m['rgb_ssim']:<9.4f} | {m['psnr']:<10.4f} | {m['ssim']:<10.4f} | "
            f"{m['edge_precision']:<8.4f} | {m['edge_recall']:<8.4f} | {m['edge_f1']:<8.4f} | "
            f"{m['latency_ms']:<8.2f} | {m['fps']:<6.1f} | {m['params_m']:<9.2f}",
            flush=True,
        )
    print("=" * 115, flush=True)


if __name__ == "__main__":
    main()
