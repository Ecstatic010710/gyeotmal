"""Compare warm, uncached PyTorch runs on the six board photos and ten K-STR scenes."""

import argparse
import csv
import gc
import json
from pathlib import Path
import platform
from statistics import mean

from .client import prepare_input_image, process_frame
from .doctor import read
from .translator import create_translator

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("ocr_ms", "translation_ms", "edge_total_ms")


def dataset(data_dir):
    items = []
    for name in ("demo.jpg", "sample1.jpg", "sample2.jpg", "sample3.png", "sample4.jpg", "sample5.jpg"):
        old = json.loads((data_dir / "jetson_logs" / (Path(name).stem + ".json")).read_text(encoding="utf-8"))
        if old["image_name"] != name or old["translation"]["cached"]:
            raise ValueError("Invalid P3450 baseline for " + name)
        items.append(("board6", ROOT / "jetson_nano/samples" / name, "", old))
    with (data_dir / "kstr_10_ground_truth.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            path = data_dir / "kstr_10_samples" / (row["scene_id"] + ".jpg")
            items.append(("kstr10", path, row["en_gt"], None))
    new_dir = data_dir / "new_sample_30"
    if new_dir.is_dir():
        new_files = sorted(p for p in new_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        for path in new_files:
            items.append(("new_sample30", path, "", None))
    if len(items) < 16 or len({item[1] for item in items}) != len(items):
        raise ValueError("Expected distinct images across board6, kstr10, and optional new_sample_30")
    for _, path, _, _ in items:
        if not path.is_file():
            raise FileNotFoundError(path)
    return items


def timings(result):
    translation = result["translation"]
    return {"ocr_ms": result["ocr"]["ocr_ms"], "edge_total_ms": result["edge_total_ms"],
            "translation_ms": translation["timings_ms"]["translation"] if translation else 0.0}


def averages(rows):
    return {k: round(mean(row[k] for row in rows), 2) for k in STAGES}


def measure(items, device, precision, ocr_filter, penalty, repeats, ocr_batch_size=16):
    import cv2
    import torch
    from .ocr import OnnxOCR

    config = dict(mode="standalone", model="opus", device=device, precision=precision,
                  repetition_penalty=penalty, beam_size=2, ocr_batch_size=ocr_batch_size)
    if device == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    translator = create_translator(config)
    ocr = OnnxOCR(
        ROOT / "models/nano_ocr",
        threads=4,
        ocr_filter=ocr_filter,
        device=device,
        precision=precision,
        batch_size=ocr_batch_size,
    )

    def load_image(path):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError("Unreadable image: " + str(path))
        return prepare_input_image(image)

    process_frame(load_image(items[0][1]), ocr, config, translator=translator)
    rows = []
    for group, path, reference, _ in items:
        image = load_image(path)
        trials = [process_frame(image, ocr, config, translator=translator) for _ in range(repeats)]
        stage_times = [timings(t) for t in trials]
        first = trials[0]
        rows.append(dict(dataset=group, image=path.name, status=first["status"],
                         ocr_boxes=len(first["ocr"]["blocks"]),
                         ocr_rec_batches=first["ocr"].get("rec_batches", 0),
                         source_text=first["ocr"]["source_text"], reference=reference,
                         translated_text=(first["translation"] or {}).get("translated_text", ""),
                         trials_ms=stage_times, **averages(stage_times)))
    weights = sum(p.numel() * p.element_size() for p in translator.engine.model.parameters())
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    return dict(config=config, ocr_filter=ocr_filter, ocr_provider=ocr.provider,
                ocr_precision=ocr.precision, ocr_batch_size=ocr.batch_size,
                model_parameter_mib=round(weights / 2**20, 2),
                cuda_peak_allocated_mib=round(peak / 2**20, 2) if peak is not None else None,
                rows=rows)


def speedup(before, after):
    return {k: round(before[k] / after[k], 3) if after[k] else None for k in STAGES}


def main():
    import torch
    from sacrebleu.metrics import CHRF

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--ocr-batch-size", type=int, default=16)
    parser.add_argument("--include-baseline", action="store_true",
                        help="Also run unfiltered baseline OCR in addition to F5")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    items = dataset(args.data_dir)
    groups = tuple(dict.fromkeys(group for group, _, _, _ in items))
    runs = {}
    report = dict(platform=platform.platform(), board=read("/proc/device-tree/model") or read("/run/jetson-info/model") or None,
                  l4t=read("/etc/nv_tegra_release") or None, torch_version=torch.__version__,
                  device=args.device, warmup_frames=1, repeats=args.repeats,
                  datasets={g: sum(1 for grp, _, _, _ in items if grp == g) for g in groups},
                  runs=runs)
    cases = [("fp32", "f5")]
    if args.device == "cuda":
        cases.append(("fp16", "f5"))
    if args.include_baseline:
        target = "fp16" if args.device == "cuda" else "fp32"
        cases.append((target, "baseline"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for precision, ocr_filter in cases:
        key = "opus_{}_{}".format(precision, ocr_filter)
        run = measure(items, args.device, precision, ocr_filter, args.repetition_penalty, args.repeats,
                      ocr_batch_size=args.ocr_batch_size)
        run["means"] = {group: averages([r for r in run["rows"] if r["dataset"] == group])
                        for group in groups}
        kstr = [r for r in run["rows"] if r["dataset"] == "kstr10"]
        run["kstr10_corpus_chrf_pp"] = round(CHRF(word_order=2).corpus_score(
            [r["translated_text"] for r in kstr], [[r["reference"] for r in kstr]]).score, 2)
        runs[key] = run
        if key == "opus_fp16_f5" and "opus_fp32_f5" in runs:
            old = averages([timings(old) for _, _, _, old in items if old])
            report["p3450_board6_means_ms"] = old
            report["p3450_to_fp16_board6_speedup"] = speedup(old, run["means"]["board6"])
            fp32 = runs["opus_fp32_f5"]
            report["fp32_to_fp16_speedup"] = {g: speedup(fp32["means"][g], m) for g, m in run["means"].items()}
            report["fp16_peak_allocated_saving_pct"] = round(
                100 * (1 - run["cuda_peak_allocated_mib"] / fp32["cuda_peak_allocated_mib"]), 2)
            pairs = [(a, b) for a, b in zip(fp32["rows"], run["rows"]) if a["status"] == b["status"] == "ok"]
            report["fp32_fp16_translation_match"] = {
                "compared": len(pairs), "identical": sum(a["translated_text"] == b["translated_text"] for a, b in pairs)}
        # Keep completed measurements if a later configuration fails.
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(args.output)
        print("{} completed: {}".format(key, args.output), flush=True)


if __name__ == "__main__":
    main()
