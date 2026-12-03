"""Evaluate AASIST using frozen XLSR features."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import yaml
from models.aasist.model import W2VAASIST
from utils.dataset import AudioDataset, load_audio_records
from utils.metrics import compute_eer
from utils.preprocess import XLSRExtractor


@torch.no_grad()
def evaluate_classifier(
    state, datasets, extractor, device, batch_size=8, num_workers=0
):
    """Evaluate the global classifier with online XLS-R extraction."""
    model = W2VAASIST()
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    results = {}
    for dataset_name, records in datasets.items():
        loader = DataLoader(
            AudioDataset(records, source="validation"),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=list,
        )
        class_scores = {0: [], 1: []}
        for samples in loader:
            batch = extractor.prepare_batch(samples)
            features = batch["features"].to(device)
            _, _, logits = model(features.unsqueeze(1).transpose(2, 3))
            bonafide_scores = torch.softmax(logits, dim=1)[:, 0].cpu().tolist()
            for label, score in zip(batch["labels"].tolist(), bonafide_scores):
                class_scores[label].append(score)
        eer, threshold = compute_eer(class_scores[0], class_scores[1])
        results[dataset_name] = {
            "eer_percent": eer * 100,
            "threshold": threshold,
            "bonafide": len(class_scores[0]),
            "spoof": len(class_scores[1]),
        }
    del model
    extractor.offload()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--device")
    parser.add_argument("--output")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--full-length", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Balanced diagnostic subset only; at least 2",
    )
    args = parser.parse_args()
    with open(args.config) as handle:
        config = yaml.safe_load(handle)
    names = args.datasets or list(config["evaluation"]["datasets"])
    unknown = set(names) - set(config["evaluation"]["datasets"])
    if unknown:
        raise ValueError(f"Unknown datasets: {sorted(unknown)}")
    if not args.check_data and not args.checkpoint:
        parser.error("--checkpoint is required for inference")
    torch.set_num_threads(config.get("threads", 4))
    device = args.device or config["device"]
    output = (
        Path(args.output) if args.output else Path(config["output_root"]) / "evaluation"
    )
    if not args.check_data:
        model = W2VAASIST()
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise ValueError(
                "Use an AASIST state dict or FedCFM classifier/full checkpoint"
            )
        if "server" in checkpoint:
            state = checkpoint["server"]["global_state"]
        else:
            state = checkpoint.get("classifier", checkpoint)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        extractor = XLSRExtractor(config["xlsr"], device)
        output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in names:
        records = load_audio_records(name, config["evaluation"]["datasets"][name])
        print(name, dict(Counter(record.label for record in records)), flush=True)
        if args.check_data:
            continue
        if args.limit:
            if args.limit < 2:
                raise ValueError("--limit must allow both classes (at least 2)")
            selected = []
            counts = Counter()
            budgets = {0: (args.limit + 1) // 2, 1: args.limit // 2}
            for record in records:
                if counts[record.label] < budgets[record.label]:
                    counts[record.label] += 1
                    selected.append(record)
            records = selected
        loader = DataLoader(
            AudioDataset(records, source="evaluation"),
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=list,
        )
        scores = [[], []]
        conditions = defaultdict(lambda: [[], []])
        with (output / f"{name}_scores.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle, torch.inference_mode():
            writer = csv.writer(handle)
            writer.writerow(["id", "label", "bonafide_score"])
            for samples in loader:
                batch = extractor.prepare_batch(
                    samples, cut_samples=0 if args.full_length else None
                )
                features = batch["features"].to(device)
                _, _, logits = model(features.unsqueeze(1).transpose(2, 3))
                values = torch.softmax(logits, dim=1)[:, 0].cpu().tolist()
                for sample, value in zip(samples, values):
                    writer.writerow(
                        [
                            sample["id"],
                            "bonafide" if sample["label"] == 0 else "spoof",
                            repr(value),
                        ]
                    )
                    scores[sample["label"]].append(value)
                    if name == "CodecFake":
                        conditions[sample["attack"]][sample["label"]].append(value)
        if not scores[0] or not scores[1]:
            raise ValueError(
                f"{name}: the selected subset does not contain both classes"
            )
        eer, threshold = compute_eer(*scores)
        result = {
            "eer_percent": eer * 100,
            "threshold": threshold,
            "bonafide": len(scores[0]),
            "spoof": len(scores[1]),
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "full_length": args.full_length,
            "diagnostic_subset": bool(args.limit),
            "score": "softmax(logits)[:,0]",
        }
        if conditions:
            result["conditions"] = {
                key: compute_eer(*values)[0] * 100 for key, values in conditions.items()
            }
        summary[name] = result
        (output / "eer_results.json").write_text(json.dumps(summary, indent=2))
        print(f"{name}: EER={eer*100:.5f} %", flush=True)


if __name__ == "__main__":
    main()
