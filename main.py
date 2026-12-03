"""Sequential training of four FedCFM clients."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random

import numpy as np
import torch
import yaml

from client import Client
from evaluate import evaluate_classifier
from models.aasist.model import W2VAASIST
from server import Server, copy_model_state
from utils.dataset import load_audio_records, load_speechfake_records
from utils.preprocess import XLSRExtractor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--device")
    parser.add_argument("--resume")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument(
        "--smoke", action="store_true", help="Run three small rounds across two stages"
    )
    parser.add_argument("--stop-after-round", type=int)
    args = parser.parse_args()

    with open(args.config) as handle:
        config = yaml.safe_load(handle)
    if args.device:
        config["device"] = args.device
    if args.smoke:
        config["training"].update(
            rounds=3,
            arrival_interval=2,
            local_epochs=1,
            classifier_batch_size=4,
            num_workers=0,
        )
        config["cfm"].update(
            initial_epochs=1, update_epochs=1, cfm_batch_size=4, steps=2
        )
        config["replay"].update(
            local_per_type=2, external_per_type=2, cfm_history_per_type=2
        )
        config["experiment_name"] = "smoke"
    max_steps = 1 if args.smoke else None

    torch.set_num_threads(config["threads"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = config["device"]
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(config["seed"])

    # Read each client's audio paths, authenticity labels and attack types.
    output_root = Path(config["output_root"])
    client_data = {}
    for client_id, client_config in config["clients"].items():
        client_data[client_id] = {}
        for split in ("train", "dev"):
            records = load_audio_records(
                client_config["dataset"],
                {
                    "root": client_config[f"{split}_root"],
                    "protocol": client_config[f"{split}_protocol"],
                },
                split=split,
            )
            if args.smoke:
                selected = []
                counts = Counter()
                for record in records:
                    if counts[record.attack] < 2:
                        selected.append(record)
                        counts[record.attack] += 1
                records = selected
            client_data[client_id][split] = records
        print(
            client_id,
            "training samples:",
            len(client_data[client_id]["train"]),
            flush=True,
        )
    if args.check_data:
        return

    if args.resume:
        saved_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        run_dir = Path(args.resume).resolve().parent
    else:
        saved_state = None
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = output_root / f'{config["experiment_name"]}_{timestamp}'
        run_dir.mkdir(parents=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    server = Server(config["clients"], W2VAASIST())
    clients = {
        client_id: Client(
            client_id,
            client_config,
            config,
            server.global_state,
            client_data[client_id]["train"],
            run_dir,
        )
        for client_id, client_config in config["clients"].items()
    }
    extractor = XLSRExtractor(config["xlsr"], device)
    if saved_state is not None:
        server.load_state_dict(saved_state["server"])
        for client_id, client in clients.items():
            client.load_state_dict(saved_state["clients"][client_id])
        random.setstate(saved_state["random"])
        np.random.set_state(saved_state["numpy"])
        torch.set_rng_state(saved_state["torch"])
        if saved_state["cuda"] is not None and device.startswith("cuda"):
            torch.cuda.set_rng_state(saved_state["cuda"], device=device)
        del saved_state
    else:
        for client_id, client in clients.items():
            _, losses = client.train_cfm(extractor, max_steps=max_steps)
            print(client_id, "initial CFM:", losses, flush=True)

    development_data = {
        client_id: data["dev"] for client_id, data in client_data.items()
    }
    best_path = run_dir / "best_classifier.pt"
    best_eer = float("inf")
    if best_path.exists():
        best_eer = torch.load(best_path, map_location="cpu", weights_only=False)[
            "dev_mean_eer_percent"
        ]

    for round_index in range(server.round_index + 1, config["training"]["rounds"] + 1):
        interval = config["training"]["arrival_interval"]
        stage = (round_index - 1) // interval
        round_results = {"round": round_index, "stage": stage, "clients": {}}

        # New audio arrives once per stage; update all CFM models before exchanging them.
        if (round_index - 1) % interval == 0:
            generator_updates = {}
            for client_id, client in clients.items():
                attack_type = client.client_config["incremental_types"][stage]
                audio_records = load_speechfake_records(
                    config["speechfake"]["raw_root"],
                    config["speechfake"]["train_protocol"],
                    "train",
                    [attack_type],
                )
                if args.smoke:
                    audio_records = audio_records[:2]
                update, losses = client.train_cfm(
                    extractor, audio_records, stage, max_steps=max_steps
                )
                generator_updates[client_id] = update
                print(client_id, f"new attack {attack_type}:", losses, flush=True)
            server.exchange_generators(generator_updates)

        # Train clients sequentially from the same global classifier parameters.
        global_state = copy_model_state(server.global_state)
        classifier_updates = {}
        for client_id, client in clients.items():
            update, losses = client.train_classifier(
                global_state,
                server.external_generators[client_id],
                extractor,
                round_index,
                max_steps=max_steps,
            )
            classifier_updates[client_id] = update
            round_results["clients"][client_id] = losses
            print(client_id, f"classifier round {round_index}:", losses, flush=True)
        server.aggregate_classifiers(classifier_updates, round_index)

        development_results = evaluate_classifier(
            server.global_state,
            development_data,
            extractor,
            device,
            batch_size=config["training"]["classifier_batch_size"],
            num_workers=config["training"]["num_workers"],
        )
        round_results["dev"] = development_results
        (run_dir / f"round_{round_index:03d}.json").write_text(
            json.dumps(round_results, indent=2)
        )
        mean_eer = float(
            np.mean([result["eer_percent"] for result in development_results.values()])
        )
        if mean_eer < best_eer:
            best_eer = mean_eer
            torch.save(
                {
                    "classifier": server.global_state,
                    "round": round_index,
                    "dev_mean_eer_percent": best_eer,
                    "config": config,
                },
                best_path,
            )

        # Save complete rounds so resumption starts at the next communication round.
        checkpoint = {
            "config": config,
            "server": server.state_dict(),
            "clients": {
                client_id: client.state_dict() for client_id, client in clients.items()
            },
            "random": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state(device) if device.startswith("cuda") else None
            ),
        }
        torch.save(checkpoint, run_dir / "last.tmp")
        (run_dir / "last.tmp").replace(run_dir / "last.pt")
        print(
            f"Round {round_index}: dev EER={mean_eer:.5f}%; output={run_dir}",
            flush=True,
        )
        if args.stop_after_round and round_index >= args.stop_after_round:
            break

    if server.round_index == config["training"]["rounds"]:
        final_model = {
            "classifier": copy_model_state(server.global_state),
            "round": server.round_index,
            "config": config,
        }
        torch.save(final_model, run_dir / "final_model.tmp")
        (run_dir / "final_model.tmp").replace(run_dir / "final_model.pt")

    print(f"Checkpoints saved to {run_dir}", flush=True)


if __name__ == "__main__":
    main()
