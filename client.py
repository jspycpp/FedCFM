"""Local generator updates, replay and classifier training."""

import copy
from pathlib import Path
import tempfile

import torch
from torch.utils.data import ConcatDataset

from models.aasist.model import W2VAASIST
from models.cfm.model import CFM
from server import copy_model_state
from trainers import cfm_trainer, classifier_trainer
from trainers.cfm_trainer import generate_embeddings
from utils.dataset import AudioDataset, GeneratedDataset


def offload_to_cpu(model, optimizer=None):
    model.cpu()
    if optimizer is not None:
        for state in optimizer.state.values():
            for name, value in state.items():
                if torch.is_tensor(value):
                    state[name] = value.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Client:
    def __init__(
        self, client_id, client_config, config, initial_state, records, run_dir
    ):
        self.client_id = client_id
        self.client_config = client_config
        self.config = config
        self.device = torch.device(config["device"])
        self.cache_dir = Path(run_dir) / "cache" / client_id
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.base_records = list(records)
        self.bonafide_records = [record for record in records if record.label == 0]
        self.base_types = [
            f'{client_config["dataset"]}:{attack}'
            for attack in client_config["base_types"]
        ]
        self.incremental_types = [
            f"speechfake:{attack}" for attack in client_config["incremental_types"]
        ]
        all_types = self.base_types + self.incremental_types
        self.type_to_index = {attack: index for index, attack in enumerate(all_types)}
        # Reserve all condition slots before training; time encoding needs an even size.
        self.cond_dim = len(all_types) + len(all_types) % 2

        self.generator = CFM(self.cond_dim, config["cfm"])
        self.generator_optimizer = torch.optim.Adam(
            self.generator.parameters(), lr=config["cfm"]["learning_rate"]
        )
        self.classifier = W2VAASIST()
        self.classifier.load_state_dict(initial_state, strict=True)
        self.classifier_optimizer = torch.optim.Adam(
            self.classifier.parameters(),
            lr=config["training"]["learning_rate"],
            weight_decay=config["training"]["weight_decay"],
        )

        self.teacher_state = None
        self.previous_generator = None
        self.history_types = []
        self.seen_types = []
        self.current_types = []
        self.stage = -1
        self.bootstrapped = False

    def train_cfm(self, extractor, new_records=None, stage=None, max_steps=None):
        """Fit the initial CFM or update it when a new attack arrives."""
        cfm_config = self.config["cfm"]
        replay_config = self.config["replay"]

        with tempfile.TemporaryDirectory(dir=self.cache_dir) as cache_dir:
            if new_records is None:
                spoof_records = [
                    record for record in self.base_records if record.label == 1
                ]
                training_data = AudioDataset(spoof_records)
                epochs = cfm_config["initial_epochs"]
                self.seen_types = list(self.base_types)
            else:
                self.previous_generator = copy.deepcopy(self.generator)
                self.previous_generator.eval().requires_grad_(False)
                self.history_types = list(self.seen_types)

                history_files = generate_embeddings(
                    self.previous_generator,
                    self.history_types,
                    self.type_to_index,
                    replay_config["cfm_history_per_type"],
                    cache_dir,
                    "local_replay",
                    cfm_config,
                    self.device,
                    dtype=replay_config["storage_dtype"],
                )
                offload_to_cpu(self.previous_generator)
                training_data = ConcatDataset(
                    [AudioDataset(new_records), GeneratedDataset(history_files)]
                )
                epochs = cfm_config["update_epochs"]
                self.current_types = [self.incremental_types[stage]]
                self.seen_types = self.history_types + self.current_types
                self.stage = stage

            losses = cfm_trainer.train(
                self.generator,
                self.generator_optimizer,
                training_data,
                self.type_to_index,
                cfm_config,
                epochs=epochs,
                device=self.device,
                extractor=extractor,
                num_workers=self.config["training"]["num_workers"],
                max_steps=max_steps,
            )

        self.bootstrapped = True
        offload_to_cpu(self.generator, self.generator_optimizer)
        extractor.offload()
        generator_update = {
            "state": copy_model_state(self.generator),
            "types": tuple(self.seen_types),
            "type_to_index": dict(self.type_to_index),
            "cond_dim": self.cond_dim,
            "version": self.stage,
        }
        return generator_update, losses

    def train_classifier(
        self, global_state, external_generators, extractor, round_index, max_steps=None
    ):
        """Train on local bonafide audio and generated spoof embeddings."""
        replay_config = self.config["replay"]
        cfm_config = self.config["cfm"]
        teacher = None
        if self.teacher_state is not None:
            teacher = W2VAASIST()
            teacher.load_state_dict(self.teacher_state, strict=True)
            teacher.eval().requires_grad_(False)
        self.classifier.load_state_dict(global_state, strict=True)

        with tempfile.TemporaryDirectory(
            prefix=f"round{round_index}_", dir=self.cache_dir
        ) as directory:
            cache_dir = Path(directory)
            local_files = []
            external_files = []

            # Replay old attacks with the frozen generator and new attacks with the updated one.
            if self.history_types:
                local_files.extend(
                    generate_embeddings(
                        self.previous_generator,
                        self.history_types,
                        self.type_to_index,
                        replay_config["local_per_type"],
                        cache_dir / "history",
                        "local_replay",
                        cfm_config,
                        self.device,
                        dtype=replay_config["storage_dtype"],
                    )
                )
                offload_to_cpu(self.previous_generator)
            current_types = (
                self.current_types if self.history_types else self.seen_types
            )
            local_files.extend(
                generate_embeddings(
                    self.generator,
                    current_types,
                    self.type_to_index,
                    replay_config["local_per_type"],
                    cache_dir / "current",
                    "local_replay",
                    cfm_config,
                    self.device,
                    dtype=replay_config["storage_dtype"],
                )
            )
            offload_to_cpu(self.generator)

            for source_id, update in external_generators.items():
                missing_types = sorted(set(update["types"]) - set(self.seen_types))
                if not missing_types:
                    continue
                external_generator = CFM(update["cond_dim"], cfm_config)
                external_generator.load_state_dict(update["state"], strict=True)
                external_files.extend(
                    generate_embeddings(
                        external_generator,
                        missing_types,
                        update["type_to_index"],
                        replay_config["external_per_type"],
                        cache_dir / source_id,
                        "external",
                        cfm_config,
                        self.device,
                        dtype=replay_config["storage_dtype"],
                    )
                )
                offload_to_cpu(external_generator)
                del external_generator

            training_data = ConcatDataset(
                [
                    AudioDataset(self.bonafide_records, source="local_real"),
                    GeneratedDataset(local_files),
                    GeneratedDataset(external_files),
                ]
            )
            losses = classifier_trainer.train(
                self.classifier,
                self.classifier_optimizer,
                training_data,
                self.config["training"],
                self.device,
                extractor,
                teacher=teacher,
                reference=global_state,
                max_steps=max_steps,
            )
            losses["data"] = {
                "real": len(self.bonafide_records),
                "local_replay": sum(file.count for file in local_files),
                "external": sum(file.count for file in external_files),
                "local_types": list(self.seen_types),
                "external_types": [file.attack for file in external_files],
            }

        self.teacher_state = copy_model_state(self.classifier)
        offload_to_cpu(self.classifier, self.classifier_optimizer)
        if teacher is not None:
            offload_to_cpu(teacher)
        extractor.offload()
        losses["teacher_used"] = teacher is not None
        return copy_model_state(self.classifier), losses

    def state_dict(self):
        return {
            "classifier": copy_model_state(self.classifier),
            "generator": copy_model_state(self.generator),
            "classifier_optimizer": self.classifier_optimizer.state_dict(),
            "generator_optimizer": self.generator_optimizer.state_dict(),
            "previous_classifier": self.teacher_state,
            "previous_generator": (
                copy_model_state(self.previous_generator)
                if self.previous_generator is not None
                else None
            ),
            "history_types": self.history_types,
            "seen_types": self.seen_types,
            "current_types": self.current_types,
            "stage": self.stage,
            "bootstrapped": self.bootstrapped,
            "type_to_index": self.type_to_index,
        }

    def load_state_dict(self, state):
        self.classifier.load_state_dict(state["classifier"], strict=True)
        self.generator.load_state_dict(state["generator"], strict=True)
        self.classifier_optimizer.load_state_dict(state["classifier_optimizer"])
        self.generator_optimizer.load_state_dict(state["generator_optimizer"])
        self.teacher_state = state["previous_classifier"]
        if state["previous_generator"] is not None:
            self.previous_generator = copy.deepcopy(self.generator)
            self.previous_generator.load_state_dict(
                state["previous_generator"], strict=True
            )
            self.previous_generator.eval().requires_grad_(False)
        self.history_types = state["history_types"]
        self.seen_types = state["seen_types"]
        self.current_types = state["current_types"]
        self.stage = state["stage"]
        self.bootstrapped = state["bootstrapped"]
