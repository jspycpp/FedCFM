"""AASIST training with cross-entropy, distillation and optional FedProx."""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def train(
    model,
    optimizer,
    dataset,
    config,
    device,
    extractor,
    teacher=None,
    reference=None,
    max_steps=None,
):
    model.to(device).train()
    if teacher is not None:
        teacher.to(device).eval().requires_grad_(False)
    for state in optimizer.state.values():
        for name, value in state.items():
            if torch.is_tensor(value):
                state[name] = value.to(device)

    loader = DataLoader(
        dataset,
        batch_size=config["classifier_batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=str(device).startswith("cuda"),
        collate_fn=list,
    )
    losses = {"ce": 0.0, "kd": 0.0, "prox": 0.0, "steps": 0}

    for epoch in range(config["local_epochs"]):
        for samples in loader:
            batch = extractor.prepare_batch(samples)
            features = batch["features"].to(device)
            labels = batch["labels"].to(device)
            sources = batch["sources"]
            optimizer.zero_grad(set_to_none=True)

            # Keep the complete training batch while offloading saved activations.
            with torch.autograd.graph.save_on_cpu(pin_memory=features.is_cuda):
                _, _, logits = model(features.unsqueeze(1).transpose(2, 3))
                ce_loss = F.cross_entropy(logits, labels)
                kd_loss = logits.new_zeros(())
                proximal_loss = logits.new_zeros(())

                local_samples = torch.tensor(
                    [source != "external" for source in sources], device=device
                )
                if teacher is not None and config["kd_weight"] and local_samples.any():
                    # The frozen local teacher only distills local observations/replay.
                    with torch.no_grad():
                        _, _, teacher_logits = teacher(
                            features[local_samples].unsqueeze(1).transpose(2, 3)
                        )
                    temperature = config["kd_temperature"]
                    kd_loss = (
                        F.kl_div(
                            F.log_softmax(logits[local_samples] / temperature, dim=1),
                            F.softmax(teacher_logits / temperature, dim=1),
                            reduction="batchmean",
                        )
                        * temperature**2
                    )

                if config["fedprox_mu"]:
                    proximal_loss = (
                        sum(
                            (parameter - reference[name].to(device)).square().sum()
                            for name, parameter in model.named_parameters()
                        )
                        / 2
                    )

                total_loss = (
                    ce_loss
                    + config["kd_weight"] * kd_loss
                    + config["fedprox_mu"] * proximal_loss
                )

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

            losses["ce"] += ce_loss.item()
            losses["kd"] += kd_loss.item()
            losses["prox"] += proximal_loss.item()
            losses["steps"] += 1
            if max_steps and losses["steps"] >= max_steps:
                break
        if max_steps and losses["steps"] >= max_steps:
            break

    for name in ("ce", "kd", "prox"):
        losses[name] /= max(1, losses["steps"])
    return losses
