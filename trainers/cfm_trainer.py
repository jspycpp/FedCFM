"""Client-local CFM learning and typed embedding generation."""

import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from losses.supcon import SupConLoss
from utils.dataset import GeneratedBlock


def compute_cfm_loss(
    model, features, attacks, type_to_index, config, criterion, device
):
    batch = len(features)
    flow_loss = 0
    real_vectors = []
    generated_vectors = []
    # Chunk decoder forwards to reduce activation memory.
    chunk_size = 2
    for start in range(0, batch, chunk_size):
        x = features[start : start + chunk_size].to(device).transpose(1, 2).contiguous()
        type_ids = torch.tensor(
            [type_to_index[attack] for attack in attacks[start : start + chunk_size]],
            device=device,
        )
        condition = F.one_hot(type_ids, num_classes=model.cond_dim).float()
        mask = torch.ones(x.shape[0], 1, x.shape[2], device=device)
        time = torch.rand(x.shape[0], 1, 1, device=device)
        noise = torch.randn_like(x)
        middle = (1 - (1 - model.sigma_min) * time) * noise + time * x
        target = x - (1 - model.sigma_min) * noise
        predicted = checkpoint(
            model.estimator,
            middle,
            mask,
            mu=None,
            t=time.flatten(),
            cond=condition,
            use_reentrant=False,
        )
        flow_loss = flow_loss + F.mse_loss(predicted, target) * len(x) / batch
        generated = torch.randn_like(x)
        steps = config["steps"]
        for step in range(steps):
            current_time = x.new_full((len(x),), step / steps)
            velocity = checkpoint(
                model.estimator,
                generated,
                mask,
                mu=None,
                t=current_time,
                cond=condition,
                use_reentrant=False,
            )
            generated = generated + velocity / steps
        real_vectors.append(F.normalize(x.mean(dim=-1), dim=-1))
        generated_vectors.append(F.normalize(generated.mean(dim=-1), dim=-1))
    # Compute SupCon over the complete training batch.
    views = torch.stack([torch.cat(real_vectors), torch.cat(generated_vectors)], dim=1)
    labels = torch.tensor([type_to_index[attack] for attack in attacks], device=device)
    if views.is_cuda:
        with torch.cuda.device(views.device):
            contrastive = criterion(views, labels)
    else:
        contrastive = criterion(views, labels)
    return flow_loss + config["supcon_weight"] * contrastive, flow_loss, contrastive


def train(
    model,
    optimizer,
    dataset,
    type_to_index,
    config,
    epochs,
    device,
    extractor,
    num_workers=0,
    max_steps=None,
):
    model.to(device).train()
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)
    loader = DataLoader(
        dataset,
        batch_size=config["cfm_batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=str(device).startswith("cuda"),
        collate_fn=list,
    )
    criterion = SupConLoss(temperature=config["supcon_temperature"])
    totals = {"loss": 0.0, "flow": 0.0, "supcon": 0.0, "steps": 0}
    for _ in range(epochs):
        for samples in loader:
            batch = extractor.prepare_batch(samples)
            optimizer.zero_grad(set_to_none=True)
            loss, flow, contrastive = compute_cfm_loss(
                model,
                batch["features"],
                batch["attack_types"],
                type_to_index,
                config,
                criterion,
                device,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite CFM training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            for key, value in [("loss", loss), ("flow", flow), ("supcon", contrastive)]:
                totals[key] += float(value.detach())
            totals["steps"] += 1
            if max_steps and totals["steps"] >= max_steps:
                break
        if max_steps and totals["steps"] >= max_steps:
            break
    for key in ("loss", "flow", "supcon"):
        totals[key] /= max(1, totals["steps"])
    return totals


@torch.no_grad()
def generate_embeddings(
    model,
    attacks,
    type_to_index,
    count,
    output,
    source,
    config,
    device,
    length=201,
    dtype="float32",
):
    if count < 1:
        raise ValueError("Generation count must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model.to(device).eval()
    blocks = []
    for attack in attacks:
        if attack not in type_to_index:
            raise ValueError(f"Generator has no condition for {attack}")
        filename = hashlib.sha256(attack.encode()).hexdigest()[:20] + ".npy"
        path = output / filename
        array = np.lib.format.open_memmap(
            path, mode="w+", dtype=dtype, shape=(count, length, 1024)
        )
        for start in range(0, count, config["cfm_batch_size"]):
            size = min(config["cfm_batch_size"], count - start)
            type_ids = torch.full(
                (size,), type_to_index[attack], device=device, dtype=torch.long
            )
            condition = F.one_hot(type_ids, num_classes=model.cond_dim).float()
            generated = model(
                condition, length=length, steps=config["steps"]
            ).transpose(1, 2)
            if (
                tuple(generated.shape) != (size, length, 1024)
                or not torch.isfinite(generated).all()
            ):
                raise ValueError(f"Invalid generated embeddings for {attack}")
            array[start : start + size] = generated.cpu().numpy()
        array.flush()
        del array
        blocks.append(GeneratedBlock(str(path), attack, count, source))
    return blocks
