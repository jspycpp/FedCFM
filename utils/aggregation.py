"""Federated averaging of classifier parameters."""

from collections import OrderedDict
import torch


def fedavg(states):
    keys = tuple(states[0])
    result = OrderedDict()
    for key in keys:
        tensors = [state[key].detach().cpu() for state in states]
        reference = tensors[0]
        if reference.is_floating_point():
            result[key] = torch.stack(tensors).mean(dim=0)
        elif key.endswith("num_batches_tracked"):
            result[key] = torch.stack(tensors).max(dim=0).values
        else:
            result[key] = reference.clone()
    return result
