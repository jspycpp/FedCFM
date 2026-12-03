"""Generator exchange and classifier aggregation."""

from collections import OrderedDict

import torch

from utils.aggregation import fedavg


def copy_model_state(model_or_state):
    """Create an independent CPU snapshot of model parameters."""
    if isinstance(model_or_state, torch.nn.Module):
        state = model_or_state.state_dict()
    else:
        state = model_or_state
    return OrderedDict(
        (name, tensor.detach().cpu().clone()) for name, tensor in state.items()
    )


class Server:
    def __init__(self, client_ids, initial_classifier):
        self.client_ids = tuple(client_ids)
        self.global_state = copy_model_state(initial_classifier)
        self.generators = {}
        self.external_generators = {}
        self.round_index = 0

    def exchange_generators(self, generator_updates):
        """Receive all generators and distribute the other three to each client."""
        self.generators = {
            client_id: {**update, "state": copy_model_state(update["state"])}
            for client_id, update in generator_updates.items()
        }
        self.external_generators = {
            client_id: {
                source_id: generator
                for source_id, generator in self.generators.items()
                if source_id != client_id
            }
            for client_id in self.client_ids
        }

    def aggregate_classifiers(self, classifier_updates, round_index):
        """Average the four classifier updates after local training finishes."""
        self.global_state = fedavg(
            [classifier_updates[client_id] for client_id in self.client_ids]
        )
        self.round_index = round_index

    def state_dict(self):
        return {
            "global_state": copy_model_state(self.global_state),
            "generators": self.generators,
            "round_index": self.round_index,
        }

    def load_state_dict(self, state):
        self.global_state = copy_model_state(state["global_state"])
        self.round_index = state["round_index"]
        self.exchange_generators(state["generators"])
