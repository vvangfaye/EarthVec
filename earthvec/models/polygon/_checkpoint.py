"""Read tensor dictionaries from the public FFL and PolyWorld releases."""

from collections.abc import Mapping

import torch


def read_weights(source):
    state = source if isinstance(source, Mapping) else torch.load(source, map_location="cpu", weights_only=True)
    for name in ("model_state_dict", "model", "state_dict", "net"):
        # Some PolyWorld bundles use "model" for just the R2U-Net.
        if name == "model" and any(k in state for k in ("matching", "polyworld_matching")):
            continue
        if isinstance(state.get(name), Mapping):
            state = state[name]
    return {name.removeprefix("module."): tensor for name, tensor in state.items()}
