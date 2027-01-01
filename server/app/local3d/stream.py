"""Runs models that are larger than the graphics memory: parts are read from the model files when they are needed.

Only the part that is working takes up graphics memory. The next part is read in the background meanwhile, and the
operating system keeps the files in whatever memory is free. The weights and the result are the same as without this.
"""

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open


class Files:
    """All tensors of a model folder by name, read on request."""

    def __init__(self, folder: Path):
        self.where = {}
        for path in sorted(folder.glob("*.safetensors")):
            handle = safe_open(path, framework="pt")
            self.where |= {name: handle for name in handle.keys()}  # noqa: SIM118 - not a dict

    def read(self, names: list[str]) -> dict[str, torch.Tensor]:
        return {n: self.where[n].get_tensor(n).clone() for n in names}  # clone: read now, not at first use


class Streamed:
    """`model` was created without weights (on the meta device). `parts` are the names of the modules to stream, in
    the order they run. Everything else is loaded at once and stays. The first parts also stay while `keep` lasts."""

    def __init__(self, model: torch.nn.Module, folder: Path, parts: list[str], device: str, dtype: torch.dtype, keep=0):
        self.files, self.device, self.dtype = Files(folder), device, dtype
        self.model, self.pool, self.ready = model, ThreadPoolExecutor(1), {}
        self.parts = [
            (name, [f"{name}.{p}" for p, _ in model.get_submodule(name).named_parameters()]) for name in parts
        ]
        streamed = {n for _, names in self.parts for n in names}
        self.place(self.files.read([n for n, _ in model.named_parameters() if n not in streamed]))
        for name, buffer in list(model.named_buffers()):
            owner, _, leaf = name.rpartition(".")
            model.get_submodule(owner)._buffers[leaf] = buffer.to(device)
        self.kept = 0
        size = torch.finfo(dtype).bits // 8
        hooked = []
        for name, names in self.parts:
            keep -= sum(p.numel() for p in model.get_submodule(name).parameters()) * size
            if keep >= 0 and not hooked:
                self.place(self.files.read(names))
                self.kept += 1
            else:
                hooked.append((name, names))
        for i, (name, names) in enumerate(hooked):
            following = hooked[(i + 1) % len(hooked)]
            module = model.get_submodule(name)
            module.register_forward_pre_hook(lambda _m, _a, here=(name, names), then=following: self.enter(here, then))
            module.register_forward_hook(lambda _m, _a, _o, names=names: self.leave(names))

    def place(self, tensors: dict[str, torch.Tensor]) -> None:
        for name, value in tensors.items():
            self.set(name, value.to(self.device, self.dtype))

    def set(self, name: str, value: torch.Tensor) -> None:
        owner, _, leaf = name.rpartition(".")
        self.model.get_submodule(owner)._parameters[leaf] = torch.nn.Parameter(value, requires_grad=False)

    def enter(self, here: tuple[str, list[str]], then: tuple[str, list[str]]) -> None:
        waiting: Future | None = self.ready.pop(here[0], None)
        self.place(waiting.result() if waiting else self.files.read(here[1]))
        self.ready = {then[0]: self.pool.submit(self.files.read, then[1])}

    def leave(self, names: list[str]) -> None:
        for name in names:
            owner, _, leaf = name.rpartition(".")
            old = self.model.get_submodule(owner)._parameters[leaf]
            self.set(name, torch.empty(old.shape, dtype=old.dtype, device="meta"))

    def close(self) -> None:
        """Frees the memory. The model cannot be used afterwards."""
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.ready, self.files.where = {}, {}
        self.leave([n for n, _ in self.model.named_parameters()])
