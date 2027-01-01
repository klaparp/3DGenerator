"""A pretend graphics card for PyTorch builds without one. Calculations are real (on the processor), but tensors that
were sent to "cuda" say so, may not be mixed with others, and are counted. Shows wrong placement and memory peaks.

Not seen: scratch space inside one operation, the driver's own share, and speed.
"""

import weakref

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_flatten, tree_map

CUDA = torch.device("cuda", 0)
used = {"now": 0, "peak": 0}
_seen: dict[int, int] = {}


def _count(t: torch.Tensor) -> None:
    storage = t.untyped_storage()
    key = storage._cdata
    if key in _seen:
        return
    _seen[key] = size = storage.nbytes()
    used["now"] += size
    used["peak"] = max(used["peak"], used["now"])

    def gone():
        used["now"] -= _seen.pop(key, 0)

    weakref.finalize(storage, gone)


class OnCard(torch.Tensor):
    @staticmethod
    def __new__(cls, inner):
        t = torch.Tensor._make_wrapper_subclass(
            cls, inner.shape, strides=inner.stride(), storage_offset=inner.storage_offset(), dtype=inner.dtype
        )
        t.inner, t.kept = inner, inner.untyped_storage()  # the same storage object for as long as this tensor lives
        _count(inner)
        return t

    def __repr__(self, **_):
        return f"OnCard({tuple(self.shape)}, {self.dtype})"

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        flat, _ = tree_flatten((args, kwargs or {}))
        for t in flat:
            if isinstance(t, torch.Tensor) and not isinstance(t, OnCard) and t.dim() > 0:
                raise RuntimeError(f"{func}: a tensor {tuple(t.shape)} is on the {t.device}, others are on the card")
        off, back = lambda t: t.inner if isinstance(t, OnCard) else t, {}
        for t in flat:
            if isinstance(t, OnCard):
                back[id(t.inner)] = t
        out = func(*tree_map(off, args), **tree_map(off, kwargs or {}))
        return (
            tree_map(lambda t: back.get(id(t)) or OnCard(t) if isinstance(t, torch.Tensor) else t, out)
            if not isinstance(out, torch.Tensor)
            else (back[id(out)] if id(out) in back else OnCard(out))
        )


def _cuda(d) -> bool:
    return isinstance(d, (str, torch.device)) and str(d).startswith("cuda")


class Card(TorchFunctionMode):
    """Catches what names a device before PyTorch notices that there is no card."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        name = getattr(func, "__name__", "")
        if name == "__get__" and args and isinstance(args[0], OnCard):
            if func == torch.Tensor.device.__get__:
                return CUDA
            if func == torch.Tensor.is_cuda.__get__:
                return True
        if name == "tolist" and isinstance(args[0], OnCard):
            return args[0].inner.tolist()
        if name in ("to", "cpu", "cuda", "type_as") and isinstance(args[0], torch.Tensor):
            return self.move(name, func, args, kwargs)
        if _cuda(kwargs.get("device")):
            kwargs["device"] = "cpu"
            return OnCard(func(*tree_map(lambda a: a.inner if isinstance(a, OnCard) else a, args), **kwargs))
        return func(*args, **kwargs)

    def move(self, name, func, args, kwargs):
        x, rest, target = args[0], list(args[1:]), None
        if name == "cpu":
            target, rest = "cpu", []
        elif name == "cuda":
            target, rest = "cuda", []
        elif name == "type_as":
            target, rest = ("cuda" if isinstance(rest[0], OnCard) else "cpu"), [rest[0].dtype]
        else:
            if isinstance(kwargs.get("device"), (str, torch.device)):
                target = str(kwargs["device"])
            kwargs.pop("device", None)
            for i, a in enumerate(rest):
                if isinstance(a, torch.Tensor):
                    target, rest[i] = ("cuda" if isinstance(a, OnCard) else str(a.device)), a.dtype
                elif isinstance(a, (str, torch.device)):
                    target, rest[i] = str(a), None
            rest = [a for a in rest if isinstance(a, torch.dtype)]
        here = isinstance(x, OnCard)
        there = here if target is None else target.startswith("cuda")
        inner = x.inner if here else x
        if target == "meta":
            return inner.to("meta")
        moved = inner.to(*rest, **kwargs) if rest or kwargs else inner
        if here == there:
            return x if moved is inner else (OnCard(moved) if there else moved)
        moved = moved.clone() if moved is inner else moved  # another memory: always a copy
        return OnCard(moved) if there else moved


def pretend(monkeypatch, free_gb: float) -> None:
    """`free_gb` before the program starts; torch.cuda answers accordingly."""
    cuda = torch.cuda
    free = lambda: free_gb * 2**30 - used["now"]  # noqa: E731
    for name, value in {
        "is_available": lambda: True,
        "is_bf16_supported": lambda including_emulation=True: True,
        "mem_get_info": lambda *_: (free(), 4 * 2**30),
        "memory_allocated": lambda *_: used["now"],
        "max_memory_allocated": lambda *_: used["peak"],
        "max_memory_reserved": lambda *_: used["peak"],
        "get_device_name": lambda *_: "pretend card",
        "empty_cache": lambda: None,
    }.items():
        monkeypatch.setattr(cuda, name, value)
