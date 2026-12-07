# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Weak, phase-tagged execution sequences with a sequential cursor."""

from collections.abc import Iterable, Iterator
from enum import Enum, auto
from typing import NamedTuple
from weakref import ref

from torch import nn

from .phase import Phase


class ExecutionEventKind(Enum):
    """Weight prefetch and gradient-pack actions stored in one execution trace."""

    UNSHARD = auto()
    """Gather this module's parameters for the event's phase."""

    GRADIENT_PACK = auto()
    """Pack this module's reduce-scatter input. The unshard view skips these."""


class ExecutionEvent(NamedTuple):
    """A module action and its compute phase."""

    module: nn.Module
    phase: Phase
    kind: ExecutionEventKind = ExecutionEventKind.UNSHARD


class ExecutionOrderView:
    """Sequential cursor over events of one kind.

    `append` keeps only that kind. The cursor then matches an execution order
    whose trace contains just those events.
    """

    def __init__(self, kind: ExecutionEventKind) -> None:
        """Follow events of `kind`."""
        self._kind = kind
        self._items: list[tuple[ref[nn.Module], Phase]] = []
        self._position = 0

    @property
    def position(self) -> int:
        """Index of the next event to consume."""
        return self._position

    def append(self, item: ExecutionEvent) -> None:
        """Keep an event of this kind without consuming it."""
        if item.kind is not self._kind:
            return
        self._items.append((ref(item.module), item.phase))

    def peek(self, offset: int = 0) -> ExecutionEvent | None:
        """Read an event relative to the cursor without wrapping or advancing."""
        index = self._position + offset
        if not 0 <= index < len(self._items):
            return None
        module_ref, phase = self._items[index]
        module = module_ref()
        return None if module is None else ExecutionEvent(module, phase)

    def successors(self) -> Iterator[ExecutionEvent]:
        """Look ahead from the current occurrence without wrapping or advancing."""
        offset = 1
        while (event := self.peek(offset)) is not None:
            yield event
            offset += 1

    def advance(self) -> None:
        """Consume one occurrence and automatically wrap at the end of the trace."""
        if not self._items:
            raise RuntimeError("Cannot advance an empty FSDP execution order.")
        self._position = (self._position + 1) % len(self._items)


class ExecutionOrder:
    """Weak execution trace. Weight prefetch follows `unshard`."""

    def __init__(self, items: Iterable[ExecutionEvent] = ()) -> None:
        """Create a weak sequence, preserving every repeated occurrence."""
        self._items: list[tuple[ref[nn.Module], Phase, ExecutionEventKind]] = []
        self.unshard = ExecutionOrderView(ExecutionEventKind.UNSHARD)
        for item in items:
            self.append(item)

    def append(self, item: ExecutionEvent) -> None:
        """Append an event. The unshard view keeps only unshard events."""
        self._items.append((ref(item.module), item.phase, item.kind))
        self.unshard.append(item)

    def __iter__(self) -> Iterator[ExecutionEvent]:
        """Iterate over live events without retaining their modules."""
        for module_ref, phase, kind in self._items:
            module = module_ref()
            if module is not None:
                yield ExecutionEvent(module, phase, kind)
