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

"""Weak execution trace and the weight-prefetch actions for each event slot."""

from collections.abc import Callable, Iterable, Iterator
from enum import Enum, auto
from typing import NamedTuple
from weakref import ref

from torch import nn

from .phase import Phase


class ExecutionEventKind(Enum):
    """Hooks that anchor the weight-prefetch trace."""

    PRE_FORWARD = auto()
    """This module is about to run forward."""

    PRE_BACKWARD = auto()
    """This module is about to run backward."""


class ExecutionEvent(NamedTuple):
    """One recorded hook on a module."""

    module: nn.Module
    kind: ExecutionEventKind

    def phase(self) -> Phase:
        """Return the parameter phase gathered for this hook."""
        if self.kind is ExecutionEventKind.PRE_FORWARD:
            return Phase.FORWARD
        if self.kind is ExecutionEventKind.PRE_BACKWARD:
            return Phase.BACKWARD
        raise ValueError(
            f"Weight prefetch requires PRE_FORWARD or PRE_BACKWARD, got {self.kind!r}."
        )


class Action(NamedTuple):
    """Gather one later module's parameters while the current hook runs."""

    module: nn.Module
    phase: Phase


class ExecutionOrder:
    """Store one execution trace and a cursor across every hook.

    ``build_plan`` turns the trace into ``actions[slot]``, the weight-prefetch
    actions to run when the cursor is at that slot. Appending discards a plan
    built for an older trace.
    """

    def __init__(self, items: Iterable[ExecutionEvent] = ()) -> None:
        """Create a weak sequence, preserving every repeated occurrence."""
        self._items: list[tuple[ref[nn.Module], ExecutionEventKind]] = []
        self._position = 0
        self._plan: list[list[tuple[ref[nn.Module], Phase]]] | None = None
        for item in items:
            self.append(item)

    @property
    def position(self) -> int:
        """Index of the next event to consume."""
        return self._position

    def append(self, item: ExecutionEvent) -> None:
        """Append a hook without consuming it."""
        if item.kind not in (ExecutionEventKind.PRE_FORWARD, ExecutionEventKind.PRE_BACKWARD):
            raise ValueError(
                f"Execution order records PRE_FORWARD or PRE_BACKWARD, got {item.kind!r}."
            )
        self._items.append((ref(item.module), item.kind))
        self._plan = None

    def __iter__(self) -> Iterator[ExecutionEvent]:
        """Iterate over live occurrences without retaining their modules."""
        for index in range(len(self._items)):
            event = self._event_at(index)
            if event is not None:
                yield event

    def peek(self, offset: int = 0) -> ExecutionEvent | None:
        """Read an event relative to the cursor without wrapping or advancing."""
        index = self._position + offset
        if not 0 <= index < len(self._items):
            return None
        return self._event_at(index)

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

    def build_plan(
        self,
        budget: Callable[[ExecutionEvent], int | None],
        numel: Callable[[nn.Module], int],
    ) -> None:
        """Fill each slot with the successor unshards its prefetch budget allows.

        ``budget`` returns the current hook's limit in parameter elements. None
        selects one successor. Zero selects none. A successor is included when the
        elements already chosen are still inside the budget, then its own size counts.
        """
        plan: list[list[tuple[ref[nn.Module], Phase]]] = []
        count = len(self._items)
        for index in range(count):
            event = self._event_at(index)
            actions: list[tuple[ref[nn.Module], Phase]] = []
            if event is not None:
                actions = self._actions_for(index, budget(event), numel)
            plan.append(actions)
        self._plan = plan

    def actions_at(self, slot: int) -> list[Action]:
        """Return the weight-prefetch actions for one event slot."""
        if self._plan is None:
            raise RuntimeError("FSDP weight prefetch plan is not built.")
        if not 0 <= slot < len(self._plan):
            raise IndexError(
                f"Event slot {slot} is outside an execution order of {len(self._plan)}."
            )
        actions: list[Action] = []
        for module_ref, phase in self._plan[slot]:
            module = module_ref()
            if module is None:
                break
            actions.append(Action(module, phase))
        return actions

    def _event_at(self, index: int) -> ExecutionEvent | None:
        module_ref, kind = self._items[index]
        module = module_ref()
        return None if module is None else ExecutionEvent(module, kind)

    def _actions_for(
        self,
        index: int,
        prefetch_size: int | None,
        numel: Callable[[nn.Module], int],
    ) -> list[tuple[ref[nn.Module], Phase]]:
        actions: list[tuple[ref[nn.Module], Phase]] = []
        prefetched_size = 0
        for successor_index in range(index + 1, len(self._items)):
            if prefetch_size is not None and prefetched_size >= prefetch_size:
                break
            successor = self._event_at(successor_index)
            if successor is None:
                break
            actions.append((ref(successor.module), successor.phase()))
            if prefetch_size is None:
                break
            prefetched_size += numel(successor.module)
        return actions
