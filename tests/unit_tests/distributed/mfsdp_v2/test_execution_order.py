# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Coverage for the execution cursor and the weight-prefetch plan."""

import gc
from weakref import ref

import pytest
from torch import nn

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.execution_order import (
    Action,
    ExecutionEvent,
    ExecutionEventKind,
    ExecutionOrder,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.phase import Phase


def test_cursor_wraps_across_weight_hooks():
    """One cursor follows every hook, including adjacent repeated calls."""
    first, second = nn.Module(), nn.Module()
    events = [
        ExecutionEvent(first, ExecutionEventKind.PRE_FORWARD),
        ExecutionEvent(first, ExecutionEventKind.PRE_FORWARD),
        ExecutionEvent(second, ExecutionEventKind.PRE_FORWARD),
        ExecutionEvent(first, ExecutionEventKind.PRE_BACKWARD),
        ExecutionEvent(second, ExecutionEventKind.PRE_BACKWARD),
        ExecutionEvent(first, ExecutionEventKind.PRE_BACKWARD),
    ]
    order = ExecutionOrder(events)
    for _ in range(2):
        for index, event in enumerate(events):
            assert order.peek() == event
            assert list(order.successors()) == events[index + 1 :]
            order.advance()
        assert order.position == 0


def test_plan_assigns_actions_to_each_slot():
    """Each slot prefetches later hooks until its element budget is filled."""
    modules = [nn.Linear(1, 1) for _ in range(4)]
    order = ExecutionOrder(
        [ExecutionEvent(module, ExecutionEventKind.PRE_FORWARD) for module in modules]
    )
    # Successor sizes are 3. A budget of 5 includes the first (0 < 5) and the second
    # (3 < 5), then stops before a third because 6 >= 5.
    order.build_plan(lambda _event: 5, lambda _module: 3)
    assert order.actions_at(0) == [
        Action(modules[1], Phase.FORWARD),
        Action(modules[2], Phase.FORWARD),
    ]
    assert order.actions_at(2) == [Action(modules[3], Phase.FORWARD)]
    assert order.actions_at(3) == []

    order.build_plan(lambda _event: None, lambda _module: 3)
    assert order.actions_at(0) == [Action(modules[1], Phase.FORWARD)]
    order.build_plan(lambda _event: 0, lambda _module: 3)
    assert order.actions_at(0) == []


def test_append_discards_a_stale_plan():
    """A plan belongs to the trace it was built from."""
    module = nn.Linear(1, 1)
    order = ExecutionOrder([ExecutionEvent(module, ExecutionEventKind.PRE_FORWARD)])
    order.build_plan(lambda _event: 0, lambda _module: 1)
    assert order.actions_at(0) == []
    order.append(ExecutionEvent(module, ExecutionEventKind.PRE_BACKWARD))
    with pytest.raises(RuntimeError, match="plan"):
        order.actions_at(0)


def test_empty_order_can_be_populated():
    """Recording does not move the cursor, so replay starts at the first event."""
    order = ExecutionOrder()
    assert order.peek() is None
    with pytest.raises(RuntimeError, match="empty"):
        order.advance()
    event = ExecutionEvent(nn.Module(), ExecutionEventKind.PRE_FORWARD)
    order.append(event)
    assert order.peek() == event
    assert list(order.successors()) == []
    order.advance()
    assert order.position == 0
    assert order.peek() == event


def test_order_does_not_keep_modules_alive():
    """The sequence and its plan hold weak references and skip dead modules."""
    first, second = nn.Module(), nn.Module()
    order = ExecutionOrder(
        [
            ExecutionEvent(first, ExecutionEventKind.PRE_FORWARD),
            ExecutionEvent(second, ExecutionEventKind.PRE_FORWARD),
        ]
    )
    order.build_plan(lambda _event: None, lambda _module: 1)
    assert order.actions_at(0) == [Action(second, Phase.FORWARD)]
    second_ref = ref(second)
    del second
    gc.collect()
    assert second_ref() is None
    assert list(order) == [ExecutionEvent(first, ExecutionEventKind.PRE_FORWARD)]
    assert list(order.successors()) == []
    assert order.actions_at(0) == []
