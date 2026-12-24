# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from moshi.modules.streaming import State, StreamingModule


class RecordingState(State):
    def __init__(self, batch_size, events, name, fail_enter):
        super().__init__(batch_size, torch.device("cpu"))
        self.events = events
        self.name = name
        self.fail_enter = fail_enter

    def __enter__(self):
        self.events.append(("enter", self.name))
        if self.fail_enter:
            raise RuntimeError("enter failed")

    def __exit__(self, exc_type, exc_value, traceback):
        self.events.append(("exit", self.name))


class ExampleModule(StreamingModule[RecordingState]):
    def __init__(self, events, name):
        super().__init__()
        self.events = events
        self.name = name
        self.fail_init = False
        self.fail_enter = False

    def _init_streaming_state(self, batch_size):
        if self.fail_init:
            raise RuntimeError("init failed")
        return RecordingState(batch_size, self.events, self.name, self.fail_enter)


@pytest.mark.parametrize("failure", ["fail_init", "fail_enter"])
def test_streaming_start_failure_rolls_back(failure):
    events = []
    root = ExampleModule(events, "root")
    root.first = ExampleModule(events, "first")
    root.second = ExampleModule(events, "second")
    setattr(root.second, failure, True)

    with pytest.raises(RuntimeError, match="failed"):
        with root.streaming(1):
            pytest.fail("Streaming should not have started")

    assert not any(module.is_streaming for module in (root, root.first, root.second))
    assert [event for event in events if event[0] == "exit"] == [
        ("exit", "first"), ("exit", "root")
    ]

    setattr(root.second, failure, False)
    with root.streaming(1):
        assert all(module.is_streaming for module in (root, root.first, root.second))
    assert not any(module.is_streaming for module in (root, root.first, root.second))


def test_streaming_start_conflict_preserves_existing_stream():
    events = []
    root = ExampleModule(events, "root")
    root.first = ExampleModule(events, "first")
    root.second = ExampleModule(events, "second")

    with root.second.streaming(1):
        previous_state = root.second.get_streaming_state()[""]
        with pytest.raises(AssertionError, match="already streaming"):
            with root.streaming(1):
                pytest.fail("Streaming should not have started")

        assert not root.is_streaming
        assert not root.first.is_streaming
        assert root.second.is_streaming
        assert root.second.get_streaming_state()[""] is previous_state
        assert ("exit", "second") not in events
        assert [event for event in events if event[0] == "exit"] == [
            ("exit", "first"), ("exit", "root")
        ]

    with root.streaming(1):
        assert root.is_streaming
        assert root.first.is_streaming
        assert root.second.is_streaming
    assert not any(module.is_streaming for module in (root, root.first, root.second))
