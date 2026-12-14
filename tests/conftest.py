"""CI shards: `--shard i/n` runs every n-th collected test from the i-th, so n jobs cover the suite exactly once."""

from __future__ import annotations

import pytest

from rigfit.musculoskeletal import MyoBody


@pytest.fixture(scope="session")
def myo_body() -> MyoBody:
    return MyoBody()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--shard", default="0/1", help="i/n: run only the i-th of n interleaved slices of the collected tests")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    i, _, n = config.getoption("shard").partition("/")
    if not (i.isdigit() and n.isdigit() and int(i) < int(n)):
        raise pytest.UsageError(f"--shard takes i/n with 0 <= i < n, not {config.getoption('shard')}")
    i, n = int(i), int(n)
    if n == 1:
        return
    config.hook.pytest_deselected(items=[it for k, it in enumerate(items) if k % n != i])
    items[:] = items[i::n]
