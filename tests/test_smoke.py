"""Smoke test: proves pytest is wired up and the project config is importable."""

import src


def test_src_package_imports() -> None:
    assert src is not None
