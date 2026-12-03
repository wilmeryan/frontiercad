from __future__ import annotations

import json
import uuid

import pytest

from frontiercad.canary import CANARY_GUID, CANARY_STRING, require_canary
from tests.conftest import SAMPLES_DIR


def test_guid_is_a_uuid_and_part_of_the_string() -> None:
    assert str(uuid.UUID(CANARY_GUID)) == CANARY_GUID
    assert CANARY_GUID in CANARY_STRING


def test_require_canary() -> None:
    assert require_canary(CANARY_STRING) == CANARY_STRING
    with pytest.raises(ValueError, match="canary"):
        require_canary("something else")


def test_every_sample_json_file_carries_the_canary() -> None:
    json_files = sorted(SAMPLES_DIR.rglob("*.json"))
    assert len(json_files) >= 3
    for path in json_files:
        assert json.loads(path.read_text())["canary"] == CANARY_STRING, path


def test_reference_solution_source_carries_the_canary() -> None:
    for path in SAMPLES_DIR.rglob("*.py"):
        assert CANARY_STRING in path.read_text(), path
