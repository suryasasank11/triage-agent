from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


@pytest.fixture
def stub_model():
    def create(structured, turns=()):
        selections = AsyncMock(side_effect=turns)
        return SimpleNamespace(
            selections=selections,
            bind_tools=lambda tools, **kwargs: SimpleNamespace(ainvoke=selections),
            with_structured_output={schema: SimpleNamespace(ainvoke=invoke)
                                    for schema, invoke in structured.items()}.__getitem__,
        )

    return create
