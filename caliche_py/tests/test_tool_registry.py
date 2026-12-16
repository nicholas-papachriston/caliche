"""Tests for active/deferred tool registry controls."""

from __future__ import annotations

import tempfile

import pytest

from caliche import (
    ToolRegistry,
    create_apply_patch_tool,
    create_calculator_tool,
)


def test_calculator_tool_executes_add():
    tool = create_calculator_tool()
    result = tool.execute({"operation": "add", "a": 2, "b": 2})
    assert result["success"] is True, result
    assert "4" in result["content"]


def test_inactive_tools_are_hidden_from_schemas_and_execution():
    registry = ToolRegistry()
    registry.register(create_calculator_tool())
    registry.register_deferred(create_apply_patch_tool())
    schemas = registry.get_tool_schemas()
    assert len(schemas) == 1
    assert schemas[0]["name"] == "calculator"
    assert registry.is_active("apply_patch") is False

    denied = registry.execute(
        "apply_patch",
        {
            "patch": "*** Begin Patch\n*** Add File: x\n+y\n*** End Patch\n",
        },
        workspace=tempfile.gettempdir(),
    )
    assert denied["success"] is False
    assert "not active" in (denied.get("error") or "")

    registry.activate(["apply_patch"])
    assert registry.is_active("apply_patch") is True
    assert len(registry.get_tool_schemas()) == 2
    registry.deactivate(["apply_patch"])
    assert registry.is_active("apply_patch") is False
    registry.activate_all()
    assert registry.is_active("apply_patch") is True


class _NamedTool:
    """A custom tool whose name keeps the case it was given."""

    def __init__(self, name: str) -> None:
        self._name = name

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return "custom test tool"

    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}


def test_a_custom_tool_with_capitals_activates_and_deactivates_by_its_name() -> None:
    registry = ToolRegistry()
    registry.register(create_calculator_tool())
    registry.register_deferred(_NamedTool("getWeather"))
    assert registry.active_tool_names() == ["calculator"]

    registry.activate(["getWeather"])
    assert registry.active_tool_names() == ["calculator", "getWeather"]
    registry.deactivate(["getWeather"])
    assert registry.active_tool_names() == ["calculator"]

    registry.activate([" getweather "])
    assert registry.active_tool_names() == ["calculator", "getWeather"]


def test_an_unknown_or_ambiguous_name_raises_and_changes_nothing() -> None:
    registry = ToolRegistry()
    registry.register(_NamedTool("Foo"))
    registry.register(_NamedTool("foo"))
    registry.set_active_tools(["Foo"])

    with pytest.raises(ValueError, match="no registered tool is named `nope`"):
        registry.deactivate(["Foo", "nope"])
    with pytest.raises(ValueError, match="`FOO` matches more than one registered tool: Foo, foo"):
        registry.activate(["FOO"])
    assert registry.active_tool_names() == ["Foo"]
