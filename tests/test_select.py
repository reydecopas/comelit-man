"""Unit tests for the entrance camera selector entity."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from custom_components.comelit_man.select import ComelitCameraSelector


def _make_selector(slot: str | None) -> ComelitCameraSelector:
    """Build a selector with a mocked coordinator and known active slot."""
    coordinator = MagicMock()
    coordinator.active_camera_slot = slot
    coordinator.camera_labels.return_value = {
        "cam1": "Urbanización",
        "cam2": "Casa",
    }
    coordinator.slot_for_label.side_effect = (
        lambda label: {"Urbanización": "cam1", "Casa": "cam2"}.get(label)
    )
    coordinator.video_session = MagicMock(active=True)
    coordinator.async_wait_for_route = AsyncMock(return_value="measured")
    coordinator.async_toggle_camera_selection = AsyncMock()

    selector = ComelitCameraSelector.__new__(ComelitCameraSelector)
    selector.coordinator = coordinator
    selector._entry_id = "entry_abc"
    return selector


def test_options_are_the_two_labels():
    selector = _make_selector("cam1")
    assert selector.options == ["Urbanización", "Casa"]


def test_current_option_follows_the_active_slot():
    assert _make_selector("cam2").current_option == "Casa"
    assert _make_selector(None).current_option is None


async def test_selecting_the_active_camera_does_not_toggle():
    selector = _make_selector("cam2")

    await selector.async_select_option("Casa")

    selector.coordinator.async_toggle_camera_selection.assert_not_awaited()


async def test_selecting_the_other_camera_toggles_once():
    selector = _make_selector("cam2")

    await selector.async_select_option("Urbanización")

    selector.coordinator.async_toggle_camera_selection.assert_awaited_once()


async def test_inconclusive_view_advances_once_towards_another_camera():
    selector = _make_selector("cam1")
    selector.coordinator.async_wait_for_route = AsyncMock(return_value="unknown")

    await selector.async_select_option("Casa")

    selector.coordinator.async_toggle_camera_selection.assert_awaited_once()


async def test_inconclusive_view_does_not_toggle_when_already_on_target():
    """A fresh call can move the relay by itself — never toggle blindly."""
    selector = _make_selector("cam2")
    selector.coordinator.async_wait_for_route = AsyncMock(return_value="fallback")

    await selector.async_select_option("Casa")

    selector.coordinator.async_toggle_camera_selection.assert_not_awaited()
