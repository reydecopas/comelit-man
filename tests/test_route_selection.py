"""Tests for entrance/camera route identification in the coordinator.

These cover the read-only half of the selector work: mapping the video SSRC
to a slot and identifying the routed entrance from a decoded-frame dHash.
The selector-moving half (toggle / open_entrance) is added separately.
"""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.comelit_man.coordinator import (
    ROUTE_ID_MAX_ATTEMPTS,
    ComelitLocalCoordinator,
    _assign_camera_slot,
)


def _close_coro(_hass, coro, _name):
    """Consume the coroutine handed to the fake background-task scheduler."""
    coro.close()


def _make_route_coordinator() -> ComelitLocalCoordinator:
    """Coordinator preconfigured for camera-slot tracking tests."""
    coordinator = ComelitLocalCoordinator.__new__(ComelitLocalCoordinator)
    coordinator.hass = MagicMock()
    coordinator.hass.services.async_call = AsyncMock()
    coordinator.host = "127.0.0.1"
    coordinator.port = 64100
    coordinator.token = "fake_token"
    coordinator.device_name = "Comelit Intercom"
    config_entry = MagicMock()
    config_entry.options = {"enable_notifications": True}
    config_entry.async_create_background_task.side_effect = _close_coro
    coordinator.config_entry = config_entry
    coordinator._config = MagicMock()
    coordinator._client = MagicMock()
    coordinator._video_session = None

    coordinator._camera_slots = {}
    coordinator._camera_ssrc = None
    coordinator._active_camera_slot = None
    coordinator._camera_slot_mono = None
    coordinator._camera_expectation = None

    coordinator._route_refs = {}
    coordinator._route_extra_refs = {}
    coordinator._route_store_loaded = True
    coordinator._route_store = MagicMock()
    coordinator._route_store.async_save = AsyncMock()
    coordinator._route_id_pending = False
    coordinator._route_id_done = False
    coordinator._route_id_attempts = 0
    coordinator._route_id_candidate = None
    coordinator._route_id_skip = 0
    coordinator._route_confidence = "unknown"
    coordinator._media_reestablished = False
    coordinator._video_reopen_after = 0.0

    coordinator._notify_video_state_change = AsyncMock()
    return coordinator


class TestAssignCameraSlot:
    def test_first_ssrc_takes_cam1(self):
        assert _assign_camera_slot({}, None, 0x11111111) == "cam1"

    def test_known_ssrc_keeps_slot(self):
        seen = {0x11111111: "cam2"}
        assert _assign_camera_slot(seen, "cam2", 0x11111111) == "cam2"

    def test_unseen_ssrc_takes_opposite_of_active(self):
        seen = {0x11111111: "cam1"}
        assert _assign_camera_slot(seen, "cam1", 0x22222222) == "cam2"
        seen2 = {0x22222222: "cam2"}
        assert _assign_camera_slot(seen2, "cam2", 0x11111111) == "cam1"

    def test_unseen_ssrc_without_active_uses_unused_slot(self):
        seen = {0x11111111: "cam2"}
        assert _assign_camera_slot(seen, None, 0x33333333) == "cam1"


class TestOnVideoSsrc:
    def test_first_ssrc_sets_cam1_and_fires_task(self):
        coord = _make_route_coordinator()
        coord._on_video_ssrc(0x11111111)
        assert coord._active_camera_slot == "cam1"
        assert coord._camera_ssrc == 0x11111111
        assert coord._camera_slots == {0x11111111: "cam1"}

    async def test_alternating_ssrcs_swap_slots(self):
        coord = _make_route_coordinator()
        coord._on_video_ssrc(0x11111111)
        coord._on_video_ssrc(0x22222222)
        assert coord._active_camera_slot == "cam2"
        assert coord._camera_slots[0x22222222] == "cam2"
        # Same SSRC again → the camera is known, no reassignment.
        coord._on_video_ssrc(0x11111111)
        assert coord._active_camera_slot == "cam1"

    async def test_expectation_anchors_first_unseen_ssrc(self):
        """Outbound starts answer on cam1 — the expectation anchors the slot."""
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam2"  # stale display from a previous session
        coord._camera_expectation = "cam1"
        coord._on_video_ssrc(0x44444444)
        assert coord._active_camera_slot == "cam1"
        assert coord._camera_slots[0x44444444] == "cam1"
        # Consumed on first use — a later SSRC falls back to the rules.
        assert coord._camera_expectation is None

    async def test_expectation_advance_anchors_cam2(self):
        """A toggle made while the previous call is held expects the advance."""
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam1"
        coord._camera_expectation = "cam2"
        coord._on_video_ssrc(0x55555555)
        assert coord._active_camera_slot == "cam2"

    def test_known_ssrc_overrides_expectation(self):
        coord = _make_route_coordinator()
        coord._camera_slots[0x11111111] = "cam1"
        coord._camera_expectation = "cam2"
        coord._on_video_ssrc(0x11111111)
        assert coord._active_camera_slot == "cam1"
        # Consumed even when the map answered first.
        assert coord._camera_expectation is None

    def test_same_ssrc_does_not_fire_state_change(self):
        coord = _make_route_coordinator()
        coord._on_video_ssrc(0x11111111)
        fired = []

        async def fake_notify():
            fired.append(True)

        coord._notify_video_state_change = fake_notify
        coord._on_video_ssrc(0x11111111)  # same SSRC → no change
        assert not fired

    def test_changed_slot_schedules_state_notification(self):
        coord = _make_route_coordinator()
        calls = []

        def fake_task(_hass, coro, name):
            calls.append(name)
            coro.close()

        coord.config_entry.async_create_background_task.side_effect = fake_task
        coord._on_video_ssrc(0x11111111)
        assert calls == ["comelit-camera-slot-change"]


class TestRenewalSsrc:
    """A CALL_END renewal re-arms the encoder; the SSRC must not move the slot."""

    def test_renewal_ssrc_does_not_flip_the_verified_slot(self):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam1"
        coord._route_confidence = "measured"
        coord._camera_slots[0x11111111] = "cam1"
        coord._on_video_ssrc(0x11111111)

        coord._on_media_reestablished()
        coord._on_video_ssrc(0x22222222)

        assert coord._active_camera_slot == "cam1"
        assert coord._camera_ssrc == 0x22222222
        assert coord._route_id_pending is True

    def test_renewal_new_ssrc_arms_identification_with_settling_skip(self):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam2"
        coord._route_confidence = "measured"
        coord._on_media_reestablished()

        coord._on_video_ssrc(0x33333333)

        assert coord._route_id_skip == 2
        assert coord._route_id_done is False
        assert coord._media_reestablished is False

    async def test_renewal_slot_moves_only_when_frames_agree(self):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam1"
        coord._route_confidence = "measured"
        coord._route_refs = {"cam1": 0x0000, "cam2": 0xFFFFFFFFFFFFFFFF}
        coord._on_media_reestablished()
        coord._on_video_ssrc(0x44444444)

        await coord._identify_route(0xFFFFFFFFFFFFFFFC)  # tentative cam2
        assert coord._active_camera_slot == "cam1"
        await coord._identify_route(0xFFFFFFFFFFFFFFFC)  # agreeing sample

        assert coord._active_camera_slot == "cam2"
        assert coord._camera_slots[0x44444444] == "cam2"

    def test_begin_identification_clears_a_stale_renewal_flag(self):
        coord = _make_route_coordinator()
        coord._on_media_reestablished()
        coord._begin_route_identification()
        assert coord._media_reestablished is False


class TestOutboundCameraAnchor:
    async def test_anchor_keeps_the_known_route(self):
        """A fresh call does not reset the relay, so the display must not jump to cam1."""
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam2"
        coord._arm_outbound_camera_expectation()
        assert coord._active_camera_slot == "cam2"
        assert coord._camera_expectation == "cam2"
        assert coord._route_id_pending is True
        assert coord._route_id_done is False

    async def test_anchor_keeps_existing_expectation(self):
        """The toggle path armed an advance — a plain start must not clobber it."""
        coord = _make_route_coordinator()
        coord._camera_expectation = "cam2"
        coord._arm_outbound_camera_expectation()
        assert coord._camera_expectation == "cam2"

    async def test_pending_identification_blocks_the_ssrc_guess(self):
        """While the first frame is pending, the SSRC must not overwrite the route."""
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam2"
        coord._arm_outbound_camera_expectation()
        coord._on_video_ssrc(0x12345678)
        assert coord._active_camera_slot == "cam2"
        assert coord._camera_ssrc == 0x12345678


class TestRouteIdentification:
    async def test_first_frame_bootstraps_the_reference(self):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam1"
        coord._route_id_pending = True

        await coord._identify_route(0xDEADBEEF)

        assert coord._route_refs == {"cam1": 0xDEADBEEF}
        assert coord._route_id_pending is False

    async def test_matching_reference_moves_the_slot(self):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam2"
        coord._route_refs = {"cam1": 0x0000, "cam2": 0xFFFFFFFFFFFFFFFF}
        coord._route_id_pending = True

        # One frame is only tentative; the slot must not move on a single
        # sample (after a switch the first frames can be the old entrance).
        await coord._identify_route(0x0003)
        assert coord._route_id_pending is True
        await coord._identify_route(0x0003)

        assert coord._active_camera_slot == "cam1"
        assert coord._route_id_pending is False

    async def test_unknown_second_view_is_learned(self):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam1"
        coord._route_refs = {"cam1": 0x0000}
        coord._route_id_pending = True

        await coord._identify_route(0xFFFFFFFFFFFFFFFF)

        assert coord._route_refs["cam2"] == 0xFFFFFFFFFFFFFFFF
        assert coord._active_camera_slot == "cam2"

    async def test_switch_discards_settling_frames(self):
        """Frames from the old entrance right after a switch must be ignored."""
        coord = _make_route_coordinator()
        coord._begin_route_identification(skip_samples=2)

        coord._on_video_frame(0x0F0F0F0F0F0F0F0F)
        coord._on_video_frame(0x0F0F0F0F0F0F0F0F)
        coord.config_entry.async_create_background_task.assert_not_called()
        assert coord._route_id_pending is True

        coord._on_video_frame(0x0F0F0F0F0F0F0F0F)
        coord.config_entry.async_create_background_task.assert_called_once()

    def test_new_identification_resets_sample_budget(self):
        """An already-running session must serve the new round fresh samples."""
        coord = _make_route_coordinator()
        receiver = MagicMock()
        coord._video_session = MagicMock(rtp_receiver=receiver)

        coord._begin_route_identification(skip_samples=2)

        receiver.reset_frame_callback_budget.assert_called_once_with()

    async def test_disagreeing_samples_do_not_move_the_slot(self):
        """A tentative match followed by another slot keeps the route pending."""
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam2"
        coord._route_refs = {"cam1": 0x0000, "cam2": 0xFFFFFFFFFFFFFFFF}
        coord._route_id_pending = True

        await coord._identify_route(0x0003)  # cam1, tentative
        await coord._identify_route(0xFFFFFFFFFFFFFFFC)  # cam2, tentative

        assert coord._active_camera_slot == "cam2"
        assert coord._route_id_pending is True

    async def test_ambiguous_view_is_retried(self):
        """A single inconclusive frame must not decide — the next one tries again."""
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam2"
        coord._route_refs = {"cam1": 0x0000, "cam2": 0xFFFFFFFFFFFFFFFF}
        coord._route_id_pending = True

        await coord._identify_route(0x0F0F0F0F0F0F0F0F)

        assert coord._active_camera_slot == "cam2"
        assert coord._route_id_pending is True
        assert coord._route_id_done is False
        coord._route_store.async_save.assert_not_awaited()

    async def test_ambiguous_view_keeps_the_route(self):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam2"
        coord._route_refs = {"cam1": 0x0000, "cam2": 0xFFFFFFFFFFFFFFFF}
        coord._route_id_pending = True
        coord._route_id_attempts = ROUTE_ID_MAX_ATTEMPTS - 1  # last allowed frame

        await coord._identify_route(0x0F0F0F0F0F0F0F0F)

        assert coord._active_camera_slot == "cam2"
        assert coord._route_id_pending is False
        assert coord._route_confidence == "unknown"

    async def test_ambiguous_view_does_not_publish_the_armed_expectation(self):
        """An unverifiable view must not move the label to the guessed slot."""
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam1"
        coord._camera_expectation = "cam2"
        coord._route_refs = {"cam1": 0x0000, "cam2": 0xFFFFFFFFFFFFFFFF}
        coord._route_id_pending = True
        coord._route_id_attempts = ROUTE_ID_MAX_ATTEMPTS - 1  # last allowed frame

        await coord._identify_route(0x0F0F0F0F0F0F0F0F)

        assert coord._active_camera_slot == "cam1"
        assert coord._camera_expectation is None
        assert coord._route_confidence == "fallback"

    async def test_confirmed_route_is_persisted(self):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam1"
        coord._route_refs = {"cam1": 0x0000, "cam2": 0xFFFFFFFFFFFFFFFF}
        coord._route_id_pending = True

        await coord._identify_route(0x0001)
        await coord._identify_route(0x0001)

        coord._route_store.async_save.assert_awaited_once()
        saved = coord._route_store.async_save.await_args.args[0]
        assert saved["slot"] == "cam1"
        assert saved["refs"] == {"cam1": 0x0000, "cam2": 0xFFFFFFFFFFFFFFFF}


class TestCameraLabels:
    def test_labels_default(self):
        coord = _make_route_coordinator()
        assert coord.camera_labels() == {"cam1": "Camera 1", "cam2": "Camera 2"}

    def test_labels_from_options(self):
        coord = _make_route_coordinator()
        coord.config_entry.options = {
            "enable_notifications": True,
            "camera_1_label": "Urbanización",
            "camera_2_label": "Casa",
        }
        assert coord.camera_labels() == {"cam1": "Urbanización", "cam2": "Casa"}
        assert coord.slot_for_label("Casa") == "cam2"
        assert coord.slot_for_label("unknown") is None


class TestToggleCameraSelection:
    async def test_toggle_from_active_session_arms_the_advance(self):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam1"
        coord._video_session = MagicMock(active=True)
        coord.async_stop_video = AsyncMock()
        coord.async_start_video = AsyncMock()
        coord._notify_video_state_change = AsyncMock()
        coord._video_reopen_after = time.monotonic() + 20  # audio-reopen pending

        slot = await coord.async_toggle_camera_selection()

        assert slot == "cam1"
        coord.async_stop_video.assert_awaited_once()
        assert coord._camera_expectation == "cam2"
        # The 20 s audio-reopen delay must not postpone the switching call.
        assert coord._video_reopen_after == 0.0
        coord.async_start_video.assert_awaited_once()
        kwargs = coord.async_start_video.await_args.kwargs
        assert kwargs["force_restart"] is True
        assert kwargs["by_user"] is True
        assert kwargs["relay_settle"] == 5.5

    async def test_toggle_from_idle_keeps_the_known_route(self):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam2"
        coord._video_session = None
        coord.async_start_video = AsyncMock()

        await coord.async_toggle_camera_selection()

        assert coord._camera_expectation == "cam2"
        coord.async_start_video.assert_awaited_once()


class TestOpenEntrance:
    def _doors_config(self):
        config = MagicMock()
        config.doors = [MagicMock(output_index=1, name="Portal")]
        return config

    async def test_refuses_when_view_is_inconclusive(self):
        import pytest

        coord = _make_route_coordinator()
        coord._config = self._doors_config()
        coord._active_camera_slot = "cam1"
        coord.config_entry.options = {
            "enable_notifications": True,
            "camera_1_label": "Urbanización",
            "camera_2_label": "Casa",
        }
        coord.async_start_video = AsyncMock()
        coord._wait_for_route_identification = AsyncMock(return_value="unknown")
        coord.async_open_door = AsyncMock()
        coord.async_toggle_camera_selection = AsyncMock()

        with pytest.raises(RuntimeError, match="Could not verify"):
            await coord.async_open_entrance("Casa")

        coord.async_open_door.assert_not_awaited()
        coord.async_toggle_camera_selection.assert_not_awaited()

    async def test_opens_when_route_is_already_verified(self):
        coord = _make_route_coordinator()
        coord._config = self._doors_config()
        coord._active_camera_slot = "cam2"
        coord.config_entry.options = {
            "enable_notifications": True,
            "camera_1_label": "Urbanización",
            "camera_2_label": "Casa",
        }
        coord.async_start_video = AsyncMock()
        coord._wait_for_route_identification = AsyncMock(return_value="measured")
        coord.async_open_door = AsyncMock()
        coord.async_toggle_camera_selection = AsyncMock()

        await coord.async_open_entrance("Casa")

        coord.async_toggle_camera_selection.assert_not_awaited()
        coord.async_open_door.assert_awaited_once()
        assert coord.async_open_door.await_args.args[0] is coord._config.doors[0]

    async def test_advances_until_the_target_is_verified(self):
        coord = _make_route_coordinator()
        coord._config = self._doors_config()
        coord._active_camera_slot = "cam1"
        coord.config_entry.options = {
            "enable_notifications": True,
            "camera_1_label": "Urbanización",
            "camera_2_label": "Casa",
        }
        coord.async_start_video = AsyncMock()
        coord._wait_for_route_identification = AsyncMock(return_value="measured")
        coord.async_open_door = AsyncMock()

        async def toggle():
            coord._active_camera_slot = "cam2"
            return "cam2"

        coord.async_toggle_camera_selection = AsyncMock(side_effect=toggle)

        await coord.async_open_entrance("Casa")

        coord.async_toggle_camera_selection.assert_awaited_once()
        coord.async_open_door.assert_awaited_once()

    async def test_gives_up_after_three_advances(self):
        import pytest

        coord = _make_route_coordinator()
        coord._config = self._doors_config()
        coord._active_camera_slot = "cam1"
        coord.config_entry.options = {
            "enable_notifications": True,
            "camera_1_label": "Urbanización",
            "camera_2_label": "Casa",
        }
        coord.async_start_video = AsyncMock()
        coord._wait_for_route_identification = AsyncMock(return_value="measured")
        coord.async_open_door = AsyncMock()
        coord.async_toggle_camera_selection = AsyncMock(return_value="cam1")

        with pytest.raises(RuntimeError, match="did not reach"):
            await coord.async_open_entrance("Casa")

        assert coord.async_toggle_camera_selection.await_count == 3
        coord.async_open_door.assert_not_awaited()


class TestOpenEntranceDirect:
    """The user-requested no-verification path: switch one step and strike."""

    def _coord(self) -> ComelitLocalCoordinator:
        coord = _make_route_coordinator()
        coord._config = MagicMock()
        coord._config.doors = [MagicMock(output_index=1, name="Portal")]
        coord.config_entry.options = {
            "enable_notifications": True,
            "camera_1_label": "Urbanización",
            "camera_2_label": "Casa",
        }
        coord.async_start_video = AsyncMock()
        coord.async_stop_video = AsyncMock()
        coord.async_open_door = AsyncMock()
        return coord

    async def test_from_rest_primes_then_switches_and_opens(self):
        coord = self._coord()
        coord._active_camera_slot = "cam1"

        await coord.async_open_entrance("Casa", verify=False)

        # Priming call + switching call; no fingerprint round.
        assert coord.async_start_video.await_count == 2
        for call in coord.async_start_video.await_args_list:
            assert call.kwargs["identify_route"] is False
        assert coord.async_start_video.await_args_list[1].kwargs["force_restart"] is True
        coord.async_stop_video.assert_awaited_once()
        coord.async_open_door.assert_awaited_once()
        assert coord._active_camera_slot == "cam2"
        assert coord._route_confidence == "assumed"
        assert coord.route_verified is False

    async def test_skips_the_click_when_an_assumed_route_is_active(self):
        coord = self._coord()
        coord._video_session = MagicMock(active=True)
        coord._active_camera_slot = "cam2"
        coord._route_confidence = "assumed"

        await coord.async_open_entrance("Casa", verify=False)

        coord.async_start_video.assert_not_awaited()
        coord.async_stop_video.assert_not_awaited()
        coord.async_open_door.assert_awaited_once()

    async def test_repeated_direct_tap_switches_again(self):
        """The relay returns to rest, so an idle assumed route is not trusted."""
        coord = self._coord()
        coord._active_camera_slot = "cam2"
        coord._route_confidence = "assumed"

        await coord.async_open_entrance("Casa", verify=False)

        # A full priming + switching sequence runs even though the last direct
        # open claimed cam2: the panel is back on rest and skips are unsafe.
        assert coord.async_start_video.await_count == 2
        coord.async_stop_video.assert_awaited_once()
        coord.async_open_door.assert_awaited_once()

    async def test_direct_open_publishes_progress_steps(self):
        """The 13 s sequence reports each phase on HA and an optional phone."""
        coord = self._coord()
        coord.config_entry.options = {
            "enable_notifications": True,
            "camera_1_label": "Urbanización",
            "camera_2_label": "Casa",
            "progress_notify_service": "notify.mobile_app_pxl",
        }
        coord._active_camera_slot = "cam1"

        await coord.async_open_entrance("Casa", verify=False)

        calls = coord.hass.services.async_call.await_args_list
        persistent = [
            call.args[2]["message"]
            for call in calls
            if call.args[0] == "persistent_notification" and call.args[1] == "create"
        ]
        assert persistent == [
            "Preparing the call…",
            "Switching to Casa…",
            "Opening the door…",
            "Door opened ✓",
        ]
        phone = [
            call.args[2]["message"]
            for call in calls
            if call.args[0] == "notify" and call.args[1] == "mobile_app_pxl"
        ]
        assert phone == persistent
        # One tag keeps a single phone notification instead of stacking four.
        assert {call.args[2]["data"]["tag"] for call in calls if call.args[0] == "notify"} == {
            "comelit_open"
        }

    async def test_verified_and_direct_strike_the_same_door(self):
        """Both scripts must end in the same door + relay strike."""
        door = MagicMock(output_index=1, name="Portal")
        calls = {}
        for verify, active in ((False, "cam1"), (True, "cam2")):
            coord = self._coord()
            coord._config.doors = [door]
            coord._active_camera_slot = active
            coord._wait_for_route_identification = AsyncMock(return_value="measured")
            coord.async_toggle_camera_selection = AsyncMock()

            await coord.async_open_entrance("Casa", verify=verify)

            call = coord.async_open_door.await_args
            calls[verify] = (call.args[0], call.kwargs.get("relay"))

        assert calls[False] == calls[True] == (door, None)

    async def test_direct_open_reports_a_failure(self):
        coord = self._coord()
        coord._active_camera_slot = "cam1"
        coord.async_open_door = AsyncMock(side_effect=RuntimeError("boom"))

        with pytest.raises(RuntimeError, match="boom"):
            await coord.async_open_entrance("Casa", verify=False)

        messages = [
            call.args[2]["message"]
            for call in coord.hass.services.async_call.await_args_list
            if call.args[0] == "persistent_notification" and call.args[1] == "create"
        ]
        assert messages[-1] == "Could not open Casa: boom"

    async def test_rest_camera_needs_no_switch(self):
        coord = self._coord()
        coord._active_camera_slot = "cam2"  # stale store; the relay rests on cam1

        await coord.async_open_entrance("Urbanización", verify=False)

        coord.async_start_video.assert_not_awaited()
        coord.async_stop_video.assert_not_awaited()
        coord.async_open_door.assert_awaited_once()
        assert coord._active_camera_slot == "cam1"
        assert coord._route_confidence == "assumed"


class TestProbeSelector:
    """The diagnostic service must move the relay but never strike a door."""

    async def test_probe_runs_stop_settle_and_one_call_per_cycle(self):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam1"
        coord._route_confidence = "measured"
        coord.async_start_video = AsyncMock()
        coord.async_stop_video = AsyncMock()
        coord.async_open_door = AsyncMock()

        with (
            patch("custom_components.comelit_man.coordinator.RELAY_SETTLE_COOLDOWN", 0.0),
            patch("custom_components.comelit_man.coordinator.asyncio.sleep", new=AsyncMock()),
        ):
            results = await coord.async_probe_selector(cycles=3)

        # Baseline + one identified route per call.
        assert [row["step"] for row in results] == [0, 1, 2, 3]
        assert all(row["slot"] == "cam1" for row in results)
        # Baseline view + three single calls; three stops in between.
        assert coord.async_start_video.await_count == 4
        assert coord.async_stop_video.await_count == 3
        # The diagnostic never opens a door.
        coord.async_open_door.assert_not_awaited()

    async def test_probe_keeps_the_switch_settle_and_resets_audio_delay(self):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam1"
        coord._route_confidence = "measured"
        coord.async_start_video = AsyncMock()
        coord.async_stop_video = AsyncMock()
        coord.async_open_door = AsyncMock()

        sleep = AsyncMock()
        with (
            patch("custom_components.comelit_man.coordinator.RELAY_SETTLE_COOLDOWN", 5.5),
            patch("custom_components.comelit_man.coordinator.asyncio.sleep", new=sleep),
        ):
            await coord.async_probe_selector(cycles=1)

        sleep.assert_awaited_once_with(5.5)
        for call in coord.async_start_video.await_args_list[1:]:
            assert call.kwargs["force_restart"] is True
            assert call.kwargs["relay_settle"] == 0.0
        assert coord._video_reopen_after == 0.0
        coord.async_open_door.assert_not_awaited()


class TestProbeFastDirect:
    """The fast-direct probe validates early-stop calls without a strike."""

    def _coord(self, *, early_advances: bool = True):
        coord = _make_route_coordinator()
        coord._active_camera_slot = "cam1"
        coord._route_confidence = "measured"
        coord._video_session = None
        coord.async_open_door = AsyncMock()
        slot = {"value": "cam1"}

        async def start(*args, **kwargs):
            if not kwargs.get("stop_after_accepted") or early_advances:
                slot["value"] = "cam2" if slot["value"] == "cam1" else "cam1"
            coord._active_camera_slot = slot["value"]
            coord._route_confidence = "measured"
            session = MagicMock(
                active=True,
                accepted_seconds=1.1 if kwargs.get("stop_after_accepted") else 0.9,
            )
            coord._video_session = session
            return session

        async def stop(*args, **kwargs):
            coord._video_session = None

        coord.async_start_video = AsyncMock(side_effect=start)
        coord.async_stop_video = AsyncMock(side_effect=stop)
        coord._wait_for_route_identification = AsyncMock(return_value="measured")
        return coord

    async def test_early_stop_sequence_matches_reference_without_strike(self):
        coord = self._coord()
        with patch("custom_components.comelit_man.coordinator.asyncio.sleep", new=AsyncMock()):
            results = await coord.async_probe_fast_direct(cycles=2, settle=0.5)

        assert [row["step"] for row in results] == [1, 2]
        assert all(row["ok"] is True for row in results)
        assert [row["reference_slot"] for row in results] == ["cam2", "cam1"]
        assert [row["verification_slot"] for row in results] == ["cam2", "cam1"]
        assert results[0]["early_accepted_s"] == 1.1
        # Three calls per cycle, never a door strike.
        assert coord.async_start_video.await_count == 6
        assert coord.async_stop_video.await_count == 6
        coord.async_open_door.assert_not_awaited()
        calls = coord.async_start_video.await_args_list
        early = [calls[1], calls[4]]
        for call in early:
            assert call.kwargs["stop_after_accepted"] is True
            assert call.kwargs["identify_route"] is False
        for idx in (0, 2, 3, 5):
            assert calls[idx].kwargs.get("stop_after_accepted") is None

    async def test_reports_failure_when_early_call_does_not_advance(self):
        coord = self._coord(early_advances=False)
        with patch("custom_components.comelit_man.coordinator.asyncio.sleep", new=AsyncMock()):
            results = await coord.async_probe_fast_direct(cycles=1, settle=0.5)

        assert results[0]["ok"] is False
        assert results[0]["reference_slot"] != results[0]["verification_slot"]

    async def test_refuses_to_interrupt_an_active_view(self):
        coord = self._coord()
        coord._video_session = MagicMock(active=True)

        with pytest.raises(RuntimeError, match="live view"):
            await coord.async_probe_fast_direct(cycles=1)
        coord.async_start_video.assert_not_awaited()
