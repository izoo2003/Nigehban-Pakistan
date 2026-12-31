"""Track-expiry rules, with no model and no video."""

from __future__ import annotations

import pytest

from traffic.tracking.expiry import expired_track_ids


def test_track_is_kept_until_it_has_been_unseen_longer_than_the_lost_window() -> None:
    last_seen = {1: 10.0, 2: 10.5}
    assert expired_track_ids(last_seen, now_s=12.0, lost_track_seconds=2.0) == ()
    assert expired_track_ids(last_seen, now_s=12.1, lost_track_seconds=2.0) == (1,)
    assert expired_track_ids(last_seen, now_s=12.6, lost_track_seconds=2.0) == (1, 2)


def test_negative_lost_window_is_rejected() -> None:
    with pytest.raises(ValueError, match="lost_track_seconds"):
        expired_track_ids({1: 0.0}, now_s=1.0, lost_track_seconds=-0.1)
