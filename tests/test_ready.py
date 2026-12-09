"""Race day: Fatma's READY file (t1_track.perception_out read_ready / wait_for_ready / ready_problems)
and run_perception's wait_ready switch. Uses a COPY of closed1 in a temp folder (her repo is never touched)."""
import shutil
from datetime import datetime, timedelta, timezone

import pytest

import run_perception_t2_t3_t4 as run_perception
from t1_track.perception_out import (is_fresh, load_perception_track, read_ready, ready_problems,
                                     wait_for_ready)


@pytest.fixture
def closed1(tmp_path):
    """A copy of closed1's track folder (no READY in it) + its loaded info."""
    folder = tmp_path / "closed1"
    shutil.copytree(run_perception.find_track_yaml("closed1").parent, folder)
    _, info = load_perception_track(folder / "track.yaml", d_min=0.1)
    return folder, info


def stamp(t: datetime) -> str:
    """Fatma's made= format."""
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def write_ready(folder, info, made=None, **changes):
    """READY like her tool writes it; made defaults to now."""
    values = {k: info[k] for k in ("track_id", "track_hash", "boundary_hash")} | changes
    made = made or datetime.now(timezone.utc)
    lines = [f"{k}={v}" for k, v in values.items()] + [f"made={stamp(made)}"]
    (folder / "READY").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_no_ready_file_gives_none(tmp_path):
    assert read_ready(tmp_path) is None


def test_ready_file_is_read(tmp_path):
    (tmp_path / "READY").write_text("track_id=race\n\ntrack_hash = 0123456789abcdef\nno equals sign\n"
                                    "made=2026-11-21T10:00:00Z\n", encoding="utf-8")
    assert read_ready(tmp_path) == {"track_id": "race", "track_hash": "0123456789abcdef",
                                    "made": "2026-11-21T10:00:00Z"}


def test_wait_returns_when_ready_appears(tmp_path):
    checks = []

    def fake_sleep(s):                     # READY "appears" during the 3rd wait
        checks.append(s)
        if len(checks) == 3:
            (tmp_path / "READY").write_text("track_id=race\n", encoding="utf-8")

    assert wait_for_ready(tmp_path, poll_s=0.5, sleep=fake_sleep) == {"track_id": "race"}
    assert checks == [0.5, 0.5, 0.5]


def test_wait_gives_up_after_timeout(tmp_path):
    with pytest.raises(TimeoutError):
        wait_for_ready(tmp_path, poll_s=0.5, timeout_s=2.0, sleep=lambda s: None)


def test_matching_ready_has_no_problems(closed1):
    folder, info = closed1
    write_ready(folder, info)
    assert ready_problems(info, read_ready(folder)) == []


def test_wrong_track_hash_is_a_problem(closed1):
    folder, info = closed1
    write_ready(folder, info, track_hash="0000000000000000")
    problems = ready_problems(info, read_ready(folder))
    assert len(problems) == 1 and problems[0].startswith("track_hash")


def test_run_perception_waits_then_accepts_a_matching_folder(closed1, tmp_path):
    folder, info = closed1
    write_ready(folder, info)
    code = run_perception.run_perception(tmp_path / "out", track_yaml=folder / "track.yaml", wait_ready=True)
    assert code == 0 and (tmp_path / "out" / "track.csv").exists()


def test_run_perception_refuses_a_folder_that_does_not_match_ready(closed1, tmp_path):
    folder, info = closed1
    write_ready(folder, info, boundary_hash="ffffffffffffffff")
    code = run_perception.run_perception(tmp_path / "out", track_yaml=folder / "track.yaml", wait_ready=True)
    assert code == 2 and not (tmp_path / "out" / "track.csv").exists()


START = datetime(2026, 11, 21, 18, 0, 0, 500000, tzinfo=timezone.utc)   # "our program started"


def test_fresh_means_made_at_or_after_the_start():
    assert is_fresh({"made": "2026-11-21T18:00:00Z"}, START)       # same second counts (made has no fractions)
    assert is_fresh({"made": "2026-11-21T18:05:00Z"}, START)
    assert not is_fresh({"made": "2026-11-21T17:59:59Z"}, START)
    assert not is_fresh({"track_id": "x"}, START)                   # no made time -> treated as old
    assert is_fresh({"track_id": "x"}, None)                        # no start time given -> any READY counts


def test_wait_ignores_an_old_ready_until_a_new_one_is_written(tmp_path):
    (tmp_path / "READY").write_text(f"track_id=old\nmade={stamp(START - timedelta(hours=1))}\n", encoding="utf-8")
    checks = []

    def fake_sleep(s):                     # her tool rewrites READY during the 2nd wait
        checks.append(s)
        if len(checks) == 2:
            (tmp_path / "READY").write_text(f"track_id=new\nmade={stamp(START + timedelta(minutes=3))}\n",
                                            encoding="utf-8")

    ready = wait_for_ready(tmp_path, sleep=fake_sleep, newer_than=START)
    assert ready["track_id"] == "new" and len(checks) == 2


def test_a_matching_ready_left_from_before_the_start_is_still_ignored(closed1):
    folder, info = closed1
    write_ready(folder, info, made=datetime.now(timezone.utc) - timedelta(hours=1))   # left over, but matching
    with pytest.raises(TimeoutError):      # it keeps waiting -- shown here with a short timeout
        wait_for_ready(folder, timeout_s=1.0, sleep=lambda s: None, newer_than=datetime.now(timezone.utc))
