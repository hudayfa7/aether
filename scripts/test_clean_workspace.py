# SPDX-License-Identifier: Apache-2.0
"""Functional tests for the workspace cleanup script (hermetic: no ROS, no GPU)."""
import hashlib
import os
import shutil
import sqlite3
import subprocess
import time

import pytest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clean_workspace.sh")
OLD = ("--days", "0")  # age is inode change time, which a test cannot back-date

pytestmark = pytest.mark.skipif(shutil.which("zstd") is None, reason="clean_workspace.sh needs zstd")


def script_in(ws):
    """A copy inside the throwaway tree, so a broken script cannot clean the real workspace."""
    copy = ws / "scripts" / "clean_workspace.sh"
    if not copy.exists():
        copy.parent.mkdir()
        shutil.copy(SCRIPT, copy)
    return str(copy)


def run(ws, *args, **env):
    env = dict(os.environ, AETHER_WS=str(ws), **env)
    return subprocess.run(["bash", script_in(ws), *args], env=env, cwd=ws, capture_output=True, text=True)


def shim(ws, tool, body):
    bin_dir = ws / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / tool).write_text("#!/bin/sh\n" + body)
    (bin_dir / tool).chmod(0o755)
    return f"{bin_dir}{os.pathsep}{os.environ['PATH']}"


def backdate(path, days=30):
    when = time.time() - days * 86400
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            os.utime(os.path.join(root, name), (when, when), follow_symlinks=False)
    os.utime(path, (when, when), follow_symlinks=False)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def snapshot(ws):
    return sorted((str(p.relative_to(ws)), p.is_file() and sha(p)) for p in ws.rglob("*"))


def unzstd(path):
    return subprocess.run(["zstd", "-dc", str(path)], capture_output=True, check=True).stdout


def make_target(parent, name="target", extra=None, marker=True):
    d = parent / name
    (d / "debug" / "deps").mkdir(parents=True)
    (d / "debug" / "deps" / "libfoo.rlib").write_bytes(os.urandom(4096))
    if marker:
        (d / ".rustc_info.json").write_text("{}")
        (d / "CACHEDIR.TAG").write_text("Signature: 8a477f597d28d172789f06886806bc55")
    if extra:
        (d / extra).write_text("not compiler output")
    return d


def make_bag(run_dir, closed=True, rows=200, sub="bag"):
    bag = run_dir / sub if sub else run_dir
    bag.mkdir(parents=True)
    db = bag / "bag_0.db3"
    con = sqlite3.connect(db)
    con.execute("create table messages (id integer primary key, data blob)")
    con.executemany("insert into messages (data) values (?)", [(b"voxel" * 500,)] * rows)
    con.commit()
    con.close()
    if closed:
        (bag / "metadata.yaml").write_text("rosbag2_bagfile_information: {}\n")
    return db


def archive_beside(db, source=None):
    subprocess.run(["zstd", "-q", "-k", str(source or db), "-o", str(db) + ".zst"], check=True)
    return str(db) + ".zst"


@pytest.fixture
def ws(tmp_path):
    script_in(tmp_path)
    (tmp_path / "logs_local" / "path_to_bar" / "stage").mkdir(parents=True)
    (tmp_path / "logs_local" / "runs").mkdir()
    return tmp_path


@pytest.fixture
def stage(ws):
    return ws / "logs_local" / "path_to_bar" / "stage"


@pytest.fixture
def runs(ws):
    return ws / "logs_local" / "runs"


def test_a_dry_run_leaves_every_file_exactly_as_it_was(ws, stage, runs):
    make_target(stage / "a")
    make_bag(runs / "fresh_archive")
    archive_beside(make_bag(runs / "matching_archive"))
    before = snapshot(ws)

    res = run(ws, *OLD)

    assert res.returncode == 0, res.stderr
    assert snapshot(ws) == before
    assert "would delete build folder: logs_local/path_to_bar/stage/a/target" in res.stdout
    assert "would compress: logs_local/runs/fresh_archive/bag/bag_0.db3" in res.stdout
    assert "would remove (matching archive exists): logs_local/runs/matching_archive/bag/bag_0.db3" in res.stdout


def test_a_folder_that_is_not_purely_cargo_output_is_left_alone(ws, stage):
    control = make_target(stage / "control")
    left_alone = [
        make_target(stage / "c", marker=False),
        make_target(stage / "d", extra="notes.txt"),
        make_target(stage / "e", extra=".notes"),
        make_target(stage / "f", extra="..notes"),
        make_target(stage / "g", extra="tmp"),
        make_target(stage / "h", name="old_target"),
    ]
    kept = make_target(ws, name="kept")
    (stage / "i").mkdir()
    os.symlink(kept, stage / "i" / "target")

    res = run(ws, "--apply", *OLD)

    assert res.returncode == 0, res.stderr
    assert not control.exists()
    for d in left_alone:
        assert (d / "debug" / "deps" / "libfoo.rlib").exists(), d
    assert os.path.islink(stage / "i" / "target") and (kept / ".rustc_info.json").exists()
    assert "deleted 1 build folder(s)" in res.stdout


def test_anything_touched_in_the_last_n_days_is_left_alone_whatever_its_date_says(ws, stage, runs):
    target = make_target(stage / "a")
    db = make_bag(runs / "r1")
    backdate(target)
    backdate(db.parent)

    res = run(ws, "--apply")

    assert res.returncode == 0, res.stderr
    assert (target / ".rustc_info.json").exists()
    assert db.exists() and not os.path.exists(str(db) + ".zst")
    assert "deleted 0 build folder(s), compressed 0 recording(s) untouched for 7 day(s)" in res.stdout

    res = run(ws, "--apply", "--days", "0")

    assert res.returncode == 0, res.stderr
    assert not target.exists() and not db.exists()


def test_an_untouched_closed_rosbag_is_compressed_and_restores_byte_for_byte(ws, runs):
    db = make_bag(runs / "r1")
    original = open(db, "rb").read()

    res = run(ws, "--apply", *OLD)

    assert res.returncode == 0, res.stderr
    archive = str(db) + ".zst"
    assert not db.exists() and not os.path.exists(archive + ".part")
    assert unzstd(archive) == original
    assert (db.parent / "metadata.yaml").exists()
    assert "compressed 1 recording(s)" in res.stdout


def test_an_unclosed_bag_a_kept_run_and_a_file_that_is_not_a_bag_are_left_alone(ws, runs):
    control = make_bag(runs / "control")
    unclosed = make_bag(runs / "unclosed", closed=False)
    kept = make_bag(runs / "h2_keep_me")
    (ws / "logs_local" / "keep_uncompressed.txt").write_text("# still read by the slow tests\nh2_keep_me\n")
    not_sqlite = runs / "odd" / "bag" / "bag_0.db3"
    not_sqlite.parent.mkdir(parents=True)
    not_sqlite.write_bytes(b"definitely not a database")
    (not_sqlite.parent / "metadata.yaml").write_text("x: 1\n")
    index = control.parent / "index.sqlite"
    shutil.copy(control, index)

    res = run(ws, "--apply", *OLD)

    assert res.returncode == 0, res.stderr
    for db in (unclosed, kept, not_sqlite, index):
        assert db.exists() and not os.path.exists(str(db) + ".zst"), db
    assert not control.exists() and os.path.exists(str(control) + ".zst")
    assert "compressed 1 recording(s)" in res.stdout


def test_a_different_archive_already_there_keeps_both_and_does_not_block_the_other_bags(ws, runs):
    db = make_bag(runs / "r1")
    digest = sha(db)
    other = ws / "other.bin"
    other.write_bytes(b"some other recording")
    archive = archive_beside(db, source=other)
    second = make_bag(runs / "r2")

    res = run(ws, "--apply", *OLD)

    assert res.returncode == 1
    assert "STOP" in res.stderr
    assert sha(db) == digest
    assert unzstd(archive) == b"some other recording"
    assert not second.exists() and os.path.exists(str(second) + ".zst")


def test_an_archive_that_does_not_reproduce_the_bag_is_discarded_and_the_bag_is_kept(ws, runs):
    db = make_bag(runs / "r1")
    digest = sha(db)
    damaged = bytearray(open(db, "rb").read())
    damaged[-1] ^= 0xFF
    (ws / "damaged.bin").write_bytes(damaged)
    subprocess.run(["zstd", "-q", str(ws / "damaged.bin"), "-o", str(ws / "damaged.zst")], check=True)
    # a zstd whose compressor "succeeds" with that archive; every other call is the real zstd
    path = shim(ws, "zstd", (
        f'case " $* " in *" -o "*) ;; *) exec "{shutil.which("zstd")}" "$@" ;; esac\n'
        'prev=; for a; do [ "$prev" = -o ] && out=$a; prev=$a; done\n'
        f'cp "{ws / "damaged.zst"}" "$out"\n'))

    res = run(ws, "--apply", *OLD, PATH=path)

    assert res.returncode == 1
    assert "VERIFY FAILED" in res.stderr
    assert sha(db) == digest
    assert not os.path.exists(str(db) + ".zst") and not os.path.exists(str(db) + ".zst.part")


def test_a_partial_view_of_logs_local_is_refused(ws, stage, runs):
    target = make_target(stage / "a")
    db = make_bag(runs / "r1")
    # a container that mounts only the runs folder: no keep file, no shared lock
    inside_container = shim(ws, "mountpoint", "exit 0\n")

    res = run(ws, "--apply", *OLD, PATH=inside_container)

    assert res.returncode == 2
    assert "partial view" in res.stderr
    assert (target / ".rustc_info.json").exists() and db.exists()
