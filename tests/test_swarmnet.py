"""Checks for the ns-3 scenario ns3/swarmnet (needs Docker and the sky-ns3:3.42 image).

Run: .venv/bin/python -m pytest tests -q
"""

import shutil
import subprocess

import pandas as pd
import pytest

IMAGE = "sky-ns3:3.42"


def _image_present():
    return shutil.which("docker") is not None and subprocess.run(
        ["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(not _image_present(), reason=f"needs Docker and the {IMAGE} image")


def swarmnet(tmp_path, *args):
    return subprocess.run(["docker", "run", "--rm", "-v", f"{tmp_path}:/out", IMAGE, "swarmnet", *args,
                           "--outFile=/out/out.csv"], capture_output=True, text=True)


def test_near_reports_arrive_and_far_reports_do_not(tmp_path):
    # leader 0, a drone 50 m away, a drone 3 km away (beyond the ~375 m range of the defaults)
    r = swarmnet(tmp_path, "--pos=0,0,0;50,0,0;3000,0,0", "--leader=0", "--steps=5", "--RngRun=1")
    assert r.returncode == 0, r.stderr
    d = pd.read_csv(tmp_path / "out.csv")
    assert len(d) == 5 * 2 and set(d.leader) == {0} and set(d.src) == {1, 2} and set(d.step) == set(range(5))
    near, far = d[d.src == 1], d[d.src == 2]
    assert (near.distance_m == 50).all() and (far.distance_m == 3000).all()
    assert near.received.all() and near.in_time.all()
    # 300 bytes at 6 Mbit/s take about 0.4 ms on air: a smaller delay means the clock is wrong
    assert (near.delay_ms > 0.4).all()
    assert not far.received.any() and far.delay_ms.isna().all() and not far.in_time.any()


def test_late_report_is_received_but_not_in_time(tmp_path):
    # the leader decides 0.1 ms after the step starts, before any report can arrive
    r = swarmnet(tmp_path, "--pos=0,0,0;50,0,0", "--steps=3", "--collectMs=0.1")
    assert r.returncode == 0, r.stderr
    d = pd.read_csv(tmp_path / "out.csv")
    assert d.received.all() and not d.in_time.any()


def test_reports_go_to_the_given_leader(tmp_path):
    r = swarmnet(tmp_path, "--pos=0,0,0;50,0,0;0,50,0", "--leader=1", "--steps=3")
    assert r.returncode == 0, r.stderr
    d = pd.read_csv(tmp_path / "out.csv")
    assert set(d.leader) == {1} and set(d.src) == {0, 2} and d.received.all()
    assert d.set_index("src").distance_m.round(2).to_dict() == {0: 50.0, 2: 70.71}


def test_larger_reports_take_longer(tmp_path):
    def delay(nbytes):
        r = swarmnet(tmp_path, "--pos=0,0,0;50,0,0", "--steps=3", f"--reportBytes={nbytes}")
        assert r.returncode == 0, r.stderr
        return pd.read_csv(tmp_path / "out.csv").delay_ms.mean()
    # 1300 more bytes at 6 Mbit/s take about 1.7 ms more on air
    assert delay(1400) - delay(100) > 1.5


@pytest.mark.parametrize("args", [["--pos=0,0,0;1,2"], ["--pos=0,0,0;1,2,3", "--leader=2"],
                                  ["--pos=0,0,0;1,2,3", "--collectMs=300"]])
def test_bad_input_is_refused(tmp_path, args):
    assert swarmnet(tmp_path, *args).returncode != 0
