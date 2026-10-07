# SPDX-License-Identifier: Apache-2.0
import pytest

import px4_indoor_ekf as ekf
from aether_harness import preflight

from test_p0_ekf_height_ref import EXPECTED_ORDER, FakeClient, _harness_stub


def _issued(client):
    return [(t, a) for t, a, _ in client.calls]


def test_M1_helper_sets_and_compares_the_heading_pair_before_the_ekf2_restart():
    c = FakeClient()
    ekf.apply_indoor_ekf(c, wait_s=1.0, clock=lambda: 0.0, sleep=lambda s: None)
    issued = _issued(c)
    i_set_type = issued.index(("px4-param", ("set", "EKF2_MAG_TYPE", "1")))
    i_set_rate = issued.index(("px4-param", ("set", "SENS_MAG_RATE", "50")))
    i_cmp_type = issued.index(("px4-param", ("compare", "EKF2_MAG_TYPE", "1")))
    i_cmp_rate = issued.index(("px4-param", ("compare", "SENS_MAG_RATE", "50")))
    i_stop = issued.index(("px4-ekf2", ("stop",)))
    i_status = issued.index(("px4-ekf2", ("status",)))
    assert i_set_type < i_set_rate < i_cmp_type < i_cmp_rate < i_status < i_stop
    sets = [i for i, (t, a) in enumerate(issued) if t == "px4-param" and a[0] == "set"]
    cmps = [i for i, (t, a) in enumerate(issued) if t == "px4-param" and a[0] == "compare"]
    assert len(sets) == 4 and len(cmps) == 4 and max(sets) < min(cmps)
    assert issued[: len(EXPECTED_ORDER)] == EXPECTED_ORDER
    assert dict(ekf.INDOOR_EKF_PARAMS)["EKF2_MAG_TYPE"] == "1"
    assert dict(ekf.INDOOR_EKF_PARAMS)["SENS_MAG_RATE"] == "50"


@pytest.mark.parametrize("fail_at", [
    ("px4-param", ("set", "EKF2_MAG_TYPE", "1")),
    ("px4-param", ("set", "SENS_MAG_RATE", "50")),
    ("px4-param", ("compare", "EKF2_MAG_TYPE", "1")),
    ("px4-param", ("compare", "SENS_MAG_RATE", "50")),
])
def test_M2_a_failed_heading_step_stops_before_the_restart(fail_at):
    c = FakeClient(fail_at=fail_at)
    with pytest.raises(ekf.StepError) as ei:
        ekf.apply_indoor_ekf(c, wait_s=1.0, clock=lambda: 0.0, sleep=lambda s: None)
    issued = _issued(c)
    assert issued[-1] == fail_at
    assert not any(t == "px4-ekf2" for t, _ in issued)
    assert fail_at[1][1] in str(ei.value)
    assert ei.value.record["steps"][-1]["step"] == f"{fail_at[1][0]}_{fail_at[1][1]}" and ei.value.record["steps"][-1]["rc"] == 1
    assert ei.value.record["after"] is None


def test_M3_allowlist_accepts_the_heading_pair_by_name_and_still_rejects_other_ekf2_keys():
    params = {"EKF2_HGT_REF": "0", "EKF2_GPS_CTRL": "5", "EKF2_MAG_TYPE": "1", "SENS_MAG_RATE": "50.0000", "COM_ARM_WO_GPS": "1", "CAL_MAG0_ID": "197388"}
    assert preflight.px4_params_not_allowed(params) == {}
    params["EKF2_HEAD_NOISE"] = "0.1"
    params["EKF2_MAG_ACCLIM"] = "5.0"
    assert preflight.px4_params_not_allowed(params) == {"EKF2_HEAD_NOISE": "0.1", "EKF2_MAG_ACCLIM": "5.0"}
    for name, _ in ekf.INDOOR_EKF_PARAMS:
        assert name in preflight.PX4_PARAM_ALLOWLIST, name
    assert preflight.px4_params_not_allowed({"EKF2_MAG_TYPE": "1"}, allow=set(), prefixes=preflight.PX4_PARAM_ALLOWLIST_PREFIXES) == {"EKF2_MAG_TYPE": "1"}


def test_M4_record_and_harness_mark_carry_the_full_parameter_set():
    inner = FakeClient()
    h = _harness_stub(lambda k, tool, *args, timeout=20.0: inner(tool, *args, timeout=timeout))
    rec = h._apply_indoor_ekf(1)
    assert rec["params"] == [["EKF2_HGT_REF", "0"], ["EKF2_GPS_CTRL", "5"], ["EKF2_MAG_TYPE", "1"], ["SENS_MAG_RATE", "50"]]
    mark = next(k for k in h.timeline if k.startswith("S3b PX4 1 indoor EKF"))
    for token in ("EKF2_HGT_REF=0", "EKF2_GPS_CTRL=5", "EKF2_MAG_TYPE=1", "SENS_MAG_RATE=50", "ekf2 restart"):
        assert token in mark, token
    steps = [s["step"] for s in rec["steps"]]
    assert steps.index("set_SENS_MAG_RATE") < steps.index("compare_EKF2_HGT_REF") < steps.index("compare_SENS_MAG_RATE") < steps.index("ekf2_stop")


def test_M5_helper_record_text_names_the_mechanism_not_a_random_draw():
    text = ekf.__doc__
    assert "haglYawResetReq" in text and "1.5 m" in text
    assert "_mag_lpf" in text and "SENS_MAG_RATE" in text and "EKF2_MAG_TYPE=1" in text
    assert "yaw_rate x 0.6 s" in text
    assert "sacc 0.5 == EKF2_REQ_SACC" in text
    assert "ground truth" in text


def test_M6_cli_description_names_the_heading_pair():
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(SystemExit):
        ekf.main(["--help"])
    text = buf.getvalue()
    for token in ("EKF2_HGT_REF=0", "EKF2_GPS_CTRL=5", "EKF2_MAG_TYPE=1", "SENS_MAG_RATE=50"):
        assert token in text, token
