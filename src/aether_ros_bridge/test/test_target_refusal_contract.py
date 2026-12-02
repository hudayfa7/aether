# SPDX-License-Identifier: Apache-2.0
"""Source checks on the bridge node: refusal wiring and planner init order."""
import re

from test_odom_drain_contract import _code, _statement


def _function(code, name):
    m = re.search(r"void\s+" + name + r"\s*\(", code)
    assert m, f"{name} not found"
    open_at = code.index("{", m.end())
    depth = 0
    for j in range(open_at, len(code)):
        if code[j] == "{":
            depth += 1
        elif code[j] == "}":
            depth -= 1
            if depth == 0:
                return code[open_at:j + 1]
    raise AssertionError(f"unbalanced braces in {name}")


def test_refusal_subscription_is_relative_reliable_and_in_the_default_group():
    code = _code()
    sub = _statement(
        code,
        r"refusal_sub_\s*=\s*create_subscription<geometry_msgs::msg::PoseStamped>\(",
    )
    assert '"aether/target_refused"' in sub
    assert '"/aether/target_refused"' not in sub
    assert "aether_qos::refusal_qos()" in sub
    assert "odom_opts" not in sub and "callback_group" not in sub
    assert "on_target_refused(" in sub
    assert len(re.findall(r"create_callback_group\(", code)) == 1


def test_refusal_callback_forwards_through_one_ffi_call_and_counts_unmatched():
    code = _code()
    body = _function(code, "on_target_refused")
    assert body.count("aether_report_target_refused_class(") == 1
    assert body.count("static_cast<float>(") == 3
    assert "target_frame_" in body
    assert re.search(r"if\s*\(\s*rc\s*==\s*1\s*\)\s*\{\s*return\s*;\s*\}", body)
    assert "++target_refusals_unmatched_;" in body
    assert code.count("aether_report_target_refused_class(") == 1, "one call site"
    assert code.count("aether_report_target_refused(") == 0, "the legacy LOCAL-only call is retired"


def test_refusal_class_is_decoded_from_the_message_orientation_by_the_pinned_helper():
    code = _code()
    assert '#include "aether_ros_bridge/refusal_class.hpp"' in code
    body = _function(code, "on_target_refused")
    decl = re.search(
        r"const\s+uint32_t\s+refusal_class\s*=\s*aether_refusal::refusal_class\(\s*msg\.pose\.orientation\s*\)\s*;",
        body,
    )
    assert decl, "the class is the helper's decode of msg.pose.orientation"
    call = _statement(body, r"rc\s*=\s*aether_report_target_refused_class\(")
    assert re.search(r",\s*refusal_class\s*\)\s*;\s*$", call), call
    assert "AETHER_REFUSAL_FINAL," not in call and "AETHER_REFUSAL_TRANSIENT," not in call
    assert body.index("aether_refusal::refusal_class(") < body.index("aether_report_target_refused_class(")
    cloud = _function(code, "on_cloud")
    assert re.search(
        r"timing\.target_refusals_unmatched\s*=\s*target_refusals_unmatched_\s*;", cloud
    )


def test_heading_gate_floor_is_installed_after_the_corridor_and_before_any_subscription():
    code = _code()
    assert re.search(
        r'declare_parameter<double>\(\s*"heading_gate_floor_deg"\s*,\s*60\.0\s*\)', code
    )
    init = code.index("aether_planner_init(")
    corridor = code.index("aether_planner_set_corridor(")
    gate = code.index("aether_planner_set_heading_gate(heading_gate_floor_deg)")
    first_sub = code.index("create_subscription<")
    assert init < corridor < gate < first_sub
    after = code[gate:first_sub]
    assert re.search(r"if\s*\(\s*rc\s*!=\s*0\s*\)", after)
    assert "RCLCPP_FATAL" in after and "throw std::runtime_error" in after


def test_pilot_max_accel_is_installed_after_the_heading_gate_and_before_any_subscription():
    code = _code()
    assert re.search(r'declare_parameter<double>\(\s*"pilot_max_accel"\s*,\s*2\.0\s*\)', code)
    gate = code.index("aether_planner_set_heading_gate(heading_gate_floor_deg)")
    accel = code.index("aether_planner_set_pilot_max_accel(pilot_max_accel)")
    first_sub = code.index("create_subscription<")
    assert gate < accel < first_sub
    after = code[accel:first_sub]
    assert re.search(r"if\s*\(\s*rc\s*!=\s*0\s*\)", after)
    assert "RCLCPP_FATAL" in after and "throw std::runtime_error" in after
    assert code.count("aether_planner_set_pilot_max_accel(") == 1


def test_on_cloud_drains_pending_refusals_before_the_planning_call():
    """rclcpp runs the cloud callback first, so on_cloud drains refusals before planning."""
    code = _code()
    cloud = _function(code, "on_cloud")
    assert cloud.count("drain_target_refusals();") == 1
    drain_at = cloud.index("drain_target_refusals();")
    plan_at = cloud.index("aether_plan_next_target(")
    assert drain_at < plan_at
    last_return_before_plan = cloud.rfind("return;", 0, plan_at)
    assert last_return_before_plan < drain_at
    between = cloud[drain_at:plan_at]
    assert "aether_" not in between.replace("aether_plan_next_target", "")
    drain = _function(code, "drain_target_refusals")
    assert re.search(r"while\s*\(\s*refusal_sub_->take\(\s*msg\s*,\s*info\s*\)\s*\)", drain)
    assert "on_target_refused(msg)" in drain
    assert "aether_report_target_refused(" not in drain, "one FFI call site"
    assert code.count("drain_target_refusals();") == 1, "one call site"
