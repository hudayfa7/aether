# SPDX-License-Identifier: Apache-2.0
"""Source checks that odom is spun on its own executor thread, apart from the planner."""
import os
import re

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_NODE_SRC = os.path.join(_PKG_ROOT, "src", "exploration_node.cpp")


def _strip_comments(text):
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        two = text[i:i + 2]
        if c in ('"', "'"):
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif two == "//":
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" ")
            i = j
        elif two == "/*":
            j = text.find("*/", i + 2)
            assert j >= 0, "unterminated block comment"
            out.append(" ")
            i = j + 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _code():
    with open(_NODE_SRC, encoding="utf-8") as fh:
        return _strip_comments(fh.read())


def _statement(code, start_pattern):
    m = re.search(start_pattern, code)
    assert m, f"pattern not found: {start_pattern}"
    open_at = code.index("(", m.start())
    depth = 0
    for j in range(open_at, len(code)):
        if code[j] == "(":
            depth += 1
        elif code[j] == ")":
            depth -= 1
            if depth == 0:
                end = code.index(";", j)
                return code[m.start():end + 1]
    raise AssertionError(f"unbalanced parentheses after: {start_pattern}")


def test_odom_callback_group_is_mutually_exclusive_and_not_auto_added():
    code = _code()
    groups = re.findall(
        r"create_callback_group\(\s*rclcpp::CallbackGroupType::(\w+)\s*,\s*(\w+)\s*\)",
        code,
    )
    assert groups == [("MutuallyExclusive", "false")], groups


def test_odom_subscription_binds_the_group_and_cloud_stays_in_default_group():
    code = _code()
    assert re.search(r"\.callback_group\s*=\s*odom_group_\s*;", code)

    odom = _statement(code, r"odom_sub_\s*=\s*create_subscription<nav_msgs::msg::Odometry>\(")
    assert '"odom"' in odom
    assert "aether_qos::odom_qos()" in odom
    assert "odom_opts" in odom, "odom subscription must pass the SubscriptionOptions"
    assert "push_odom_sample(" in odom

    cloud = _statement(code, r"cloud_sub_\s*=\s*create_subscription<sensor_msgs::msg::PointCloud2>\(")
    assert '"cloud"' in cloud
    assert "aether_qos::cloud_qos()" in cloud
    assert "odom_opts" not in cloud and "callback_group" not in cloud, (
        "the cloud subscription must stay in the node's default group (the planner thread)"
    )
    assert "on_cloud(" in cloud


def test_main_spins_odom_group_on_a_dedicated_executor_thread():
    code = _code()
    main = code[code.index("int main("):]
    assert "rclcpp::spin(node)" not in main, "single-executor spin is the starvation defect"
    assert len(re.findall(r"rclcpp::executors::SingleThreadedExecutor\s+\w+", main)) == 2
    assert re.search(r"\w+\.add_node\(\s*node\s*\)", main)
    assert re.search(
        r"\w+\.add_callback_group\(\s*node->odom_callback_group\(\)\s*,\s*node->get_node_base_interface\(\)",
        main,
    )
    assert "std::thread" in main
    assert ".join()" in main
    assert re.search(r"planner_executor\.spin\(\)\s*;", main)


def test_ring_capacity_and_log_tokens_are_the_program_values():
    code = _code()
    assert re.search(r"OdomRing\s+odom_ring_\s*\{\s*ODOM_RING_CAPACITY\s*\}", code)
    assert "odom_ring_stamps_" not in code and "odom_ring_flat_" not in code
    with open(_NODE_SRC, encoding="utf-8") as fh:
        raw = fh.read()
    literals = re.findall(r'"((?:[^"\\]|\\.)*)"', raw)
    joined = "\n".join(literals)
    assert "cloud stale dropped" in joined
    assert "odom pairing stale" in joined
    assert "TF transform" in joined
    assert "Waiting for first odometry message" in joined
