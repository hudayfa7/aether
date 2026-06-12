# SPDX-License-Identifier: Apache-2.0
import pytest

rclpy = pytest.importorskip("rclpy", reason="EX6 Feature G needs rclpy")

PROBE_DEFAULT = 0.0
PROBE_VALUE = 42.5

DOUBLESTAR_YAML = """\
/**:
  ros__parameters:
    ex6_probe_param: 42.5
"""

BARE_KEY_YAML = """\
aether_exploration:
  ros__parameters:
    ex6_probe_param: 42.5
"""


def _declared_probe_value(yaml_text, tmp_path, monkeypatch, namespace):
    monkeypatch.setenv("ROS_DOMAIN_ID", "87")
    params_file = tmp_path / "ex6_probe_params.yaml"
    params_file.write_text(yaml_text)
    context = rclpy.Context()
    rclpy.init(context=context, args=None)
    node = None
    try:
        node = rclpy.create_node(
            "aether_exploration",
            namespace=namespace,
            context=context,
            cli_args=["--ros-args", "--params-file", str(params_file)],
            use_global_arguments=False,
            enable_rosout=False,
            start_parameter_services=False,
        )
        return node.declare_parameter("ex6_probe_param", PROBE_DEFAULT).value
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown(context=context)


def test_namespaced_node_receives_doublestar_yaml_param(tmp_path, monkeypatch):
    value = _declared_probe_value(
        DOUBLESTAR_YAML, tmp_path, monkeypatch, namespace="drone_1"
    )
    assert value == PROBE_VALUE


def test_namespaced_node_ignores_bare_key_yaml_param(tmp_path, monkeypatch):
    value = _declared_probe_value(
        BARE_KEY_YAML, tmp_path, monkeypatch, namespace="drone_1"
    )
    assert value == PROBE_DEFAULT


def test_root_node_receives_bare_key_yaml_param(tmp_path, monkeypatch):
    value = _declared_probe_value(
        BARE_KEY_YAML, tmp_path, monkeypatch, namespace=None
    )
    assert value == PROBE_VALUE
