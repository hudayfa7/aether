# SPDX-License-Identifier: Apache-2.0
from aether_scenario_gen.generator import generate


def test_generate_writes_file_does_not_crash(tmp_path):
    out = tmp_path / "nested" / "seed_42.sdf"
    returned = generate(seed=42, output=str(out))
    assert returned == str(out)
    assert out.exists()
    assert out.stat().st_size > 0
