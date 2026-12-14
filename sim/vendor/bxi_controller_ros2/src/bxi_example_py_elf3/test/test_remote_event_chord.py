"""遥控器组合键（require_held + debounce_cycles）适配层回归测试。

不依赖 pytest：直接 `PYTHONPATH=. python test/test_remote_event_chord.py`。
"""

import sys
from types import ModuleType, SimpleNamespace

# 本机没有 ROS2；mod_loader 只在模块顶层用 ament_index_python 解析安装路径。
if "ament_index_python" not in sys.modules:
    try:
        import ament_index_python  # noqa: F401
    except ImportError:
        _stub = ModuleType("ament_index_python")
        _pkg = ModuleType("ament_index_python.packages")
        _pkg.PackageNotFoundError = RuntimeError
        _pkg.get_package_prefix = lambda _name: ""
        sys.modules["ament_index_python"] = _stub
        sys.modules["ament_index_python.packages"] = _pkg

from bxi_example_py_elf3.framework.runtime.mod_loader import _validate_remote_inputs
from bxi_example_py_elf3.framework.runtime.state_machine import RemoteEventAdapter


def msg(**slots):
    return SimpleNamespace(**slots)


def expect_raises(pattern, fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        assert pattern in str(exc), (pattern, str(exc))
        return
    raise AssertionError(f"expected ValueError containing {pattern!r}")


def test_plain_events_keep_legacy_behaviour():
    adapter = RemoteEventAdapter(
        {"any_change": "btn_1", "match_value": {"slot": "btn_10", "value": 3}}
    )
    assert adapter.extract_events(msg(btn_1=0, btn_10=0), sync_only=True) == []
    assert adapter.extract_events(msg(btn_1=1, btn_10=3)) == [
        "any_change", "match_value"
    ]
    assert adapter.extract_events(msg(btn_1=1, btn_10=3)) == []
    # btn_1 的 any_change 是双向边沿；旧行为保持，松开同样会发一次事件。
    assert adapter.extract_events(msg(btn_1=0, btn_10=0)) == ["any_change"]
    assert adapter.extract_events(msg(btn_1=1, btn_10=3)) == [
        "any_change", "match_value"
    ]


def test_chord_requires_held_slot_and_debounce():
    adapter = RemoteEventAdapter(
        {
            "armcrawl_toggle": {
                "slot": "btn_10",
                "value": 9,
                "require_held": {"slot": "btn_1", "value": 1},
                "debounce_cycles": 3,
            }
        }
    )
    held = {"btn_1": 1, "btn_10": 0}

    # 前两周期 sync_only：只同步基线，不产事件，也不累计防抖。
    assert adapter.extract_events(msg(**held), sync_only=True) == []
    assert adapter.extract_events(msg(**held), sync_only=True) == []

    # 按住 TR 但还没到 3 个周期就按 x → 不触发。
    assert adapter.extract_events(msg(btn_1=1, btn_10=9)) == []
    # 松开 x 重新按；此时 held 已连续 3 个周期 → 触发一次。
    assert adapter.extract_events(msg(**held)) == []
    assert adapter.extract_events(msg(btn_1=1, btn_10=9)) == ["armcrawl_toggle"]
    assert adapter.extract_events(msg(btn_1=1, btn_10=9)) == []

    # TR 没按住时按 x → 不触发。
    assert adapter.extract_events(msg(btn_1=0, btn_10=0)) == []
    assert adapter.extract_events(msg(btn_1=0, btn_10=9)) == []

    # 重新按住 TR + 松开 x + 再按 x → 再次触发（进入/退出各用一次）。
    assert adapter.extract_events(msg(btn_1=1, btn_10=0)) == []
    assert adapter.extract_events(msg(btn_1=1, btn_10=0)) == []
    assert adapter.extract_events(msg(btn_1=1, btn_10=0)) == []
    assert adapter.extract_events(msg(btn_1=1, btn_10=9)) == ["armcrawl_toggle"]


def test_validate_remote_inputs_allows_chord_fields():
    events = {
        "armcrawl_toggle": {
            "slot": "btn_10",
            "value": 9,
            "require_held": {"slot": "btn_4", "value": 1},
            "debounce_cycles": 3,
        },
        "btn2_zero_torque": {"slot": "btn_2", "value": 1},
    }
    states = {
        "com.bxi.basic_actions/normal": {
            "transitions": {"on_event": {"armcrawl_toggle": {"to": "somewhere"}}}
        },
        "com.bxi.my_mod/crawl": {
            "transitions": {
                "on_event": {
                    "btn2_zero_torque": {"to": "com.bxi.basic_actions/zero_torque"}
                }
            }
        },
    }
    _validate_remote_inputs(states, events)


def test_validate_remote_inputs_rejects_held_pair_collision():
    events = {
        "armcrawl_toggle": {
            "slot": "btn_10",
            "value": 9,
            "require_held": {"slot": "btn_2", "value": 1},
        },
        "btn2_zero_torque": {"slot": "btn_2", "value": 1},
    }
    states = {
        "com.bxi.basic_actions/normal": {
            "transitions": {"on_event": {"armcrawl_toggle": {}}}
        },
        "com.bxi.my_mod/crawl": {
            "transitions": {
                "on_event": {
                    "btn2_zero_torque": {"to": "com.bxi.basic_actions/zero_torque"}
                }
            }
        },
    }
    expect_raises("remote input conflict", _validate_remote_inputs, states, events)


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"[OK] {_name}")
