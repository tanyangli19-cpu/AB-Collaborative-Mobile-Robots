"""Offline-only test for S2 W guard; no camera, Wi-Fi, or motor commands.
Run from project root: python test_s2_w_guard_offline.py
"""
import importlib
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

adapter = importlib.import_module('tasks.ab_stage_runner_v2')

class FakePrep:
    def __init__(self, *args, **kwargs):
        self.state = 'IDLE'
    def step(self, robots):
        pass
    def stop(self, reason, error=False):
        if error:
            self.state = 'FAULT'


def scenario(center, box, expected_pulse, expected_hold):
    observations = []
    stop_reasons = []
    base = SimpleNamespace(PUSH_PULSE_SEC=0.10, stop=lambda: True)

    class Guard:
        direction = (1.0, 0.0)
        origin = (300, 388)
        def evaluate(self, mask, robot, geometry, push_steps):
            return 'WAIT', 'outside=123 inside_gain=0 body_to_W=120.0px stable=0/3'

    class Runner:
        def __init__(self):
            self.zone = (643, 388, 55)
            self.merge_guard = Guard()
            self.controller = SimpleNamespace(
                mode='PUSH',
                task=SimpleNamespace(state='PUSH_READY', push_steps=3,
                                     tracked_red=center, locked_block=None),
                hold=self.hold,
            )
            self.anchor = center
            self.lock_active = True
        def hold(self, reason):
            stop_reasons.append(reason)
            self.controller.mode = 'HOLD'
        def tick(self, groups, robot, mask, width, height):
            observations.append(base.PUSH_PULSE_SEC)
            self.merge_guard.evaluate(mask, robot, None, self.controller.task.push_steps)

    class Mission:
        def tick(self, runner, retreat, groups, robot, robots, width, height, mask):
            pass

    fake_a = SimpleNamespace(
        AutonomousMission=Mission,
        MultiGroupRunner=Runner,
        PushLaneCompletion=Guard,
        base=base,
        shortest_match=lambda groups, anchor: (groups[0], 'MATCH'),
        block_inside_circle=lambda group, zone: (
            math.dist((group['box'][0]+group['box'][2]/2,
                       group['box'][1]+group['box'][3]/2), zone[:2])
            + math.hypot(group['box'][2], group['box'][3])/2 < zone[2]
        ),
    )

    def fake_run_a(path):
        runner = Runner()
        group = {'center': center, 'box': box}
        runner.tick([group], object(), object(), 1280, 720)
        return 0

    real_import_module = importlib.import_module
    def fake_import(name, package=None):
        if name == 'tasks.auto_push_circle_stage3129':
            return fake_a
        return real_import_module(name, package)

    with patch.object(adapter.importlib, 'import_module', side_effect=fake_import), \
         patch.object(adapter.original, 'run_a', side_effect=fake_run_a), \
         patch.object(adapter.original, 'write_event'), \
         patch.object(adapter, 'BPreposition', FakePrep):
        result = adapter.run_a(Path('/tmp/offline_events.jsonl'),
                               Path('/tmp/offline_config.json'), False, 'A_PUSH_START')

    assert result == 0
    assert base.PUSH_PULSE_SEC == 0.10, 'Pulse constant not restored'
    assert observations == expected_pulse, (observations, expected_pulse)
    assert bool(stop_reasons) == expected_hold, stop_reasons
    assert fake_a.MultiGroupRunner.tick is Runner.tick, 'Runner patch not restored'
    assert fake_a.AutonomousMission.tick is Mission.tick, 'Mission patch not restored'
    assert fake_a.PushLaneCompletion.evaluate is Guard.evaluate, 'Evaluator patch not restored'


if __name__ == '__main__':
    scenario((350, 388), (340, 378, 20, 20), [0.10], False)  # far: original pulse
    scenario((700, 388), (690, 378, 20, 20), [], True)       # passed W, outside: HOLD
    scenario((663, 388), (653, 378, 20, 20), [0.06], False)  # near, inside: slow
    print('PASS: S2 W guard offline (far, near, overshoot HOLD, patch restoration)')
