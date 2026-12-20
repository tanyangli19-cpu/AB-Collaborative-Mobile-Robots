"""Motor-free regression tests for S2-P W pulse hook and B path waiting.

Run from the extracted patch directory; uses only fake robot/network modules.
"""
import importlib
import json
import math
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'tasks'

# Fake control layer: no real network / hardware.
commands = []
control = types.ModuleType('control')
control.__path__ = []
client = types.ModuleType('control.robot_b_client')
client.status = lambda: 'MAGNET=OFF\nLIFT_ANGLE=90\nLIFT_TARGET=90\nLIFT=STOP'
client.drive = lambda l, r: commands.append(('drive', l, r)) or True
client.stop = lambda: commands.append(('stop',)) or True
planner = types.ModuleType('control.push_planner')
planner.w_zone = lambda w, h: (643, 388, 55)
control.robot_b_client = client
sys.modules.update({'control': control, 'control.robot_b_client': client,
                    'control.push_planner': planner})

tasks = types.ModuleType('tasks')
tasks.__path__ = [str(ROOT)]
original = types.ModuleType('tasks.ab_stage_runner')
events = []
original.write_event = lambda path, name, **kw: events.append((name, kw))
tasks.ab_stage_runner = original
sys.modules.update({'tasks': tasks, 'tasks.ab_stage_runner': original})

with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    (root/'data').mkdir()
    cfg = root/'data'/'b_preposition_v2.json'
    cfg.write_text(json.dumps({'b_wait_point_px':[830,369], 'arrival_px':30,
                               'w_path_margin_px':125, 'ab_path_clearance_px':220,
                               'a_route_clearance_px':145, 'max_seconds':65,
                               'max_steps':85}), encoding='utf-8')
    (root/'data'/'robot_b_geometry.json').write_text(json.dumps({
        'aruco_id':2, 'marker_forward_offset_px':0, 'marker_right_offset_px':0
    }), encoding='utf-8')

    pre = importlib.import_module('tasks.ab_preposition_v2')
    prep = pre.BPreposition(root, cfg, lambda name, **kw: events.append((name, kw)), live=True)
    # A near W occupies B->P corridor, but is still >220px from current B.
    a_near = {0:{'x':643,'y':388,'angle':0}, 2:{'x':950,'y':369,'angle':180}}
    commands.clear(); events.clear()
    prep.step(a_near)
    assert prep.state == 'RUNNING', prep.state
    assert not any(x[0]=='drive' for x in commands), commands
    assert any(x[0]=='stop' for x in commands)
    assert any(x[0]=='B_PREPOSITION_WAIT' for x in events), events
    # A has retreated far enough: the exact same B pose may now move.
    a_clear = {0:{'x':260,'y':250,'angle':0}, 2:a_near[2]}
    commands.clear()
    prep.step(a_clear)
    assert any(x[0]=='drive' for x in commands), commands
    assert commands[-1] == ('stop',), commands
    assert any(x[0]=='B_PREPOSITION_PATH_CLEAR' for x in events), events
    # Actual A/B proximity remains a fault, never a wait.
    prep2 = pre.BPreposition(root, cfg, lambda name, **kw: events.append((name, kw)), live=True)
    commands.clear()
    prep2.step({0:{'x':900,'y':369,'angle':0}, 2:a_near[2]})
    assert prep2.state == 'FAULT', prep2.state
    assert not any(x[0]=='drive' for x in commands)

    # Fake A controller: exercise the inherited start_push hook directly.
    a = types.ModuleType('tasks.auto_push_circle_stage3129')
    base = types.ModuleType('tasks.push_task')
    base.PUSH_PULSE_SEC = .10
    base.stop = lambda: True
    actual_pulses = []
    class PushTask:
        def __init__(self):
            self.state = 'PUSH_READY'
            self.heading = 20.8
            self.zone = (643,388,55)
            self.tracked_red = (500,340)
            self.locked_block = self.tracked_red
            self.push_steps = 2
            self.last_red_move = 74.6
        def start_push(self, robot, mask, w, h):
            actual_pulses.append((mask['center'], base.PUSH_PULSE_SEC))
        def hold(self, reason):
            self.state = 'PUSH_HOLD'
            self.reason = reason
    base.PushTask = PushTask
    base.track_red = lambda mask, anchor: (mask, 'OK')
    a.base = base
    a.shortest_match = lambda groups, anchor: (None, None)
    a.block_inside_circle = lambda block, zone: False
    class MultiGroupRunner:
        def tick(self, *args): pass
    class AutonomousMission:
        def tick(self, *args): pass
    class PushLaneCompletion:
        def evaluate(self, *args): return ('WAIT','fake')
    a.MultiGroupRunner = MultiGroupRunner
    a.AutonomousMission = AutonomousMission
    a.PushLaneCompletion = PushLaneCompletion
    sys.modules['tasks.auto_push_circle_stage3129'] = a
    tasks.auto_push_circle_stage3129 = a

    def fake_run_a(path):
        for x,y in [(422,304), (540,347), (600,368), (625,382), (660,395)]:
            task = PushTask()
            mask = {'center':(x,y), 'box':(x-8,y-8,16,16)}
            # The original one-group controller calls start_push immediately
            # after PUSH_VERIFY -> PUSH_READY in the same tick.
            base.PushTask.start_push(task, object(), mask, 1280, 720)
            if x > 643:
                assert task.state == 'PUSH_HOLD'
        return 0
    original.run_a = fake_run_a
    stage = importlib.import_module('tasks.ab_stage_runner_v2')
    # The stage's own ROOT points at this extracted patch directory; the
    # fake BPreposition uses our temp data directory instead.
    stage.BPreposition = lambda project_root, config_path, write_event, **kw: pre.BPreposition(root, cfg, write_event, **kw)
    before = base.PushTask.start_push
    code = stage.run_a(root/'events.jsonl', cfg, False, 'A_PUSH_START')
    assert code == 0
    assert base.PushTask.start_push is before, 'start_push hook not restored'
    assert len(actual_pulses) == 4, actual_pulses
    assert actual_pulses[0][1] == .10, actual_pulses
    assert actual_pulses[1][1] == .035, actual_pulses
    assert actual_pulses[2][1] == .025, actual_pulses
    assert actual_pulses[3][1] == .025, actual_pulses
    assert any(n=='A_W_OVERSHOOT_GUARD' for n,_ in events)
    assert len([n for n,_ in events if n=='A_W_PREPUSH']) == 4

print('PASS: B path occupied => STOP+WAIT; path clears => MOVE; close A/B => FAULT; W pulse hook => short pulses and overshoot HOLD')
