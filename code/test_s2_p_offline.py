"""Motor-free tests for S2-P. Uses fake HTTP client and fake camera only."""
import importlib
import json
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

SRC = Path(__file__).resolve().parent / 'tasks'
COMMANDS = []

# All network calls are replaced before loading robot modules.
control = types.ModuleType('control')
control.__path__ = []
client = types.ModuleType('control.robot_b_client')
client.status = lambda: 'MAGNET=OFF\nLIFT_ANGLE=90\nLIFT_TARGET=90\nLIFT=STOP'
client.drive = lambda l, r: COMMANDS.append(('drive', l, r)) or True
client.stop = lambda: COMMANDS.append(('stop',)) or True
planner = types.ModuleType('control.push_planner')
planner.w_zone = lambda w, h: (643, 388, 48)
control.robot_b_client = client
sys.modules.update({'control': control, 'control.robot_b_client': client,
                    'control.push_planner': planner})

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root/'tasks').mkdir()
    (root/'data').mkdir()
    for f in SRC.glob('*.py'):
        shutil.copy(f, root/'tasks'/f.name)
    cfg = {
        'b_wait_point_px': [900, 400], 'w_path_margin_px': 125,
        'ab_path_clearance_px': 220, 'arrival_px': 30,
        'cooldown_s': 0.45, 'max_steps': 85, 'max_seconds': 65,
        'turn_pwm': 85, 'drive_pwm': 90,
        'turn_pulse_s': 0.025, 'drive_pulse_s': 0.04,
        'heading_tolerance_deg': 12, 'a_route_clearance_px': 145,
    }
    cfg_path = root/'data'/'b_preposition_v2.json'
    cfg_path.write_text(json.dumps(cfg))
    (root/'data'/'robot_b_geometry.json').write_text(json.dumps({
        'aruco_id': 2, 'marker_forward_offset_px': 0,
        'marker_right_offset_px': 0,
    }))
    tasks = types.ModuleType('tasks')
    tasks.__path__ = [str(root/'tasks')]
    original = types.ModuleType('tasks.ab_stage_runner')
    def write_event(path, name, **kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as f:
            f.write(json.dumps({'event': name, 't': time.monotonic(), **kwargs})+'\n')
    original.write_event = write_event
    tasks.ab_stage_runner = original
    sys.modules.update({'tasks': tasks, 'tasks.ab_stage_runner': original})
    pre = importlib.import_module('tasks.ab_preposition_v2')
    events = []
    log = lambda name, **kw: events.append((name, kw))
    robots = {0: {'x': 300, 'y': 350, 'angle': 0},
              2: {'x': 1000, 'y': 400, 'angle': 180}}

    # Legacy S2: one pulse followed by STOP, then PARTIAL on A exit.
    COMMANDS.clear()
    b = pre.BPreposition(root, cfg_path, log, live=True)
    b.step(robots)
    assert b.state == 'RUNNING'
    assert any(c[0] == 'drive' for c in COMMANDS)
    assert COMMANDS[-1] == ('stop',)
    b.stop('A STAGE FINISHED')
    assert b.state == 'INCOMPLETE'
    assert events[-1][0] == 'B_PREPOSITION_PARTIAL'

    # New S2-P: pause with verified STOP; resume with original budget/steps.
    COMMANDS.clear(); events.clear()
    b = pre.BPreposition(root, cfg_path, log, live=True)
    b.step(robots)
    original_start, old_steps = b.started, b.step_count
    b.pause('A VERIFIED RETREAT FINISHED')
    assert b.state == 'PAUSED'
    assert COMMANDS[-1] == ('stop',)
    assert events[-1][0] == 'B_PREPOSITION_PAUSED'
    assert not any(e[0] == 'B_PREPOSITION_PARTIAL' for e in events)
    resumed = pre.BPreposition(root, cfg_path, log, live=True)
    resumed.resume(original_start_t=original_start, completed_steps=old_steps)
    assert resumed.started == original_start and resumed.step_count == old_steps
    assert events[-1][0] == 'B_PREPOSITION_RESUMED'
    at_p = {0: robots[0], 2: {'x': 900, 'y': 400, 'angle': 180}}
    for _ in range(4):
        resumed.step(at_p)
    assert resumed.state == 'FINISHED'
    assert events[-1][0] == 'B_PREPOSITION_DONE'
    assert events[-1][1]['steps'] == old_steps

    # Fail-closed: time budget exhausted; no motor drive.
    COMMANDS.clear()
    expired = pre.BPreposition(root, cfg_path, log, live=True)
    try:
        expired.resume(original_start_t=time.monotonic()-100,
                       completed_steps=old_steps)
        raise AssertionError('expired resume must fail')
    except RuntimeError as e:
        assert 'budget exhausted' in str(e)
    assert not any(c[0] == 'drive' for c in COMMANDS)

    # Fail-closed: no STOP confirmation => PAUSED must not be recorded.
    COMMANDS.clear(); events.clear()
    b = pre.BPreposition(root, cfg_path, log, live=True)
    b.start()
    client.stop = lambda: False
    try:
        b.pause('A FINISHED')
        raise AssertionError('STOP failure must abort')
    except RuntimeError:
        pass
    assert b.state == 'FAULT'
    assert events[-1][0] == 'B_PREPOSITION_FAULT'
    client.stop = lambda: COMMANDS.append(('stop',)) or True

    # Test the new P process using a fake 1280x720 camera and ArUco detector.
    cv2 = types.ModuleType('cv2')
    cv2.WINDOW_NORMAL = 0
    cv2.FONT_HERSHEY_SIMPLEX = 0
    cv2.namedWindow = lambda *a: None
    cv2.destroyWindow = lambda *a: None
    cv2.circle = lambda *a: None
    cv2.putText = lambda *a: None
    cv2.imshow = lambda *a: None
    cv2.waitKey = lambda *a: -1
    sys.modules['cv2'] = cv2
    config = types.ModuleType('config')
    config.CAMERA_ID = 1
    config.FRAME_WIDTH = 1280
    config.FRAME_HEIGHT = 720
    config.CAMERA_FPS = 30
    config.ROBOT_NAMES = {0:'A', 2:'B'}
    sys.modules['config'] = config
    vision = types.ModuleType('vision'); vision.__path__=[]
    camera_mod = types.ModuleType('vision.camera')
    detector_mod = types.ModuleType('vision.aruco_detector')
    class Frame:
        shape = (720, 1280, 3)
        def copy(self): return self
    class Camera:
        def read(self): return True, Frame()
        def release(self): pass
    camera_mod.open_camera = lambda *a: Camera()
    class Detector:
        def __init__(self, names): pass
        def detect(self, frame): return frame, at_p
    detector_mod.ArucoRobotDetector = Detector
    sys.modules.update({'vision': vision, 'vision.camera': camera_mod,
                        'vision.aruco_detector': detector_mod})
    stage = importlib.import_module('tasks.ab_stage_runner_v2')
    log_path = root/'events.jsonl'
    with log_path.open('w') as f:
        for e in [{'event':'B_PREPOSITION_START', 't':time.monotonic()-5, 'live':True, 'b_wait_point_px':[900,400], 'w':[643,388,48]},
                  {'event':'A_DONE','t':time.monotonic()-1},
                  {'event':'B_PREPOSITION_PAUSED','t':time.monotonic(), 'steps':8}]:
            f.write(json.dumps(e)+'\n')
    COMMANDS.clear()
    result = stage.run_finish_p(log_path, cfg_path, 20.0)
    assert result == 0
    names = [json.loads(line)['event'] for line in log_path.read_text().splitlines()]
    assert names.count('B_PREPOSITION_START') == 1
    assert 'B_PREPOSITION_RESUMED' in names
    assert 'B_PREPOSITION_DONE' in names
    assert not any(c[0] == 'drive' for c in COMMANDS)  # Already at P.

    # Fail-closed: no verified A_DONE => no network commands.
    log_path.write_text(json.dumps({'event':'B_PREPOSITION_START',
                                    't':time.monotonic()-1,'live':True})+'\n')
    COMMANDS.clear()
    try:
        stage.run_finish_p(log_path, cfg_path, 20.0)
        raise AssertionError('missing A_DONE must fail')
    except RuntimeError as e:
        assert 'A verified retreat' in str(e)
    assert not COMMANDS

    # Coordinator must schedule A -> P -> handoff gate -> B, not B first.
    s1 = types.ModuleType('tasks.ab_sequential_v1')
    s1.FIELDS = ['trial_id', 'strategy', 'status', 'physical_success', 'notes']
    s1.DEFAULT_LOG_DIR = root/'data'/'ab_trials'
    s1.validate_sources = lambda: None
    s1.event = write_event
    s1.load_events = lambda p: [json.loads(line) for line in p.read_text().splitlines()]
    s1.first = lambda ev, name, phase=None: next((e for e in ev if e['event'] == name and
                   (phase is None or e.get('phase') == phase)), None)
    s1.summarize = lambda ev, row: None
    s1.delta = lambda later, earlier: round(later['t']-earlier['t'], 3) if later and earlier else ''
    calls = []
    def fake_gate(path, timeout, clearance, show_window=True):
        calls.append('GATE')
        write_event(path, 'HANDOFF_READY')
    s1.gate = fake_gate
    tasks.ab_sequential_v1 = s1
    sys.modules['tasks.ab_sequential_v1'] = s1
    (root/'data'/'robot_b_auto_v4_config.json').write_text(json.dumps({'a_robot_clearance_px':160}))
    coord = importlib.import_module('tasks.ab_anticipatory_v2')
    def fake_stage(which, path, cfg, live, trigger, **kw):
        calls.append(which)
        if which == 'A':
            write_event(path, 'B_PREPOSITION_START', live=True)
            write_event(path, 'A_DONE')
            write_event(path, 'B_PREPOSITION_PAUSED', steps=7)
        elif which == 'P':
            write_event(path, 'B_PREPOSITION_RESUMED', steps=7)
            write_event(path, 'B_PREPOSITION_DONE', steps=9)
        elif which == 'B':
            write_event(path, 'B_PHASE', phase='DONE')
        return 0
    coord.run_stage = fake_stage
    import builtins
    old_input, old_argv = builtins.input, sys.argv
    try:
        builtins.input = lambda prompt='': ''
        sys.argv = ['main.py', '--trial-id', 'S2P_OFFLINE',
                    '--enable-preposition', '--finish-to-p']
        assert coord.main() == 0
    finally:
        builtins.input, sys.argv = old_input, old_argv
    assert calls == ['A', 'P', 'GATE', 'B'], calls
    recorded = s1.load_events(s1.DEFAULT_LOG_DIR/'S2P_OFFLINE.jsonl')
    assert s1.first(recorded, 'TRIAL_CONTROLLER_DONE')

print('PASS: legacy S2; checked pause/resume; retained budgets; STOP fault; '
      'P finish camera ownership; no A_DONE fail-closed')
