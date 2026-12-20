"""Supervised exhibition overlap. A's original camera remains the only owner.
Short A/B pulses are interleaved, not simultaneous motor commands.
"""
from pathlib import Path
import time
from tasks.ab_exhibition_preposition import ExhibitionPreposition, chassis_xy, dist
from tasks.ab_stage_runner import write_event
from tasks.ab_return_home import stop_both

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'data' / 'b_exhibition_preposition.json'


class VisionGate:
    """Fail closed; recover only from consecutive fresh, safe observations."""
    def __init__(self, stop, event, clock=time.monotonic):
        self.stop, self.event, self.clock = stop, event, clock
        self.since = None
        self.stable = 0
        self.blocked = False

    def observe(self, visible, safe):
        now = self.clock()
        if visible and not safe:
            self.blocked = True
            self.stop()
            raise RuntimeError('PARALLEL: A/B chassis too close; both STOP')
        if not visible:
            self.blocked = True
            self.stable = 0
            if self.since is None:
                self.since = now
                self.stop()
                self.event('PARALLEL_VISION_LOST')
                print('PARALLEL VISION LOST | BOTH STOP | WAIT UP TO 5s', flush=True)
        if self.since is not None:
            self.blocked = True
            if now - self.since > 5.0:
                self.stop()
                raise RuntimeError('PARALLEL: A/B vision recovery timeout; both STOP')
            if visible:
                self.stable += 1
                if self.stable >= 3:
                    self.since = None
                    self.stable = 0
                    self.event('PARALLEL_VISION_RECOVERED')
                    print('PARALLEL VISION RECOVERED | 3 SAFE FRAMES | NEXT LIVE FRAME', flush=True)
            return False  # never move on the third confirmation frame
        self.blocked = False
        return True

def run_a(path, cancel_check):
    from tasks import auto_push_circle_stage3129 as a
    from tasks import ab_stage_runner as runner
    prep = ExhibitionPreposition(ROOT, CONFIG,
        lambda name, **kw: write_event(path, name, **kw),
        live=True, start_trigger='A_PUSH_START')
    original_tick = a.AutonomousMission.tick
    original_adapt = a.adapt_home_markers
    original_runner_tick = a.MultiGroupRunner.tick
    original_retreat_tick = a.VisualRetreat.tick
    original_manual_pulse = a.ManualTakeover.pulse
    last = {'active': False}
    gate = VisionGate(stop_both, lambda name: write_event(path, name))
    def guard(markers):
        cancel_check()
        robots = original_adapt(markers)
        visible = 0 in robots and 2 in robots
        safe = False
        if visible:
            ax = chassis_xy(robots[0], prep.a_geometry)
            bx = chassis_xy(robots[2], prep.geometry)
            safe = dist(ax,bx) > prep.min_ab_clearance
        gate.observe(visible, safe)
        return robots
    def runner_tick(self, *args, **kwargs):
        if not gate.blocked:
            return original_runner_tick(self, *args, **kwargs)
    def retreat_tick(self, *args, **kwargs):
        # Preserve SETTLE and previous_position: verify the existing pulse
        # on recovery rather than incrementing/reissuing it.
        if not gate.blocked:
            return original_retreat_tick(self, *args, **kwargs)
    def manual_pulse(self, *args, **kwargs):
        if not gate.blocked:
            return original_manual_pulse(self, *args, **kwargs)
    def tick(self, group_runner, retreat, groups, robot, robots, width, height, mask):
        cancel_check()
        if gate.blocked:
            if self.state == 'SCAN':
                self.stable = 0
                self.empty_observations = 0
                self.last_centers = None
            return
        original_tick(self, group_runner, retreat, groups, robot, robots, width, height, mask)
        if self.state == 'HOLD' or group_runner.controller.mode in ('HOLD','FAULT') or retreat.state in ('HOLD','FAULT'):
            raise RuntimeError('PARALLEL: A controller stopped')
        if self.state not in ('WORK','RETREAT'):
            return
        if group_runner.controller.mode == 'PUSH':
            last['active'] = True
        if (last['active'] and self.state == 'WORK'
                and getattr(group_runner.controller.task, 'rotation_escape_pending', None) is None):
            cancel_check()
            prep.step(robots)
            if prep.state == 'FAULT':
                raise RuntimeError('PARALLEL: B preposition fault')
        # During retreat B stays stopped; no new B movement on retreat path.
    a.adapt_home_markers = guard
    a.AutonomousMission.tick = tick
    a.MultiGroupRunner.tick = runner_tick
    a.VisualRetreat.tick = retreat_tick
    a.ManualTakeover.pulse = manual_pulse
    code = 2
    try:
        prep.verify_safe_start()
        write_event(path,'PARALLEL_CONFIG',wait_point=list(prep.point),min_ab_clearance=prep.min_ab_clearance)
        code = runner.run_a(path)
    finally:
        a.adapt_home_markers = original_adapt
        a.AutonomousMission.tick = original_tick
        a.MultiGroupRunner.tick = original_runner_tick
        a.VisualRetreat.tick = original_retreat_tick
        a.ManualTakeover.pulse = original_manual_pulse
        try:
            prep.stop('A STAGE FINISHED' if code == 0 else 'A STAGE ABORTED',
                      error=(code != 0 and prep.state == 'RUNNING'))
        finally:
            stop_both()
    if code != 0 or prep.state == 'FAULT':
        return 2
    if prep.step_count == 0:
        write_event(path,'PARALLEL_NO_B_MOTION',reason='No safe advance before A retreat')
    return 0
