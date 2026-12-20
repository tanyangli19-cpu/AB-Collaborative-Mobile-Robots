"""Motor-free test harness with fake B HTTP client. NEVER accesses hardware."""
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

MODULE = Path(__file__).parent/'tasks'/'ab_preposition_v2.py'
cmds=[]
control=types.ModuleType('control')
control.__path__=[]
robot_b_client=types.ModuleType('control.robot_b_client')
robot_b_client.status=lambda: 'MAGNET=OFF\nLIFT_ANGLE=90\nLIFT_TARGET=90\nLIFT=STOP'
robot_b_client.drive=lambda left,right: cmds.append(('drive',left,right)) or True
robot_b_client.stop=lambda: cmds.append(('stop',)) or True
planner=types.ModuleType('control.push_planner')
planner.w_zone=lambda w,h:(643,388,48)
control.robot_b_client=robot_b_client
sys.modules['control']=control
sys.modules['control.robot_b_client']=robot_b_client
sys.modules['control.push_planner']=planner
spec=importlib.util.spec_from_file_location('ab_preposition_test',MODULE)
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

with tempfile.TemporaryDirectory() as temp:
    root=Path(temp)
    (root/'data').mkdir()
    (root/'data'/'robot_b_geometry.json').write_text(json.dumps({'aruco_id':2,'marker_forward_offset_px':0,'marker_right_offset_px':0}))
    cfg=json.loads((MODULE.parent.parent/'data'/'b_preposition_v2.json').read_text())
    cfg['b_wait_point_px']=[900,400]
    cfg_file=root/'data'/'b_preposition_v2.json'
    cfg_file.write_text(json.dumps(cfg))
    events=[]
    log=lambda name,**kw: events.append((name,kw))
    ab={0:{'x':300,'y':350,'angle':0},2:{'x':1000,'y':400,'angle':180}}

    # Preview should never send HTTP wheel commands.
    cmds.clear()
    pre=mod.BPreposition(root,cfg_file,log,live=False)
    pre.step(ab)
    pre.stop('A COMPLETE')
    assert not cmds
    assert pre.state=='PREVIEW_FINISHED'
    assert any(e[0]=='B_PREPOSITION_PREVIEW' for e in events)

    # Real-mode simulation uses bounded pulse + STOP.
    cmds.clear()
    events.clear()
    pre=mod.BPreposition(root,cfg_file,log,live=True)
    pre.step(ab)
    assert pre.state=='RUNNING'
    assert ('drive',90,90) in cmds
    assert cmds[-1]==('stop',)
    pre.last_command_at -= 2
    ab[2]={'x':900,'y':400,'angle':180}
    for i in range(4):
        pre.step(ab)
    assert pre.state=='FINISHED'
    assert any(e[0]=='B_PREPOSITION_DONE' for e in events)

    # Path that passes inside protected W must abort without a drive.
    cmds.clear(); events.clear()
    pre=mod.BPreposition(root,cfg_file,log,live=True)
    pre.step({0:{'x':300,'y':350,'angle':0},2:{'x':710,'y':400,'angle':0}})
    assert pre.state=='FAULT'
    assert not any(x[0]=='drive' for x in cmds)
    assert any(e[0]=='B_PREPOSITION_FAULT' for e in events)

print('PASS: preview no motion, bounded live pulse, arrival, W corridor fail closed')
