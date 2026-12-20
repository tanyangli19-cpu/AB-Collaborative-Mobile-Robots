"""Reuse original S1 stage adapters; B must see A in the shared frame."""
import argparse
import importlib
from pathlib import Path
from tasks import ab_stage_runner as original


def run_b(path):
    b=importlib.import_module('test_b_full_auto_handoff_v4_4_drop_optimized')
    detect=b.detect_shared_markers
    def shared_with_a(raw, detector):
        frame, markers=detect(raw, detector)
        if 0 not in markers:
            # B's existing live-geometry loss guard stops and recovers. Never
            # substitute a previous frame or allow blind B navigation in AB.
            markers.pop(2,None)
        return frame,markers
    b.detect_shared_markers=shared_with_a
    try:return original.run_b(path)
    finally:b.detect_shared_markers=detect


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('A','B'));p.add_argument('--events',required=True,type=Path);a=p.parse_args()
    return original.run_a(a.events) if a.stage=='A' else run_b(a.events)

if __name__=='__main__':raise SystemExit(main())
