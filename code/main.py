"""One entry point for tested S1 and experimental S2 AB cooperation.

S1 is the original, unmodified, successful sequential controller.
S2 uses A's already-available shared ArUco observations to pre-position B.
"""
import argparse
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description='A+B Robot Main', add_help=False)
    parser.add_argument('--strategy', choices=['S1','S2'], default='S1')
    args, rest = parser.parse_known_args()
    module = ('tasks.ab_sequential_v1' if args.strategy == 'S1'
              else 'tasks.ab_anticipatory_v2')
    print('[MAIN] Strategy:', args.strategy, '| module:', module, flush=True)
    sys.argv = [module] + rest
    runpy.run_module(module, run_name='__main__', alter_sys=True)


if __name__ == '__main__':
    main()
