"""Run the fixed-mesh ChebyKAN cases from the revised paper."""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def command(job, config, args, output):
    root = ROOT / 'solvers' / job['runner']
    argv = [sys.executable, '-u', str(root / job.get('entry', 'run_paper.py')), job['case'],
            '--device', args.device, '--seed', str(job['seed']), '--budget', str(args.budget),
            '--output', str(output)]
    if job['runner'] != 'interface':
        argv += ['--drive-penalty', 'on', '--drive-fraction', '0.9']
    elif config['drive_method'] != 'off' or not config['spline']:
        raise ValueError('The weak-band DEM case must use the local B-spline and disable the drive penalty.')
    if job.get('layers') and job.get('entry') != 'run_material_chart.py':
        argv += ['--layers', *map(str, job['layers'])]
    if args.check:
        argv.append('--check')
    if args.until_step is not None:
        argv += ['--until-step', str(args.until_step)]
    if args.resume and (output / 'run.json').is_file():
        argv.append('--resume')
    return argv


def main():
    jobs = read_json(ROOT / 'cases.json')
    groups = sorted({g for job in jobs.values() for g in job['groups']})
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('case', nargs='?', choices=jobs, metavar='CASE')
    selection.add_argument('--group', choices=groups, help='Run the selected group in sequence')
    selection.add_argument('--list', action='store_true', help='List case IDs and their groups')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--budget', type=float, default=36000, help='Time budget per case in seconds')
    parser.add_argument('--results-root', type=Path, default=ROOT / 'results')
    parser.add_argument('--output', type=Path, help='Override the output directory for a single case')
    parser.add_argument('--resume', action='store_true', help='Continue an existing case and skip completed cases in groups')
    parser.add_argument('--until-step', type=int, help='Pause a single case after this prescribed increment')
    parser.add_argument('--check', action='store_true', help='Check the mesh and the initial energy gradient without a load sweep')
    parser.add_argument('--dry-run', action='store_true', help='Print commands and settings without importing PyTorch')
    args = parser.parse_args()
    if args.list:
        for name, job in jobs.items():
            print(f'{name:<32} {", ".join(job["groups"]):<26} {job["description"]}')
        return 0
    if (args.output is not None or args.until_step is not None) and not args.case:
        parser.error('--output and --until-step require a single case')
    if args.check and (args.resume or args.until_step is not None):
        parser.error('--check cannot be combined with --resume or --until-step')
    if not math.isfinite(args.budget) or args.budget <= 0:
        parser.error('--budget must be positive and finite')

    selected = [args.case] if args.case else [k for k, j in jobs.items() if args.group in j['groups']]
    env = os.environ.copy()
    for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        env.setdefault(variable, '4')
    env.setdefault('MPLBACKEND', 'Agg')
    env['PYTHONUTF8'] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    for name in selected:
        job = jobs[name]
        root = ROOT / 'solvers' / job['runner']
        config = read_json(root / 'paper_cases.json')['cases'][job['case']]
        mesh = (root / config['mesh']).resolve()
        if not mesh.is_file():
            parser.error(f'{name}: mesh missing: {mesh}')
        if args.until_step is not None and not 1 <= args.until_step <= len(config['load_mm']):
            parser.error(f'{name}: --until-step must be between 1 and {len(config["load_mm"])}')
        output = (args.output or args.results_root / name).resolve()
        if args.resume and args.case and not (output / 'run.json').is_file() and not args.dry_run:
            parser.error(f'{name}: run.json is missing in {output}')

        drive = 'off, local B-spline on' if job['runner'] == 'interface' else 'on, dynamic target × 0.9'
        print(f'{name} | {mesh.relative_to(ROOT)} | drive {drive} | output {output}', flush=True)
        argv = command(job, config, args, output)
        if args.dry_run:
            print(shlex.join(argv), flush=True)
            continue
        if args.group and args.resume and (output / 'damage_final.png').is_file():
            print('Completed, skipping.', flush=True)
            continue
        result = subprocess.run(argv, cwd=root, env=env, check=False)
        if result.returncode:
            return result.returncode
        if not args.check and args.until_step is None and not (output / 'damage_final.png').is_file():
            print(f'{name}: run stopped before completion. Check the log and continue with --resume.', file=sys.stderr)
            return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
