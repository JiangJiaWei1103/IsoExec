"""Small external read-only GPU/CPU observer; writes only its explicit JSONL output."""
import argparse
import json
import pathlib
import subprocess
import time

FIELDS = ('index,uuid,utilization.gpu,utilization.memory,power.draw,clocks.sm,'
          'clocks.mem,temperature.gpu,pstate,clocks_event_reasons.active')


def sample():
    row = {'unix': time.time(), 'loadavg': pathlib.Path('/proc/loadavg').read_text().strip()}
    row['cpu'] = pathlib.Path('/proc/stat').read_text().splitlines()[0]
    row['memory'] = [line for line in pathlib.Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith(('MemAvailable:', 'MemFree:', 'SwapFree:'))]
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=' + FIELDS,
                                 '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=5, check=False)
        row['gpu_fields'] = FIELDS.split(',')
        row['gpus'] = [line.split(', ') for line in result.stdout.splitlines()]
        row['gpu_query_returncode'] = result.returncode
        if result.returncode:
            row['gpu_query_error'] = result.stderr[-500:]
    except (OSError, subprocess.TimeoutExpired) as error:
        row['gpu_query_error'] = type(error).__name__
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--interval', type=float, default=10)
    parser.add_argument('--max-seconds', type=float, default=7200)
    args = parser.parse_args()
    if args.interval < 5 or args.max_seconds <= 0:
        parser.error('interval must be at least5 seconds and lifetime positive')
    workspace = pathlib.Path('/home/ray/default').resolve()
    if args.out.resolve().is_relative_to(workspace) or args.out.resolve().is_relative_to(args.run_dir.resolve()):
        parser.error('telemetry output must be external and separate from run output')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with args.out.open('x') as stream:
        while True:
            row = sample()
            terminal = args.run_dir / 'exit.json'
            if terminal.exists():
                try:
                    row['terminal'] = json.loads(terminal.read_text())
                except (OSError, ValueError):
                    row['terminal_read_incomplete'] = True
            row['elapsed_seconds'] = time.monotonic() - started
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            if 'terminal' in row or row['elapsed_seconds'] >= args.max_seconds:
                break
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
