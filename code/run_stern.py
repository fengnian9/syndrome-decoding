"""Run bounded searches and save independently verified solutions and timings."""
import argparse
from pathlib import Path
import subprocess
import sys

import sd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", nargs="+", type=int)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--seconds", type=int, default=100)
    parser.add_argument("--extend-window", action="store_true", help="GPU: add window basis columns to the pair lists")
    parser.add_argument("--shuffle-basis", action="store_true", help="GPU: periodically choose a fresh basis")
    parser.add_argument("--solver", type=Path, default=Path(__file__).with_name("stern.exe"))
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    results = base / "search_results"
    results.mkdir(exist_ok=True)
    for n in args.sizes:
        if n < 10 or n > 510 or n % 10:
            parser.error("course sizes must be multiples of 10 from 10 to 510")
        name = f"SD_{n}_0"
        path = base / "instances" / name
        if not path.exists():
            path = results / name
            if not path.exists():
                sd.save(path, sd.gen(n, n // 2, sd.target_weight(n, n // 2), 0))
        inst = sd.load(path)
        solution = results / (name + ".sol")
        if solution.exists() and sd.verify(inst, sd.parse(solution.read_text()))[0]:
            print(f"{n}: previously verified", flush=True)
            continue
        command = [str(args.solver.resolve())]
        if args.solver.suffix == ".py":
            command = [sys.executable, "-B", *command]
        command.extend([str(path), str(args.seed), str(args.threads), str(args.seconds)])
        if args.extend_window:
            if args.solver.suffix != ".py":
                parser.error("--extend-window requires the GPU solver")
            command.append("--extend-window")
        if args.shuffle_basis:
            if args.solver.suffix != ".py":
                parser.error("--shuffle-basis requires the GPU solver")
            command.append("--shuffle-basis")
        run = subprocess.run(command, capture_output=True,
                             text=True, timeout=args.seconds + 30)
        print(n, run.stderr.strip(), flush=True)
        if run.returncode == 1 and "rounds=" in run.stderr and "Traceback" not in run.stderr:
            (results / f"{name}.attempt-{args.seed}.log").write_text(run.stderr)
            continue
        run.check_returncode()
        bits = run.stdout.strip()
        e = sd.parse(bits)
        if len(bits) != n or set(bits) - set("01") or not sd.verify(inst, e)[0]:
            raise ValueError(f"Invalid solver output for {name}")
        solution.write_text(sd.fmt(e, n) + "\n")
        (results / (name + ".log")).write_text(run.stderr)


if __name__ == "__main__":
    main()
