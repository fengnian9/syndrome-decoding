"""Continue the GPU ladder on Windows. Create search_results/STOP to stop after a segment."""
import csv
import io
import msvcrt
from pathlib import Path
import subprocess
import sys
from datetime import datetime

import sd


BASE = Path(__file__).resolve().parent
OUT = BASE / "search_results"


def replace_file(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def record_solution(n, solution):
    inst = sd.load(OUT / solution.stem)
    bits = "".join(solution.read_text().split())
    if len(bits) != n or set(bits) - set("01") or not sd.verify(inst, sd.parse(bits))[0]:
        raise ValueError(f"Invalid solution for n={n}")
    csv_path = OUT / "verified.csv"
    with csv_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    if n > max(int(row["n"]) for row in rows):
        log = dict(kv.split("=", 1) for kv in solution.with_suffix(".log").read_text().split())
        rows.append(dict(zip(fields, (n, inst["w"], bits.count("1"), 1, "GPU",
                                      log["rounds"], log["seconds"]))))
        content = io.StringIO()
        writer = csv.DictWriter(content, fields)
        writer.writeheader()
        writer.writerows(rows)
        replace_file(csv_path, content.getvalue().encode())
    if n == max(int(row["n"]) for row in rows):
        replace_file(OUT / "solution.txt", solution.read_bytes())


def main():
    OUT.mkdir(exist_ok=True)
    with (OUT / "continue.lock").open("a+b") as lock, (OUT / "continuous.log").open("a", buffering=1) as log:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        seed = 271101
        for n in range(410, 511, 10):
            solution = OUT / f"SD_{n}_0.sol"
            while not solution.exists():
                if (OUT / "STOP").exists():
                    print("Stop requested", file=log)
                    return
                if (OUT / f"SD_{n}_0.attempt-{seed}.log").exists():
                    seed += 1
                    continue
                print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} n={n} seed={seed}", file=log)
                subprocess.run([sys.executable, "-B", str(BASE / "run_stern.py"), str(n),
                                "--solver", str(BASE / "stern_gpu.py"), "--extend-window",
                                "--shuffle-basis", "--threads", "512", "--seconds", "600",
                                "--seed", str(seed)], stdout=log, stderr=log, check=True)
                seed += 1
            record_solution(n, solution)
            print(f"n={n} ACCEPT", file=log)


if __name__ == "__main__":
    main()
