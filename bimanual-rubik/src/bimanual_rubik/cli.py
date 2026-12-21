"""Command line: `bimanual-rubik score` solves random scrambles with the hands and reports
how many were solved (optionally logging every command); `bimanual-rubik render` makes a
video of a logged solve; `bimanual-rubik export-web` writes logged solves for the web
gallery (web/); `bimanual-rubik train` trains command policies by imitation."""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

from . import training
from .runner import planned, score

POLICIES = Path(__file__).resolve().parent / "policies"
# the bundled policies: one for U and D turns, one for tips; a reseat is the scripted teacher's
DEFAULT_POLICY = (
    f"U={POLICIES}/turns/model.pt+D={POLICIES}/turns/model.pt+T={POLICIES}/tips/model.pt"
)


def score_main(args):
    scrambles, solutions = planned(args.length, args.count, args.seed)
    log = [] if args.log else None
    solved, _, made, recovered = score(
        ".", scrambles, solutions, args.policy, args.seed, args.recover, log, args.reseat
    )
    print(
        f"{args.length}-move scrambles, seed {args.seed}: solved {solved}/{args.count}; "
        f"commands planned {sum(map(len, solutions))}, made {int(made.sum())}; "
        f"recoveries {int(recovered.sum())}"
    )
    if args.log:
        record = {"checkpoint": args.policy, "length": args.length, "seed": args.seed,
                  "scrambles": scrambles,
                  "recover": args.recover, "reseat_deg": args.reseat, "solved": solved,
                  "planned": [len(s) for s in solutions], "log": log}
        Path(args.log).write_bytes(pickle.dumps(record))


def export_web(args):
    """The model, then up to `args.count` solved runs of the logs, then gallery.json."""
    from .env import StartBank, TurnEnv, load_teacher
    from .export import export_model, export_solve
    from .render import AZIMUTH, DISTANCE, ELEVATION

    out = Path(args.out)
    export_model(out)
    (out / "solves").mkdir(exist_ok=True)
    solves = []
    for path in args.logs:
        log = pickle.loads(Path(path).read_bytes())
        if "scrambles" not in log:  # (older logs: the same seed plans the same scrambles)
            log["scrambles"] = planned(log["length"], len(log["planned"]), log["seed"])[0]
        for run in sorted({r["run"] for r in log["log"]}):
            if len(solves) >= args.count:
                break
            records = [r for r in log["log"] if r["run"] == run]
            if records[-1]["end"] not in (None, "solved"):
                continue
            name = f"{log['length']}move_s{log['seed']}_r{run}"
            if export_solve(log, run, out / "solves" / name, every=args.every):
                solves.append({"name": name, "commands": len(records),
                               "reseats": sum(r["command"] == "R" for r in records)})
                print(f"exported {name}", flush=True)
    env = TurnEnv(StartBank.nominal(), load_teacher(), 1, threads=1)
    target = env.home + [0, 0, 0.03]  # where the videos' camera looks
    env.close()
    az, el = math.radians(AZIMUTH[0]), math.radians(ELEVATION)
    forward = [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
    camera = [t - DISTANCE * f for t, f in zip(target, forward, strict=True)]
    gallery = {"target": [float(x) for x in target], "camera": camera, "solves": solves}
    (out / "gallery.json").write_text(json.dumps(gallery, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bimanual-rubik", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("score", help="solve random scrambles and report the solve rate")
    s.add_argument("--length", type=int, default=20, help="scramble length (face moves)")
    s.add_argument("--count", type=int, default=32, help="scrambles, solved in parallel")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--recover", type=int, default=3, help="failures a run may recover from")
    s.add_argument("--reseat", type=float, default=5.0,
                   help="reseat when the cube's yaw in the grasp exceeds this (deg); -1: never")
    s.add_argument("--policy", default=DEFAULT_POLICY,
                   help='"U=RUN/CKPT+D=...+T=..." (each RUN/CKPT, or "teacher")')
    s.add_argument("--log", help="write every command's record (exact start included) here")
    r = commands.add_parser("render", help="video of one run of a `score --log` file")
    r.add_argument("log")
    r.add_argument("run", type=int)
    r.add_argument("out", help="writes OUT.mp4 and OUT.gif")
    r.add_argument("--speed", type=int, default=2, help="x real time")
    w = commands.add_parser("export-web", help="write logged solves for the web gallery")
    w.add_argument("logs", nargs="+", help="`score --log` files")
    w.add_argument("--out", default="web/data")
    w.add_argument("--count", type=int, default=12, help="solved runs to export")
    w.add_argument("--every", type=int, default=2, help="a frame every this many steps")
    t = commands.add_parser("train", help="train command policies (see training.py)")
    t.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "score":
        args.reseat = None if args.reseat < 0 else args.reseat
        score_main(args)
    elif args.command == "render":
        from .render import render_run

        solved, mismatches = render_run(pickle.loads(Path(args.log).read_bytes()), args.run,
                                        args.out, args.speed)
        print(f"wrote {args.out}.mp4/.gif; solved {solved}; replay mismatches {mismatches}")
    elif args.command == "export-web":
        export_web(args)
    else:
        training.main(args.args)


if __name__ == "__main__":
    main()
