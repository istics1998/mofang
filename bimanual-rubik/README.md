# Bimanual Rubik's Cube

Two simulated Allegro hands solve a Rubik's cube in [MuJoCo](https://mujoco.org), trained and
run on a CPU. A planner picks the moves; learned policies turn the layers and tip the cube; a
scripted reseat keeps the cube square in the hand between moves.

Watch recorded solves in 3D: [rubik.theroboticsstack.com](https://rubik.theroboticsstack.com)

| A whole 20-move solve (sped up 28x) | A top turn and a tip (2x) |
|---|---|
| ![A 20-move scramble solved by the two hands](docs/demo.gif) | ![The right hand turns the top layer, then tips the whole cube](docs/moves.gif) |

| Scrambles | Solved | Notes |
|---|---|---|
| 20 face moves (any cube state is at most 20 away) | **122 / 128 (95%)** | seeds 62–65, 32 each; median 54 commands + 25 reseats, 8.4 min simulated |
| 8 face moves | **128 / 128** | seeds 91, 92, 64 each |

Every run gets up to 3 recoveries (a failed command's outcome is re-planned from where the cube
is); a dropped cube ends the run. Reproduce with `bimanual-rubik score` (below).

## How it works

**The scene** (`scene.py`). The *holder* (left hand, palm up) cradles the cube on a wrist that
lifts and turns about the cube's vertical axis. The *turner* (right hand, palm down) hangs above
it on a wrist with lift, yaw, roll, offsets and an x/y carriage. Both hands are position-servoed.
The cube is three bodies — top layer, core with the middle layer, bottom layer — on two hinges
with friction and detents, so a layer snaps onto its quarter-turn marks as a real one does.

**The commands** (`env.py`). The hands know five commands, plus a scripted reseat:

| | |
|---|---|
| `U`, `U'` | the turner turns the top layer a quarter, the holder holding the rest |
| `D`, `D'` | the holder's wrist turns the bottom layer a quarter, the turner holding the top |
| `T` | a tip: the turner lifts the whole cube, rolls it 90°, sets it back and the holder regrips |
| `R` | a reseat: the turner turns the cube square with the holder's grasp (scripted) |

Each is a phase-scheduled *teacher* with feedback (the twisting wrist follows the layer's angle,
the tip slides the cube home on the palm, the holder lets the cube settle flat, …). A logical cube
follows the physical one, so the planner always knows the sticker state.

**The plan** (`planner.py`). [Kociemba's two-phase algorithm](https://github.com/muodov/kociemba)
solves the cube seen from each of its 24 orientations, plus shorter solutions; each solution's
face moves are translated into commands (tips bring the face to be turned up or down, within the
holder wrist's range) and the cheapest plan wins, with each transition's measured risk counted.

**The policies** (`training.py`). An MLP (512-512-256, [rsl_rl](https://github.com/leggedrobotics/rsl_rl))
maps a 240-dimensional observation to 13 coordinated controls at 50 Hz. It imitates the teacher:
behaviour cloning on noisy demonstrations, then DAgger rounds in which the policy drives and the
teacher labels the states it reaches. One policy makes the turns, one the tips; both are bundled
(`src/bimanual_rubik/policies`).

**The solve** (`runner.py`). Commands run one after another in one continuous simulation. When a
command fails, the rest is re-planned from the cube as it is; before a command, the cube is
reseated if it has turned more than 5° in the holder's grasp (tips leave it ~2° off each time;
from 12° about half the next turns and tips failed — reseating took the same 32 20-move scrambles
from 2 solved to 32).

## Install

Python 3.12 and exactly MuJoCo 3.14.0 (pinned: the teacher is tuned to its contact physics;
tips fail in 3.17). With [uv](https://docs.astral.sh/uv/):

```sh
uv sync
uv run pytest -q          # ~2 min
```

or `pip install -e .` in a Python 3.12 environment. Rendering needs `ffmpeg` on the PATH.

## Use

```sh
# solve 32 random 20-move scrambles (in parallel; ~15 min on 10 CPU threads), logging every command
uv run bimanual-rubik score --length 20 --count 32 --seed 62 --log runs/s62.pkl

# a video of run 0 of that log (each command replayed exactly from its logged start)
uv run bimanual-rubik render runs/s62.pkl 0 runs/s62_run0 --speed 2

# the web gallery's data from logged solves (then serve web/ with any static server)
uv run bimanual-rubik export-web runs/s62.pkl --out web/data --count 12 --every 4
python -m http.server -d web
```

To publish the gallery on Cloudflare Pages (Wrangler uses your Cloudflare login; `make build`
and `make preview` upload nothing):

```sh
make build      # .pages-site/: the viewer and web/data, each file checked against the 25 MiB limit
make preview    # http://localhost:8000, exactly what deploy uploads
make deploy     # npx wrangler pages deploy .pages-site --project-name=bimanual-rubik
```

The first deploy creates the Pages project. Its address, rubik.theroboticsstack.com, is added once
in the Cloudflare dashboard (Workers & Pages > bimanual-rubik > Custom domains).

`--reseat -1` turns reseats off; `--policy "U=teacher+D=teacher+T=teacher"` runs the scripted
teacher instead of the learned policies.

## Train

The bundled policies came from these runs (each 1–3 hours on 10 CPU threads). The start banks
are holder grasps varied and starts logged in solves:

```sh
# turns (U, D) and tips together; the turn policy is kept
uv run bimanual-rubik train runs/turns data/bank_turns.npz --seed 1 --dagger-rounds 16 \
    --demo-noise 0.05 --dagger-noise 0.05 --chain --recover
# tips only, on a bank including hard tip starts logged in solves
uv run bimanual-rubik train runs/tips data/bank_tips.npz --seed 0 --dagger-rounds 12 \
    --demo-noise 0.02 --dagger-noise 0.02 --chain --commands T
```

The turn policy was trained on an earlier version of the environment (before the bottom layer's
tension, the tip's settling and the reseat were added); retraining it on the current one is not
guaranteed to give the same numbers.

## Limits

- Simulation only; nothing here has run on hardware.
- The reseat is scripted, not learned.
- About 5% of 20-move solves still fail: in the benchmark, 3 runs ran out of recoveries on bottom
  turns that twisted the cube in the grasp, 1 on a top turn that moved another layer, and 2 lost
  the cube in a tip.
- Results depend on MuJoCo 3.14.0 (see Install).

## Layout

```
src/bimanual_rubik/
  scene.py      the hands and the cube (MjSpec), sticker painting
  env.py        the commands' environment and scripted teacher
  physics.py    batched MuJoCo stepping
  errors.py     the project's error type
  logic.py      the logical cube
  planner.py    Kociemba solutions → the hands' commands
  training.py   imitation (cloning + DAgger), policy loading
  runner.py     solving scrambles with recovery and reseats; command logs
  replay.py     exact replays of logged commands
  render.py     videos of logged solves
  export.py     the web gallery's data; forward kinematics reference
  cli.py        bimanual-rubik score | render | export-web | train
  assets/       Allegro hand and cube models (their own licenses)
  policies/     the bundled turn and tip policies
data/           start banks for training
web/            the gallery: three.js viewer of exported solves
```

## License

Apache-2.0 (LICENSE). The bundled hand and cube models keep their own licenses (NOTICE).
