"""Video of a logged solve: each of the run's commands replayed exactly from its logged start
(`replay`; one long replay would drift off by float differences between batch sizes), the
stickers painted from the logical cube, a caption per command. Writes an MP4 and a GIF
(ffmpeg on the PATH)."""

from __future__ import annotations

import subprocess
import tempfile

import mujoco
from PIL import Image, ImageDraw, ImageFont

from .logic import is_solved
from .replay import replay_env, run_records
from .scene import paint
from .training import load_policy

WIDTH, HEIGHT = 1280, 720
AZIMUTH, ELEVATION, DISTANCE = (130.0, 200.0), -18.0, 0.55  # the camera sweeps the azimuth
FONTS = ("Helvetica.ttc", "DejaVuSans.ttf", "Arial.ttf")
NAMES = {
    "U": "turn the top",
    "U'": "turn the top back",
    "D": "turn the bottom",
    "D'": "turn the bottom back",
    "T": "tip the cube",
    "R": "reseat the cube",
}


def _font(size):
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def render_run(log, run, out, speed=2):
    """Render `run` of `log` to OUT.mp4 and OUT.gif, every `speed`-th step a frame (50 fps:
    `speed` x real time). Returns (solved, mismatches): whether the cube ends solved, and the
    commands whose replayed outcome differs from the logged one."""
    records = run_records(log, run)
    env = replay_env(records[:1], threads=1)
    policy = load_policy(log["checkpoint"], env)
    m, d = env.model, env.physics.datas[0]
    renderer = mujoco.Renderer(m, HEIGHT, WIDTH)
    font, small = _font(26), _font(22)
    total = sum(r["steps"] for r in records) // speed + 60
    title = f"learned policy  ·  {log['length']}-move scramble  ·  {len(records)} commands"
    frame, step, mismatches = 0, 0, []
    with tempfile.TemporaryDirectory() as frames:

        def shoot(caption):
            nonlocal frame
            camera = mujoco.MjvCamera()
            camera.lookat[:] = env.home + [0, 0, 0.03]
            f = frame / max(total - 1, 1)
            camera.azimuth = AZIMUTH[0] + (AZIMUTH[1] - AZIMUTH[0]) * (3 * f * f - 2 * f**3)
            camera.elevation, camera.distance = ELEVATION, DISTANCE
            paint(m, env.cube[0])
            renderer.update_scene(d, camera)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.text((28, 24), title, font=font, fill=(220, 222, 228))
            draw.text((28, HEIGHT - 50), caption, font=small, fill=(200, 202, 208))
            draw.text((WIDTH - 140, HEIGHT - 50), f"x{speed} speed", font=small, fill=(160, 162, 168))
            image.save(f"{frames}/{frame:05d}.png")
            frame += 1

        for k, record in enumerate(records):
            env.restore([0], [record["snapshot"]])
            command = record["command"]
            caption = f"command {k + 1}/{len(records)}: {command}  ({NAMES[command]})"
            while True:
                _, _, done, info = env.step(policy(env.observation))
                if done[0]:
                    break
                if step % speed == 0:
                    shoot(caption)
                step += 1
            if bool(info["success"][0]) != record["success"]:
                mismatches.append(k)
        env.reset([0], chained=[True], moves=["U'"])  # folds the last turn into the cube
        solved = bool(is_solved(env.cube[0]))
        for _ in range(60):
            shoot("solved" if solved else "not solved")
        env.close()
        pattern = f"{frames}/%05d.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "50", "-i", pattern,
                        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", f"{out}.mp4"],
                       check=True)
        palette = ("fps=12.5,setpts=0.5*PTS,scale=480:-1:flags=lanczos,split[a][b];"
                   "[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "50", "-i", pattern,
                        "-vf", palette, f"{out}.gif"], check=True)
    return solved, mismatches
