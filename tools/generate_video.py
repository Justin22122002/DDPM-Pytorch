import glob
import os
import re

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

ALGORITHM: str = 'ddim'
SAMPLES_DIR: str = f'default/samples_{ALGORITHM}'
OUT_PATH: str = f'diffusion{ALGORITHM}.mp4'
GIF_PATH: str = f'diffusion{ALGORITHM}.gif'
FPS: int = 30
STRIDE: int = 4
HOLD_FRAMES: int = 60
SCALE: int = 4
GIF_COLORS: int = 64


def read_frame(path: str, width: int, height: int) -> np.ndarray:
    img: np.ndarray | None = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f'could not read {path}')
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_NEAREST)


def write_mp4(frames: list[np.ndarray], path: str, fps: int, hold_frames: int) -> None:
    height, width = frames[0].shape[:2]
    writer: cv2.VideoWriter = cv2.VideoWriter(
        path, cv2.VideoWriter.fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        raise SystemExit('could not open VideoWriter')

    for frame in frames:
        writer.write(frame)
    for _ in range(hold_frames):
        writer.write(frames[-1])
    writer.release()


def write_gif(frames: list[np.ndarray], path: str, fps: int, hold_frames: int) -> None:
    images: list[Image.Image] = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).convert(
            'P', palette=Image.Palette.ADAPTIVE, colors=GIF_COLORS)
        for f in frames
    ]
    delay: int = round(1000 / fps)
    durations: list[int] = [delay] * len(images)
    durations[-1] = delay + round(1000 * hold_frames / fps)

    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )


def main() -> None:
    paths: list[str] = glob.glob(os.path.join(SAMPLES_DIR, 'x0_*.png'))
    if not paths:
        raise SystemExit(f'no x0_*.png found in {SAMPLES_DIR}')

    paths.sort(key=lambda p: int(re.search(r'x0_(\d+)\.png$', p).group(1)), reverse=True)
    frame_paths: list[str] = paths[::STRIDE]
    if frame_paths[-1] != paths[-1]:
        frame_paths.append(paths[-1])

    probe: np.ndarray | None = cv2.imread(frame_paths[0], cv2.IMREAD_COLOR)
    if probe is None:
        raise SystemExit(f'could not read {frame_paths[0]}')
    height, width = probe.shape[0] * SCALE, probe.shape[1] * SCALE
    width, height = width + width % 2, height + height % 2

    frames: list[np.ndarray] = [
        read_frame(p, width, height) for p in tqdm(frame_paths, desc='reading')
    ]

    write_mp4(frames, OUT_PATH, FPS, HOLD_FRAMES)
    write_gif(frames, GIF_PATH, FPS, HOLD_FRAMES)

    print(f'{OUT_PATH}  -  {len(frames) + HOLD_FRAMES} frames @ {FPS} fps')
    print(f'{GIF_PATH}  -  {len(frames)} frames @ {FPS} fps (+{HOLD_FRAMES / FPS:.1f}s hold)')


if __name__ == '__main__':
    main()