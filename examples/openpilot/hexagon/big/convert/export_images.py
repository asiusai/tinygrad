"""Camera planes of recorded segments, in openpilot's Python environment.

export_images.py windows FOLDER SEGMENT...   four windows of ten frames per segment, 0.2 s apart: the images of nine tokens. For the conversion
export_images.py drive FOLDER SEGMENT...     400 frames in a row. For score.py
"""

import json
import random
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from openpilot.common.transformations.camera import _os_config, _os_fisheye
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.modeld.hexagon_model import CameraSampler
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
from openpilot.tools.lib.logreader import LogReader

WIDTH, HEIGHT = _os_fisheye.width, _os_fisheye.height
WINDOWS, FRAMES, STEP = 4, 10, 4
FIRST, LENGTH = 300, 400


def frames(path, wanted):
  """{number: camera frame} with the memory layout of camerad"""
  stride, y_height, uv_height, size = get_nv12_info(WIDTH, HEIGHT)
  raw, found = WIDTH * HEIGHT * 3 // 2, {}
  command = ['ffmpeg', '-v', 'quiet', '-nostdin', '-i', str(path), '-vsync', '0', '-frames:v', str(max(wanted) + 1), '-pix_fmt', 'nv12', '-f', 'rawvideo', '-']
  with subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=raw) as process:
    for i in range(max(wanted) + 1):
      if len(data := process.stdout.read(raw)) < raw:
        break
      if i in wanted:
        image, found[i] = np.frombuffer(data, np.uint8).reshape(-1, WIDTH), np.zeros(size, np.uint8)
        lines = found[i][: stride * (y_height + uv_height)].reshape(-1, stride)
        lines[:HEIGHT, :WIDTH], lines[y_height : y_height + HEIGHT // 2, :WIDTH] = image[:HEIGHT], image[HEIGHT:]
  return found


def calibration(segment):
  """The calibration of the drive: from the localizer file of comma5k, or the last message in the log"""
  rpy, localizer = None, segment / 'localizer.safetensors'
  if localizer.exists():
    data = localizer.read_bytes()
    start = 8 + struct.unpack('<Q', data[:8])[0]
    first, last = json.loads(data[8:start])['rpy']['data_offsets']
    rpy = np.frombuffer(data[start + first : start + last], np.float64)
  else:
    for m in LogReader(str(segment / 'rlog.zst')):
      if m.which() == 'extrinsicsCalibration' and len(m.extrinsicsCalibration.rpyCalib) == 3:
        rpy = list(m.extrinsicsCalibration.rpyCalib)
  if rpy is None or not 0 < np.abs(rpy).max() < 0.2:
    rpy = [0, 0.03, 0]  # a typical one
  return np.array(rpy, np.float32)


def planes(segment, numbers):
  """(frames, 2 cameras, 6, 128, 256), or None when a frame is missing"""
  out, rpy = np.zeros((len(numbers), 2, 6, 128, 256), np.uint8), calibration(segment)
  for c, (letter, camera) in enumerate((('f', _os_config.narrow_road), ('e', _os_config.wide_road))):
    path = next(p for p in (segment / f'{letter}camera.mp4', segment / f'{letter}camera.hevc') if p.exists())
    found, sampler = frames(path, set(numbers)), CameraSampler(WIDTH, HEIGHT)
    transform = get_warp_matrix(rpy, camera.intrinsics, c == 1).astype(np.float32)
    for i, number in enumerate(numbers):
      if number not in found:
        return None
      sampler.run(found[number], transform, out[i, c])
  return out


def main(kind, folder, *segments):
  folder = Path(folder)
  folder.mkdir(parents=True, exist_ok=True)
  for segment in map(Path, segments):
    rng = random.Random(segment.name)
    times = [rng.randrange(40 + i * 1150 // WINDOWS, 40 + (i + 1) * 1150 // WINDOWS) for i in range(WINDOWS)]
    numbers = [t - STEP * (FRAMES - 1 - i) for t in times for i in range(FRAMES)] if kind == 'windows' else list(range(FIRST, FIRST + LENGTH))
    if (found := planes(segment, numbers)) is None:
      print(segment.name, 'is too short', flush=True)
    elif kind == 'windows':
      np.savez(folder / f'{segment.name}.npz', planes=found.reshape(WINDOWS, FRAMES, *found.shape[1:]))
    else:
      np.save(folder / f'{segment.name}.npy', found)


if __name__ == '__main__':
  main(*sys.argv[1:])
