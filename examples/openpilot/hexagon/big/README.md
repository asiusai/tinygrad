# openpilot's big driving model on the Hexagon DSP

comma.ai makes this model for an external GPU. Here it runs on the Hexagon v68 DSP (NPU) of a Qualcomm QCS6490, together with driver monitoring.
The model is "Fairy Tale" of 22 November 2026: a ConvNeXt-XL vision network and two transformers, with 382 million weights.
It is not trained again. Its weights become 8-bit integers, and 16-bit integers where it matters. All activations have 16 bits.

| | NPU |
| --- | --- |
| Time per frame on the DSP, and in modeld | 26 ms, 29 ms |
| Work in the pause after a frame | 4 ms |
| Power at 20 Hz, over idle | 2.8 W |
| Error of all outputs against full precision | 0.21 % |
| Largest error of the lateral acceleration | 0.016 m/s² |

Errors: 4,400 frames of 11 recorded drives that the calibration did not see. In 16-bit floating point, the error of all outputs is 0.05 %.
The model was tested with recorded drives and simulated cameras. It has not driven a car.

## Use

Use the branch `big-npu` of [asiusai/openpilot](https://github.com/asiusai/openpilot/tree/big-npu) on a Dragon. Its first build downloads the model from
[Hugging Face](https://huggingface.co/karelnagel/openpilot-big-npu) (399 MB).

| File | Use |
| --- | --- |
| `big.dsp`, `big.c` and the header files | The DSP program and its source. Driver monitoring comes from `../dsp` |
| `build.sh` | Build the DSP program. It needs the tools of [`../dsp/build.sh`](../README.md#build-the-dsp-program) |
| `convert/` | Make the model file on a PC |
| openpilot: `models/driving_npu/big.json` | Address and hash of the model file |
| openpilot: `tests/npu_layers.py`, `tests/npu_drive.py`, `check_npu.py` | Compare the layers with the exact arithmetic, run simulated drives, and save outputs for `convert/score.py` |

## A new model

openpilot's `test_npu_models.py` fails when comma changes `big_driving_tinygrad.pkl`. For a model with the same structure, make a new conversion.
You need PyTorch, a GPU with 24 GB, and about 700 recorded drives with day, night and different roads. All scripts run in one work folder:

1. `extract.py big_driving_tinygrad.pkl big_driving_supercombo.onnx weights.pt`: the weights with names. The file has no names, so an older ONNX file gives them.
2. `export_images.py windows calibration SEGMENT...`, in openpilot's Python environment. Keep every sixth drive for `test`.
3. `ranges.py`, `policy.py`, `vision.py`, `heads.py`. This takes about 30 minutes.
4. `export.py big_driving_tinygrad.pkl big.bin URL`. Upload `big.bin`, and copy `big.json` to openpilot.
5. `export_images.py drive runs SEGMENT`, `reference.py runs/SEGMENT.npy reference.npz`. Then run `tests/npu_layers.py reference.npz` on a device.
6. Run `check_npu.py --outputs FOLDER` on a device with other drives, then `score.py FOLDER/*.npz` on the PC, and one hour of `tests/npu_drive.py`.

## Design

- Weights: GPTQ chooses the rounding from the covariance of the inputs in real images. The first stage, the downsampling layers 1 and 2, and the last layers have 16-bit weights.
- The inputs of a matrix must have similar steps after the weights of the layer norm. This matters more than small steps for quiet channels.
- The matrix engine works on one layer while two vector threads finish the last one and prepare the next one. DMA brings the weights in 66 KB pieces.
- The first two stages do not fit in VTCM (2 MB). They run in bands, and filters of the next block start before this block is complete.
- Attention: keys and values become weights of the matrix engine, with a high and a low byte.
- The transformers see nine frames. After each frame, the DSP computes the keys and values of the eight frames that the next window already knows.
  If a desire, the traffic side or a delay changes, it computes them again. The result is the same.
- A wait of more than half a second ends the call with an error.

## Rules

[The rules of the small models](../README.md#hmx-rules-v68) are valid here too. In addition:

- One operation of the matrix engine takes at most 64 input tiles.
- Unlock a spin lock with an atomic exchange. A plain store can get lost between the locked load and store of another thread.
- `qf32` has an implied half bit. Conversions through it can be wrong by one: `whole_to_float` puts the bits together.
- The DSP heap holds 800 MB.
- `SIGKILL` on `hexagond` leaks 430 MB of kernel memory until the next boot. `SIGINT` and `SIGTERM` leak nothing.
- Without a case and without pauses, a board reaches 88 °C and becomes slower. At 20 Hz in a case, it stays at 76 °C with constant times.
