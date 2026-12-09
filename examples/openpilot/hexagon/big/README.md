# openpilot's big driving model on the Hexagon DSP

comma.ai makes this model for an external GPU. Here it runs on the Hexagon v68 DSP (NPU) of a Qualcomm QCS6490, together with driver monitoring.
The model is "Springbock": a ConvNeXt-XL vision network and two transformers, with 382 million weights.
It is not trained again. Its weights become 8-bit integers, and 16-bit integers in the layers where they matter. All activations have 16 bits.

| | |
| --- | --- |
| Time per frame on the DSP | 28 ms |
| Work in the pause after a frame | 5 ms |
| Driver monitoring, time per frame | 3.4 ms, after it has waited 3 ms for the driving model |

79 test drives that the conversion did not see, with desires, both traffic sides and different delays (`convert/score.py`, 164 frames of each drive):

| Drives | Error of all outputs | Largest error of the lateral acceleration |
| --- | --- | --- |
| 4 Dragons, 30 drives | 0.10 to 0.13 % | 0.007 m/s² |
| comma four, 5 drives | 0.14 % | 0.005 m/s² |
| comma5k, 30 drives | 0.09 % | 0.005 m/s² |
| Devices before their first calibration, 14 drives | 0.09 % | 0.003 m/s² |

The model has driven a car on a Dragon: 32 ms per frame in modeld, no missed frame.

The time is near the limits of the DSP: the matrix engine computes for 20 of the 28 ms, and waits 4 ms for weights (481 MB per frame at 21 GB/s).
Stage 2 runs at the rate of the engine, and stage 3 at the rate of the memory.

## Use

Use [asiusai/openpilot](https://github.com/asiusai/openpilot) on a Dragon, and set the param `DragonDrivingBackend` to `BIG_NPU`.
`hexagond` downloads the model from [Hugging Face](https://huggingface.co/karelnagel/openpilot-npu) (422 MB), and drives with the small model until it is there.

| File | Use |
| --- | --- |
| `big.dsp`, `big.c` and the header files | The DSP program and its source. Driver monitoring comes from `../dsp` |
| `build.sh` | Build the DSP program. It needs the tools of [`../dsp/build.sh`](../README.md#build-the-dsp-program) |
| `convert/` | Make the model file on a PC |
| openpilot: `models/driving_npu/models.json` | Address and hash of the model file |
| openpilot: `tests/npu_layers.py`, `tests/npu_drive.py`, `check_npu.py` | Compare the layers with the exact arithmetic, run simulated drives, and run the test drives for `convert/score.py` |

## A new model

openpilot's `test_npu_models.py` fails when comma changes `big_driving_tinygrad.pkl`. For a model with the same structure, make a new conversion.
You need PyTorch, a GPU with 24 GB, and the exports of [the small models](../README.md#a-new-model): about 800 windows files in `calibration`,
150 in `test`, with uncalibrated ones in both. All scripts run in one work folder:

1. `extract.py big_driving_tinygrad.pkl big_driving_supercombo.onnx weights.pt`: the weights with names. The file has no names, so an older ONNX file gives them.
2. `ranges.py`, `policy.py`, `vision.py`, `heads.py`. This takes about 30 minutes.
3. `export.py big_driving_tinygrad.pkl FILES OPENPILOT/selfdrive/modeld/models/driving_npu/models.json`. Upload the file of FILES to `compile_npu.URL`.
4. `reference.py DRIVE.npz reference.npz` with one drive file. Then run `tests/npu_layers.py reference.npz` on a device.
5. On a device with `BIG_NPU`: `check_npu.py --drives OUTPUTS TEST/*/*.npz`, then `score.py OUTPUTS TEST/*/*.npz` on the PC, and one hour of `tests/npu_drive.py`.

## Design

- Weights: GPTQ chooses the rounding from the covariance of the inputs in real images. The first stage, the downsampling layers 1 and 2, the transformers and the last layers have 16-bit weights.
- Scales: the largest weight of a row gives the rounding step of the whole row. `best_steps` in `sim.py` chooses the scale of each input channel so that the sum of the rounding errors is small.
  In some blocks this makes the rounding error four times smaller, and it costs no time.
- Each block also removes a part of the error that the integer network has collected before it. Other drives decide how much: with too few images, it only learns the images.
- Norms: the sums for the variance use as many bits as 32-bit sums allow. A center for the mean saves bits too.
- 16-bit weights as two passes: the low pass has a large constant part. The offset of the high pass must take it, or it can cut off an output channel.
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
