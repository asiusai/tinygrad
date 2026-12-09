# openpilot models on the Hexagon DSP

The small driving model and the driver monitoring model of openpilot run on the Hexagon v68 DSP (NPU) of a Qualcomm QCS6490, for example on a Radxa Dragon Q6A.
[`big/`](big) has the big driving model.
One DSP program does it. It uses no QNN and no Qualcomm user libraries: only the FastRPC driver of mainline Linux.
The models are the stock ONNX files. They are not trained again. Their weights become 16-bit integers, and 8-bit integers in the policy of the driving model.

| | GPU (stock openpilot) | NPU |
| --- | --- | --- |
| Driving model, time per frame | 28 ms | 6.7 ms |
| Driver monitoring model, time per frame | 13 ms | 3.5 ms |
| Power of both models at 20 Hz, over idle | 2.4 W | 0.6 W |
| Driving, error of all outputs against full precision | 0.24 % | 0.07 % |
| Driver monitoring, error of all outputs against full precision | 0.38 % | 0.08 % |

Results of `check_npu.py` on a Dragon: both models together at 20 Hz in modeld, and 1,200 frames of 6 Dragon drives for each model that the conversion did not see.
The power is from the version of 8 December 2026, measured with a Panda.

The driving model on 79 other test drives with desires, both traffic sides and different delays (`score.py`, 164 frames of each drive):

| Drives | Error of all outputs | Largest error of the lateral acceleration |
| --- | --- | --- |
| 4 Dragons, 30 drives | 0.07 to 0.10 % | 0.018 m/s² |
| comma four, 5 drives | 0.11 % | 0.007 m/s² |
| comma5k, 30 drives | 0.07 % | 0.010 m/s² |
| Devices before their first calibration, 14 drives | 0.08 % | 0.009 m/s² |

The driving model has steered a car. Driver monitoring was only tested with recorded drives and simulated cameras.

## Use

Use [asiusai/openpilot](https://github.com/asiusai/openpilot) on a Dragon. The model files for the DSP are on
[Hugging Face](https://huggingface.co/karelnagel/openpilot-npu): openpilot's `hexagond` downloads the ones that its `models/driving_npu/models.json` names.
`hexagond` owns the DSP session. modeld and dmonitoringmodeld connect to it. Until the files are there, the GPU runs both models.

The conversion runs on a PC:

| File | Use |
| --- | --- |
| `export_images.py` | Camera planes of recorded segments, as modeld makes them: windows for the calibrations, drives for the 8-bit weights and the tests. In openpilot's Python environment |
| `calibrate.py` | Make a calibration file from the windows: activation ranges and offset corrections. It also computes the exact results of each DSP layer |
| `quantize_policy.py` | Add the 8-bit weights of the policy to the calibration file. Needs onnx and onnxruntime |
| `compile_npu.py` | Convert the ONNX file that belongs to a calibration file, and write its address and hashes to `models.json`. Needs only NumPy |
| `score.py` | Compare the outputs of the DSP on test drives with full precision |
| `dsp/model.dsp`, `dsp/` | The DSP program and its source |
| openpilot: `check_npu.py` | On a device: compare the NPU and the GPU with full precision on its recordings, measure time and power, and run the test drives for `score.py` |
| openpilot: `tests/npu_layers.py`, `tests/npu_drive.py` | Compare every layer bit for bit, and run simulated drives |

## A new model

A model file for the DSP belongs to one ONNX file. openpilot's build and tests stop with an error for any other file.
Make the conversion for each new model in the same change that adds its ONNX file:

1. Choose segments of at least 500 drives: all devices with these cameras, day, night and different roads. Keep every sixth drive for the tests.
   Export them. The segments need their logs: the images get the camera calibration of each drive, as modeld does.
   Export every eighth segment a second time with `--uncalibrated`: a new device warps the images with zero angles until its first calibration.

   ```bash
   python3 export_images.py windows WINDOWS SEGMENT...
   python3 export_images.py drive DRIVES SEGMENT...
   python3 export_images.py drive TEST/SOURCE TEST_SEGMENT... --frames 200
   python3 export_images.py monitoring MONITORING SEGMENT...
   ```
2. If `calibrate.py` reports a new structure: change the functions at the end of `compile_npu.py`, and the same sequence of layers in `dsp/model.c`, `dsp/policy.h` or `dsp/monitoring.h`. Then use `--new-structure`.
3. Make the calibrations. Each one starts from the file of the model before, which is on Hugging Face next to its model file:

   ```bash
   python3 calibrate.py driving driving_supercombo.onnx driving-calibration.npz WINDOWS/*.npz
   python3 calibrate.py monitoring dmonitoring_model.onnx monitoring-calibration.npz MONITORING/*.npy
   ```
4. Add the 8-bit policy weights. This runs the model on the drives: about 20 minutes for 800 drives on a PC with 32 threads.

   ```bash
   python3 quantize_policy.py driving_supercombo.onnx driving-calibration.npz DRIVES/*.npz --test TEST/*/*.npz
   ```
5. Convert, and upload the files of FILES to `compile_npu.URL`:

   ```bash
   python3 compile_npu.py driving driving_supercombo.onnx driving-calibration.npz FILES OPENPILOT/selfdrive/modeld/models/driving_npu/models.json
   python3 compile_npu.py monitoring dmonitoring_model.onnx monitoring-calibration.npz FILES OPENPILOT/selfdrive/modeld/models/driving_npu/models.json
   ```
6. On a device with this openpilot: `tests/npu_layers.py`, `check_npu.py`, and one hour of `tests/npu_drive.py`. Then the test drives of all sources:
   `check_npu.py --drives OUTPUTS TEST/*/*.npz` on the device, and `score.py driving_supercombo.onnx OUTPUTS TEST/*/*.npz` on the PC.
7. Commit `models.json` together with the ONNX file. `tests/test_npu_models.py` fails when they do not belong together.

What the data must cover. Each of these was a real error:

- Few images: with ranges from 8 images the driving features had an error of 2.9 %, and with 72 drives 0.2 %.
- One camera calibration for all drives: the ranges fit images that the car never sees. On Dragon drives the error rose from 0.13 % to 0.36 %.
- No uncalibrated images: on a device before its first calibration the big model had an error of 0.23 %, with them 0.09 %.
- No desires, one traffic side and one pair of delays in the drives for the 8-bit weights: the rounding set the first layer of the desire encoder to zero.
  The drive files have mixed values for these inputs, and the encoders keep 16-bit weights.
- One scene with values far above all others (an empty road, 180 times in the last block): it took the precision of all other scenes.
  `calibrate.py` leaves such a file out of the ranges of those layers.

## Build the DSP program

`HEXAGON_SDK=... dsp/build.sh` needs clang 18 with the Hexagon target, lld 18, and the headers of the [Hexagon SDK 6.4.0.2](https://github.com/snapdragon-toolchain/hexagon-sdk/releases/tag/v6.4.0.2).
A change in the source, even in a comment, can change the order of the instructions. Test the final file.

## Design

- Convolution layers: all activations are 16-bit codes in HMX tile layout, with one scale per channel. Weights have 16 bits: HMX runs the high and the low bytes as two passes, and HVX adds the results.
- A channel keeps a part of the largest range in its layer, because quiet channels can wake up on other roads. The corrections remove the mean error of each layer in order.
- Depthwise layers use `vdmpy` on halfword pairs. Adjacent halfwords are adjacent sites of one channel.
  Blocks of 4 output pairs keep their sums in registers for all filter rows. This is twice as fast as sums in memory. Keep the loop over the filter rows:
  unrolled, the 7 x 7 filter needs more vector registers than there are.
- A 3 x 3 filter on HMX is a pointwise layer on 9 shifted copies of its input. Put the filter position before the channel in the weights: each copy is then one shuffle.
- The first layer of the driving model: both vector threads make the shifted copies of the next rows while HMX works on the current row.
- The pointwise layers of the driving model read their weights from 96 KB slots at the top of VTCM. DMA fills the slots in layer order while the layers before them run.
  Later stages have smaller tensors, so their slots reach further down. The load finds the chunks with a pass through the layers that only reads the model.
- A pointwise layer and its gelu: the other vector thread applies the gelu to each output tile that HMX has finished.
- The sum of the two passes of a tile waits until HMX has the next tile. A vector read of a tile that HMX has just written waits about 75 ns:
  that was 0.2 ms in each model.
- Policy networks: single-precision vectors between matrix products. Each row of a matrix product has its own 16-bit input scale. Two HMX stores return the exact sum of the high weight bytes, and a third store the sum of the low bytes.
  8-bit matrices need one HMX pass and two stores. GPTQ rounds their weights with the covariance of their inputs on recorded drives, each row takes the scale
  with the smallest error, and the bias takes the mean error. `compile_npu.EIGHT_BIT` names the matrices: the final layers and the encoders keep 16 bits.
- The policy reads 36 MB of weights per frame, which takes 1.7 ms at the rate of DMA. DMA copies them in order to three 512 KB slots of VTCM (fast DSP memory) while HMX works.
  Both vector threads take the heads of the attention and the channels of the vision head. One thread converts the output tiles of a matrix while HMX works on the next tile.
- The parameters of the policy leave the cache between frames. Without a prefetch, each layer norm waits for DDR.
- Sums over the lanes of a vector leave the result in all lanes. A move from a vector to a scalar register stops the core, and so does a scalar read of data that HVX wrote.
- Driver monitoring: the DSP scales the camera image. The transform has no rotation, so each line and each column has one source. The first layer sees 12 x 12 pixels every 8 pixels.
  Both vector threads scale the image rows into a ring and make the patches of the next part while HMX works on the current one.
- Both models need all of VTCM. `hexagond` runs one call at a time, and the driving model goes first.

## HMX rules (v68)

LLVM does not assemble HMX. `dsp/kernels.h` has the instruction words with fixed registers. `dsp/probe/hmx.c` checks the output rule.

- `activation.ub` with `.uh=acc:2x1` multiplies 16-bit activations by 8-bit weights. `acc:2x2` (16-bit weights) needs v69.
- One operation handles 32 sites and 32 output channels. Each input tile holds 32 sites x 32 channels.
- Activation and output halfword `(site, channel)`: byte `site/2*128 + channel*4 + site%2*2` in a 2048-byte tile.
- Weight byte `(k, c)`: `k/4*128 + c*4 + k%4` in a 1024-byte tile.
- Input, weight and output tiles must start at 2 KB boundaries. A wrong address gives wrong numbers, not an error. A weight plane needs an even number of tiles, but the input can have an odd number.
- Output: `t = (sum(low byte * weight) >> 8) + sum(high byte * weight) + bias`, then `t = t << (e-8)` (or a right shift), then `t * (1024+m) >> 18`, limited to 0..65535 with `:sat`. Scale word: `e<<10 | m`. Bias is the second group of 32 words.
- `mxmem` limits: the number of bytes - 1. The weights of `n` input tiles have `n * 1024` bytes, half of the input. A larger limit gives the same result, but an input tile takes 24 cycles instead of 16.
- `-128 * sum(weights)` in the bias word removes an activation offset of 32768.
- Without `:sat`, a negative result is correct only for `m = 0` (modulo 2^16).

## DSP rules

- QCS6490 has two HVX contexts. A third vector thread waits forever.
- Lock HVX before any function runs. The compiler uses vector instructions in ordinary code.
- DSP threads have small stacks. Put large vector arrays in static memory.
- Never use `memcpy` on data that HVX wrote. Copy images, filter weights and tables to VTCM before the inner loops.
- A prefetch (`l2fetch`) outside of the mapped memory stops the DSP process.
- `release(Rs):at`, also from C11 atomics, waits for the memory traffic of all threads. Before `dmstart` and `dmlink`, `release(Rs):st` is enough. It is not enough for a signal to another thread: use `syncht`.
- DMA works in the unsigned process: 15 GB/s, or 21.6 GB/s when it does not look in the caches for its source (control bit 29). Flush the source from the caches first. Bit 28 (the same for the destination) stops the process. HVX copies reach 14 GB/s.

## Session rules

- The DSP can freeze when the kernel releases a process that still exits. Only a power cycle restores it. End the process (handle 4, method 2), wait 0.1 s, then close the device file.
- Our session did 1,500 open/close cycles without a freeze, and 420 without the wait. QNN froze after 8 to 34.
- Keep one session. Block signals around each call: the kernel repeats an interrupted call and never frees the session memory.
- `SIGKILL` on `hexagond` leaks about 90 MB of kernel memory until the next boot. `SIGINT` and `SIGTERM` leak nothing.
- One hour of simulated drives with both models: 136 drives with random stops, kills and restarts of every process. No missed frame, and no freeze.
