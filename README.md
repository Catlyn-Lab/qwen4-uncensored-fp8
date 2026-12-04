# qwen4-uncensored-fp8

Scripts that build [devileya/Qwen4-35B-A3B-Uncensored-FP8](https://huggingface.co/devileya/Qwen4-35B-A3B-Uncensored-FP8): an FP8 copy of `OpenUncensored/Qwen4-35B-A3B-Uncensored` in the file layout of the official `Qwen/Qwen4-35B-A3B-FP8`.

Nothing is trained. The uncensored model differs from Qwen's original in 78 tensors, so the build takes the official FP8 files and replaces only those tensors.

![How this FP8 copy was built](assets/build_diagram.png)

Speed benchmarks are on the [model card](https://huggingface.co/devileya/Qwen4-35B-A3B-Uncensored-FP8).

## Files

- `extract_edited.py`: copies the edited tensors (plus a few unedited ones for the check) out of the uncensored BF16 weights into small safetensors files. No dependencies. Useful when the BF16 weights and the FP8 files are on different machines.
- `make_assets.py`: draws the figures on the model card.
- `build_uncen_fp8.py`: `validate` proves the quantizer reproduces the official FP8 bytes on tensors the edit did not touch; `build` writes the new directory (or patches the FP8 directory in place when the output path equals the FP8 path). Needs `torch` and `safetensors`.

## Use

```bash
python extract_edited.py <uncensored bf16 dir> <extract dir>          # optional
python build_uncen_fp8.py validate <uncensored bf16 dir or extract dir> <official fp8 dir>
python build_uncen_fp8.py build    <uncensored bf16 dir or extract dir> <official fp8 dir> <out dir>
```

## Quantization recipe

Block-wise FP8 on 128 x 128 blocks: scale = block max / 448, with the scale and the scaled weights rounded to BF16 before the cast to `float8_e4m3fn`. Found by matching the official bytes; `validate` checked 512 expert tensors byte-identical (4 Dec 2026).

## License

Apache 2.0.
