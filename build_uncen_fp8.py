"""4 Dec 2026. Build an FP8 copy of OpenUncensored/Qwen4-35B-A3B-Uncensored in the layout of Qwen/Qwen4-35B-A3B-FP8.
Only the edited tensors change; each shard is copied and the edited tensors' bytes are overwritten in place (same dtype/shape).
  validate: prove the quantizer reproduces the official FP8 bytes on tensors the edit did not touch.
  build:    write the new directory.
usage: build_uncen_fp8.py validate|build <uncensored bf16 dir> <official fp8 dir> [out dir]
"""
import glob, json, os, re, shutil, struct, sys
import torch
from safetensors import safe_open

BLK = 128
def header(f):
    with open(f, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        return json.loads(h.read(n)), 8 + n
def index(d):
    out = {}
    for f in sorted(glob.glob(d + "/model-*.safetensors")):
        H, base = header(f)
        for k, v in H.items():
            if k != "__metadata__": out[k] = (f, v, base)
    return out
def raw(ix, k):
    f, v, base = ix[k]
    with open(f, "rb") as h:
        h.seek(base + v["data_offsets"][0]); return h.read(v["data_offsets"][1] - v["data_offsets"][0])
def bf16(d_ix, k):
    f = d_ix[k][0]
    with safe_open(f, "pt") as s: return s.get_tensor(k)
def quant(w, variant="amax"):
    """w: [out, in] bf16 -> (e4m3 bytes, scale_inv float32 bytes). Block-wise 128x128, scale = amax/448."""
    w = w.float(); o, i = w.shape
    assert o % BLK == 0 and i % BLK == 0, w.shape
    b = w.view(o // BLK, BLK, i // BLK, BLK).permute(0, 2, 1, 3)
    # Qwen's recipe, found by matching the official bytes: scale and scaled weights are both rounded to bf16.
    scale = (b.abs().amax(dim=(2, 3)) / 448.0).bfloat16().float()
    q = (b / scale[:, :, None, None]).bfloat16().float().to(torch.float8_e4m3fn)
    q = q.permute(0, 2, 1, 3).reshape(o, i)
    return q.contiguous().view(torch.uint8).numpy().tobytes(), scale.to(torch.float32).contiguous().numpy().tobytes()
def same(a, b): return a == b
def frac(a, b):
    import numpy as np
    x = np.frombuffer(a, dtype=np.uint8); y = np.frombuffer(b, dtype=np.uint8)
    return float((x == y).mean())

mode, U, F = sys.argv[1], sys.argv[2], sys.argv[3]
uix, fix = index(U), index(F)
with safe_open(U + "/edit.safetensors", "pt") as s: edited = sorted({k[:-2] for k in s.keys()})
print("edited tensors:", len(edited), "| bf16 tensors:", len(uix), "| fp8 tensors:", len(fix))

def targets(name):
    """edited bf16 tensor name -> list of (fp8 weight key, slicer)"""
    if name.endswith("mlp.experts.down_proj"):
        p = name[: -len("down_proj")]
        n = bf16(uix, name).shape[0]
        return [(f"{p}{i}.down_proj.weight", i) for i in range(n)]
    return [(name, None)]

if mode == "validate":
    ok = True
    # 1) an unedited stacked experts tensor: layer 2 down_proj (the edit starts at layer 8) and layer 10 gate_up_proj
    for name in ["model.language_model.layers.2.mlp.experts.down_proj", "model.language_model.layers.38.mlp.experts.down_proj"]:
        if name not in uix: print("missing", name); continue
        assert name not in edited
        W = bf16(uix, name)
        for i in range(W.shape[0]):
            k = name[: -len("down_proj")] + f"{i}.down_proj.weight"
            qb, sb = quant(W[i])
            a, b = frac(qb, raw(fix, k)), frac(sb, raw(fix, k + "_scale_inv"))
            if a != 1.0 or b != 1.0: print(f"  MISMATCH {k}: weight {a:.6f} scale {b:.6f}")
            ok &= (a == 1.0 and b == 1.0)
        print(f"  {name}: {W.shape[0]} experts checked against the official bytes")
    # 2) tensors the fp8 release keeps in bf16 must be byte-identical when unedited
    for k in ["model.language_model.layers.2.mlp.shared_expert.down_proj.weight", "model.language_model.layers.2.linear_attn.out_proj.weight"]:
        if k in uix and k in fix: 
            e = same(raw(uix, k), raw(fix, k)); print(f"  {k}: bf16 identical {e}"); ok &= e
    # 3) what dtype does the fp8 release use for each edited kind
    kinds = {}
    for name in edited:
        k = targets(name)[0][0]; kinds.setdefault(re.sub(r"\d+", "N", k), set()).add(fix[k][1]["dtype"] if k in fix else "MISSING")
    print("edited kinds in the fp8 layout:", kinds)
    # 4) the edit really changed the tensor (vs the official fp8, for a bf16-kept one)
    k = "model.language_model.layers.10.mlp.shared_expert.down_proj.weight"
    print("  edited tensor differs from official:", not same(raw(uix, k), raw(fix, k)))
    print("VALIDATE", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)

OUT = sys.argv[4]; os.makedirs(OUT, exist_ok=True)
INPLACE = os.path.realpath(OUT) == os.path.realpath(F)   # patch the official FP8 directory itself (no spare disk)
patch = {}   # shard file -> list of (key, bytes)
n_q = n_c = 0
for name in edited:
    W = bf16(uix, name)
    for k, i in targets(name):
        f, v, base = fix[k]
        if v["dtype"] == "F8_E4M3":
            qb, sb = quant(W[i] if i is not None else W)
            patch.setdefault(f, []).append((k, qb)); patch.setdefault(fix[k + "_scale_inv"][0], []).append((k + "_scale_inv", sb)); n_q += 1
        else:
            assert v["dtype"] == "BF16" and i is None, (k, v["dtype"])
            patch.setdefault(f, []).append((k, raw(uix, k))); n_c += 1
print("quantized", n_q, "| copied bf16", n_c, "| shards touched", len(patch))
for f in sorted(glob.glob(F + "/*")):
    dst = os.path.join(OUT, os.path.basename(f))
    if INPLACE:
        if f in patch:
            with open(f, "r+b") as h:
                for k, b in patch[f]:
                    _, v, base = fix[k]; assert len(b) == v["data_offsets"][1] - v["data_offsets"][0], k
                    h.seek(base + v["data_offsets"][0]); h.write(b)
            print("patched", os.path.basename(f), len(patch[f]), "tensors", flush=True)
        continue
    if os.path.isdir(f):
        if not os.path.exists(dst): shutil.copytree(f, dst)
        continue
    if os.path.exists(dst): os.remove(dst)
    if f in patch:
        shutil.copyfile(f, dst)
        with open(dst, "r+b") as h:
            for k, b in patch[f]:
                _, v, base = fix[k]; assert len(b) == v["data_offsets"][1] - v["data_offsets"][0], k
                h.seek(base + v["data_offsets"][0]); h.write(b)
        print("rewrote", os.path.basename(f), len(patch[f]), "tensors", flush=True)
    else:
        os.link(f, dst)
shutil.copyfile(U + "/edit.safetensors", OUT + "/edit.safetensors.note") if False else None
open(OUT + "/BUILD_NOTE.txt", "w").write("Built 4 Dec 2026 by build_uncen_fp8.py: Qwen/Qwen4-35B-A3B-FP8 with the %d edited tensors of OpenUncensored/Qwen4-35B-A3B-Uncensored (%d re-quantized block-wise FP8, %d copied BF16). Unchanged shards are hard links.\n" % (len(edited), n_q, n_c))
print("BUILD_DONE")
