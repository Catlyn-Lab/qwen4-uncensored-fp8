"""Copy the edited tensors (+ a few unedited ones for the quantizer check) out of the uncensored BF16 into small safetensors files. No deps."""
import glob, json, os, struct, sys
U, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
def header(f):
    with open(f, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]; return json.loads(h.read(n)), 8 + n
ix = {}
for f in sorted(glob.glob(U + "/model-*.safetensors")):
    H, base = header(f)
    for k, v in H.items():
        if k != "__metadata__": ix[k] = (f, v, base)
E, _ = header(U + "/edit.safetensors")
want = sorted({k[:-2] for k in E if k != "__metadata__"})
L = "model.language_model.layers."
want += [L + "2.mlp.experts.down_proj", L + "38.mlp.experts.down_proj", L + "2.mlp.shared_expert.down_proj.weight", L + "2.linear_attn.out_proj.weight", L + "3.self_attn.o_proj.weight"]
want = [k for k in want if k in ix]
groups = {}
for k in want: groups.setdefault(k.split(".")[3], []).append(k)
for g, ks in sorted(groups.items(), key=lambda x: int(x[0])):
    hdr, off = {}, 0
    for k in ks:
        n = ix[k][1]["data_offsets"][1] - ix[k][1]["data_offsets"][0]
        hdr[k] = {"dtype": ix[k][1]["dtype"], "shape": ix[k][1]["shape"], "data_offsets": [off, off + n]}; off += n
    hb = json.dumps(hdr, separators=(",", ":")).encode(); hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(f"{OUT}/model-x{int(g):02d}.safetensors", "wb") as o:
        o.write(struct.pack("<Q", len(hb))); o.write(hb)
        for k in ks:
            f, v, base = ix[k]
            with open(f, "rb") as h:
                h.seek(base + v["data_offsets"][0]); left = v["data_offsets"][1] - v["data_offsets"][0]
                while left:
                    b = h.read(min(left, 1 << 26)); o.write(b); left -= len(b)
    print("layer", g, len(ks), "tensors", round(off / 1e9, 2), "GB", flush=True)
import shutil; shutil.copyfile(U + "/edit.safetensors", OUT + "/edit.safetensors")
print("EXTRACT_DONE", len(want))
