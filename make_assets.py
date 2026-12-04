"""Static figures for the model card (light surface, validated two-slot palette)."""
S="#fcfcfb"; T1="#0b0b0b"; T2="#52514e"; GRID="#e4e3df"; C1="#2a78d6"; C2="#eb6834"; BOX="#f1f0ec"; EDGE="#c9c8c2"
F='font-family="Inter,Helvetica,Arial,sans-serif"'
def svg(w,h,body): return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" {F}><rect width="{w}" height="{h}" fill="{S}"/>{body}</svg>'
def t(x,y,s,size=13,fill=T1,anchor="start",weight="400"): return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
def bar_r(x,y,w,h,c,r=4):  # rounded on the data end (right), square at the baseline
    return f'<path d="M{x},{y} h{w-r} a{r},{r} 0 0 1 {r},{r} v{h-2*r} a{r},{r} 0 0 1 -{r},{r} h-{w-r} z" fill="{c}"/>'
def bar_t(x,y,w,h,c,r=4):  # rounded on top
    return f'<path d="M{x},{y+h} v-{h-r} a{r},{r} 0 0 1 {r},-{r} h{w-2*r} a{r},{r} 0 0 1 {r},{r} v{h-r} z" fill="{c}"/>'

# ---- 2. throughput vs concurrency (single series) ----
d=[(1,217),(4,602),(8,1149),(16,1931),(32,2773),(64,2832)]
W,H=860,400; L=70; R=30; top=80; ph=250; pw=W-L-R; mx=3000
b=t(24,34,"Generation throughput by number of parallel requests",17,T1,weight="600")
b+=t(24,56,"Total output tokens per second. One RTX PRO 6000 (96 GB), SGLang with MTP speculative decoding, 512-token answers.",12.5,T2)
for g in (0,1000,2000,3000):
    y=top+ph-ph*g/mx; b+=f'<line x1="{L}" y1="{y}" x2="{W-R}" y2="{y}" stroke="{GRID}" stroke-width="1"/>'+t(L-8,y+4,f"{g:,}",11.5,T2,"end")
bw=64; step=pw/len(d)
for i,(c,v) in enumerate(d):
    x=L+step*i+(step-bw)/2; h=ph*v/mx
    b+=bar_t(x,top+ph-h,bw,h,C1)+t(x+bw/2,top+ph-h-7,f"{v:,}",12.5,T1,"middle",weight="600")+t(x+bw/2,top+ph+18,str(c),12.5,T1,"middle")
b+=t(L+pw/2,top+ph+42,"Parallel requests",12,T2,"middle")
open("assets/throughput.svg","w").write(svg(W,H,b))

# ---- 3. how it was built ----
W,H=980,520
def box(x,y,w,h,title,lines,fill=BOX,stroke=EDGE,tw="600"):
    s=f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'+t(x+14,y+24,title,13.5,T1,weight=tw)
    for i,l in enumerate(lines): s+=t(x+14,y+45+i*18,l,12,T2)
    return s
def arrow(x1,y1,x2,y2): return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{T2}" stroke-width="1.5" marker-end="url(#a)"/>'
b=f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{T2}"/></marker></defs>'
b+=t(24,34,"How this FP8 copy was built",17,T1,weight="600")+t(24,56,"Nothing is trained. Only the 78 tensors the uncensoring edit changed are replaced in the official FP8 files.",12.5,T2)
b+=box(24,84,300,104,"Uncensored weights (BF16)",["OpenUncensored/Qwen4-35B-A3B-Uncensored","78 tensors differ from Qwen's original","(layers 8 to 33); the rest is identical"])
b+=box(24,396,300,104,"Official FP8 release",["Qwen/Qwen4-35B-A3B-FP8","Block-wise FP8 experts, BF16 elsewhere","Used as the template, file for file"])
b+=box(380,84,300,128,"Expert down-projections",["26 layers x 256 experts = 6,656 tensors","Re-quantized to FP8 in 128 x 128 blocks:","scale = block max / 448, rounded to BF16","weights / scale, rounded to BF16, cast to FP8"],fill="#e9f1fb",stroke=C1)
b+=box(380,236,300,92,"Tensors the FP8 release keeps in BF16",["52 tensors: shared-expert down-projection","and attention output projections","Copied unchanged from the uncensored weights"],fill="#e9f1fb",stroke=C1)
b+=box(380,396,300,104,"Check before the build",["Same quantizer run on 2 untouched layers","512 expert tensors: weights and scales","byte-identical to the official FP8 files"])
b+=box(736,216,220,128,"This repository",["Official FP8 layout, 60 GB","6,708 tensors replaced","Embeddings, vision tower and","MTP head are the official bytes"],fill="#fdeee7",stroke=C2)
b+=arrow(324,124,378,140)+arrow(324,150,378,270)+arrow(680,148,752,214)+arrow(680,282,734,282)+arrow(324,448,378,448)
b+=f'<path d="M174,396 V364 H846 V346" fill="none" stroke="{T2}" stroke-width="1.5" marker-end="url(#a)"/>'+t(190,356,"all other tensors, unchanged",11.5,T2)
open("assets/build_diagram.svg","w").write(svg(W,H,b))
