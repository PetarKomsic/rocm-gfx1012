"""Real models in PyTorch: GPU against CPU, and speed.   tests/gpu.sh 200 .venv/bin/python tests/models.py chronos|sam2|lora"""
import copy, math, sys, time, torch
from huggingface_hub import hf_hub_download
D = "cuda"
def folder(r): return hf_hub_download(r, "config.json", local_files_only=True).rsplit("/", 1)[0]
def speed(f, n=5):
    f(); t = []
    for _ in range(n):
        torch.cuda.synchronize(); a = time.perf_counter(); f(); torch.cuda.synchronize(); t.append(time.perf_counter() - a)
    return sorted(t)[n // 2]
def vram(): return f"VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB"

def chronos():
    from chronos import Chronos2Pipeline
    f = folder("amazon/chronos-2"); t = torch.arange(560.)
    x = torch.stack([100 + 0.1 * t * k + 10 * k * torch.sin(2 * math.pi * t / 24) for k in range(1, 33)])
    inp, truth = x[:, None, :512], x[:, 512:]
    p = {d: Chronos2Pipeline.from_pretrained(f, device_map=d, dtype=torch.float32) for d in ("cpu", D)}
    r = {d: torch.stack([o.float().cpu() for o in q.predict(inp, prediction_length=48)]) for d, q in p.items()}
    s = r[D].shape[2] // 2
    print(f"difference GPU/CPU {(r[D]-r['cpu']).abs().max() / r['cpu'].abs().max():.1e}, forecast error {((r[D][:, 0, s]-truth).abs() / truth.abs()).mean():.2%}")
    print(f"32 series: GPU {speed(lambda: p[D].predict(inp, prediction_length=48))*1e3:.0f} ms, CPU {speed(lambda: p['cpu'].predict(inp, prediction_length=48))*1e3:.0f} ms, {vram()}")
    assert (r[D] - r["cpu"]).abs().max() / r["cpu"].abs().max() < 1e-3

def sam2():
    import numpy as np
    from PIL import Image, ImageDraw
    from transformers import Sam2Model, Sam2Processor
    f = folder("facebook/sam2.1-hiera-small"); im = Image.new("RGB", (800, 600), (60, 110, 70)); g = ImageDraw.Draw(im)
    g.rectangle((40, 60, 240, 300), fill=(40, 60, 170)); g.ellipse((400, 200, 640, 440), fill=(220, 80, 40))
    truth = torch.from_numpy(np.array([[(x-520)**2 + (y-320)**2 <= 120**2 for x in range(800)] for y in range(600)]))
    pr = Sam2Processor.from_pretrained(f); u = pr(images=im, input_points=[[[[520, 320]]]], input_labels=[[[1]]], return_tensors="pt")
    m = Sam2Model.from_pretrained(f, dtype=torch.float32).eval(); r = {}; v = {}
    with torch.no_grad():
        for d in ("cpu", D):
            m.to(d); q = u.to(d); o = m(**q, multimask_output=False)
            r[d] = pr.post_process_masks(o.pred_masks.cpu(), u["original_sizes"].cpu())[0][0, 0].bool(); v[d] = speed(lambda: m(**q), 3)
    iou = lambda a, b: ((a & b).sum() / (a | b).sum()).item()
    print(f"mask overlap: GPU/CPU {iou(r[D], r['cpu']):.4f}, GPU/true circle {iou(r[D], truth):.4f}")
    print(f"image 1024: GPU {v[D]*1e3:.0f} ms, CPU {v['cpu']*1e3:.0f} ms, {vram()}")
    assert iou(r[D], r["cpu"]) > 0.99

def lora():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    f = folder("Qwen/Qwen3-0.6B"); tok = AutoTokenizer.from_pretrained(f); torch.manual_seed(0)
    text = open(__file__).read(); ids = tok(text, return_tensors="pt").input_ids[:, :256]
    m = AutoModelForCausalLM.from_pretrained(f, dtype=torch.float32)
    with torch.no_grad():
        a = m(ids).logits; m.to(D); b = m(ids.to(D)).logits.cpu()
        m.to(torch.float16); c = m(ids.to(D)).logits.float().cpu()
    print(f"same next token as CPU: fp32 {(a.argmax(-1)==b.argmax(-1)).float().mean():.1%}, fp16 {(a.argmax(-1)==c.argmax(-1)).float().mean():.1%}")
    m = get_peft_model(m, LoraConfig(r=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    par = [p for p in m.parameters() if p.requires_grad]
    for p in par: p.data = p.data.float()
    o = torch.optim.AdamW(par, 1e-3); s = torch.amp.GradScaler(D); x = ids.to(D).repeat(4, 1); g = []; torch.cuda.reset_peak_memory_stats()
    for i in range(30):
        if i == 5: torch.cuda.synchronize(); t = time.perf_counter()
        with torch.autocast(D, torch.float16): l = m(input_ids=x, labels=x).loss
        s.scale(l).backward(); s.step(o); s.update(); o.zero_grad(); g.append(l.item())
    print(f"LoRA training fp16: loss {g[0]:.3f} -> {g[-1]:.3f}, {25 * x.numel() / (time.perf_counter() - t):.0f} tokens/s, {vram()}")
    assert all(map(math.isfinite, g)) and g[-1] < g[0] / 2

{"chronos": chronos, "sam2": sam2, "lora": lora}[sys.argv[1]]()
