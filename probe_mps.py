"""Which matrix multiplications does this Apple GPU get wrong?"""
import platform, subprocess
import torch
import torch.nn.functional as F

print("torch", torch.__version__, "macOS", platform.mac_ver()[0])
print(subprocess.run("sysctl -n machdep.cpu.brand_string; system_profiler SPDisplaysDataType | grep -E 'Chipset|Metal'", shell=True, capture_output=True, text=True).stdout)
torch.manual_seed(0)
gpu = lambda t: t.to("mps")
def worst(a, b): return (a.detach().cpu() - b.detach().cpu()).abs().max().item()

print("F.linear, rows x inputs -> outputs: worst error with bias, without bias, x @ W.T, W @ x.T")
for rows in (1, 2, 3, 4, 7, 8, 16, 33, 256):
    line = []
    for i, o in ((14, 64), (64, 64), (64, 3), (14, 14), (32, 32), (16, 64)):
        x, W, b = torch.randn(rows, i), torch.randn(o, i), torch.randn(o)
        line.append(f"{i}->{o}: {worst(F.linear(gpu(x), gpu(W), gpu(b)), F.linear(x, W, b)):.1e} {worst(F.linear(gpu(x), gpu(W)), F.linear(x, W)):.1e} "
                    f"{worst(gpu(x) @ gpu(W).T, x @ W.T):.1e} {worst(gpu(W) @ gpu(x).T, W @ x.T):.1e}")
    print(f"{rows:4d} | " + " | ".join(line), flush=True)

rows, i, o = 8, 14, 64
x, W, b = torch.randn(rows, i), torch.randn(o, i), torch.randn(o)
good, bad = F.linear(x, W, b), F.linear(gpu(x), gpu(W), gpu(b)).cpu()
print("error of each row   ", [f"{v:.1e}" for v in (good - bad).abs().amax(1).tolist()])
print("error of each column", [f"{v:.1e}" for v in (good - bad).abs().amax(0).tolist()])
print("3-D input:", worst(F.linear(gpu(x)[None], gpu(W), gpu(b)), F.linear(x[None], W, b)))
print("bmm      :", worst(torch.bmm(gpu(x)[None], gpu(W).T[None].contiguous()), torch.bmm(x[None], W.T[None])))
print("addmm    :", worst(torch.addmm(gpu(b), gpu(x), gpu(W).T), torch.addmm(b, x, W.T)))
print("W.T whole:", worst(gpu(x) @ gpu(W.T.contiguous()), x @ W.T))
print("einsum   :", worst(torch.einsum("ri,oi->ro", gpu(x), gpu(W)), x @ W.T))
print("by hand  :", worst((gpu(x)[:, None, :] * gpu(W)[None]).sum(-1) + gpu(b), good))
print("float16  :", worst(F.linear(gpu(x).half(), gpu(W).half(), gpu(b).half()).float(), good))
gx, gW, gb = gpu(x).requires_grad_(), gpu(W).requires_grad_(), gpu(b).requires_grad_()
F.linear(gx, gW, gb).pow(2).sum().backward()
cx, cW, cb = x.clone().requires_grad_(), W.clone().requires_grad_(), b.clone().requires_grad_()
F.linear(cx, cW, cb).pow(2).sum().backward()
print("gradients:", worst(gx.grad, cx.grad), worst(gW.grad, cW.grad), worst(gb.grad, cb.grad))
