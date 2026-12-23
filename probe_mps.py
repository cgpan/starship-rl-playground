"""Why does a policy trained on an Apple GPU act differently on the CPU?"""
import platform, socket, tempfile, time
from pathlib import Path
import torch
from starship_rl.sim import Vehicle
from starship_rl.training.agent_file import Task, load_agent_file, restore_agent
from starship_rl.training.runs import RunFolder
from starship_rl.training.trainer import Settings, Trainer, make_env

print("torch", torch.__version__, "macOS", platform.mac_ver()[0])
t0 = time.time(); socket.getfqdn("127.0.0.1"); print(f"getfqdn took {time.time() - t0:.1f} s")

def compare(name, a, b):
    a, b = a.detach().cpu(), b.detach().cpu()
    print(f"{name:46s} max difference {(a - b).abs().max().item():9.3g}   largest value {b.abs().max().item():9.3g}", flush=True)

file, vehicle = load_agent_file("starship_rl/agents/ppo.py"), Vehicle()
settings = Settings(envs=16, updates=4, versions=3, flights=8, wind=5, device="mps")
run = RunFolder.create(Path(tempfile.mkdtemp()), "r", file.path, vehicle.path, {})
trainer = Trainer(file, settings, run, vehicle); trainer.train(); trainer.finish("finished")
live = trainer.agent
print("pointer check:", [p is q for p, q in zip(live.policy_parameters, live.actor.parameters())])
for version in (0, 1, 2, 3):
    saved = run.load_policy(version)
    here = file.create(Task.of(make_env(file, Settings(), 8, vehicle, 0))); restore_agent(here, saved["agent"])
    print(f"-- version {version}"); compare("CPU against what the GPU did", here.actor(saved["check"]["obs"]), saved["check"]["actions"])
obs, actions = saved["check"]["obs"], saved["check"]["actions"]
for name, value in live.actor.state_dict().items():
    compare("live weights against saved " + name, value, saved["agent"]["attributes"]["actor"][name])
compare("GPU again now, against what it did", live.actor(obs.to("mps")), actions)
there = file.create(Task.of(make_env(file, Settings(device="mps"), 8, vehicle, 0))); restore_agent(there, saved["agent"])
compare("restored on the GPU, against what it did", there.actor(obs.to("mps")), actions)
a = b = c = obs
b = c = obs.to("mps")
for i, (cpu, gpu, new) in enumerate(zip(here.actor, live.actor, there.actor)):
    a, b, c = cpu(a), gpu(b), new(c)
    compare(f"layer {i} {type(cpu).__name__}: live GPU against CPU", b, a)
    compare(f"layer {i} {type(cpu).__name__}: restored GPU against CPU", c, a)
x = torch.linspace(-6, 6, 1000)
compare("tanh", torch.tanh(x.to("mps")), torch.tanh(x))
for rows in (1, 8, 16, 256):
    x = torch.randn(rows, 14); compare(f"live actor with {rows} rows", live.actor(x.to("mps")), here.actor(x))
