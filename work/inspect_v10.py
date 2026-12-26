import sys
import torch
from ultralytics import YOLOv10

weights = sys.argv[1]
net = YOLOv10(weights).model.float().eval()
net.fuse()  # same fusing that `yolo val` does; prints a summary line

head = net.model[-1]
hi = len(net.model) - 1


def n_params(mod):
    return sum(p.numel() for p in mod.parameters())


print("\n--- layers ---")
for i, layer in enumerate(net.model):
    print(f"{i:>3}  from={str(layer.f):<10} {type(layer).__name__:<10} params={n_params(layer):>10,}")

total = n_params(net)
o2m = n_params(head.cv2) + n_params(head.cv3)
o2o = n_params(head.one2one_cv2) + n_params(head.one2one_cv3)
print("\n--- params ---")
print(f"total (what yolo val prints) : {total:,}")
print(f"one-to-many head (cv2+cv3)   : {o2m:,}")
print(f"one-to-one head              : {o2o:,}")
print(f"total without one-to-many    : {total - o2m:,}  ({(total - o2m) / 1e6:.2f} M)")

macs = {"o2m": 0, "rest": 0}


def make_hook(group):
    def hook(mod, inp, out):
        macs[group] += mod.weight.numel() * out.shape[2] * out.shape[3]
    return hook


for name, mod in net.named_modules():
    if isinstance(mod, torch.nn.Conv2d) and ".dfl." not in name:
        group = "o2m" if name.startswith((f"model.{hi}.cv2.", f"model.{hi}.cv3.")) else "rest"
        mod.register_forward_hook(make_hook(group))

with torch.no_grad():
    net(torch.zeros(1, 3, 640, 640))

g = lambda x: 2 * x / 1e9
print("\n--- GFLOPs @640 (conv layers only, 2 x MACs) ---")
print(f"everything                    : {g(macs['o2m'] + macs['rest']):.2f}")
print(f"one-to-many head              : {g(macs['o2m']):.2f}")
print(f"without one-to-many head      : {g(macs['rest']):.2f}")