"""Save the CIFAR-10 training set as data/cifar10.pt (uint8 images flattened to 3072, labels).
Usage: python prepare_cifar.py              (downloads via torchvision into data/)
       python prepare_cifar.py DIR          (uses an existing torchvision CIFAR-10 folder, e.g. the
                                             one the Fantastic Weights benchmark already downloaded)"""
import os, sys, torch, torchvision

root = sys.argv[1] if len(sys.argv) > 1 else "data"
ds = torchvision.datasets.CIFAR10(root, train=True, download=len(sys.argv) == 1)
x = torch.tensor(ds.data).permute(0, 3, 1, 2).reshape(len(ds.data), -1).contiguous()   # N x 3072, CHW order
y = torch.tensor(ds.targets, dtype=torch.long)
os.makedirs("data", exist_ok=True)
torch.save({"x": x, "y": y}, "data/cifar10.pt")
print("saved data/cifar10.pt", tuple(x.shape), "labels", torch.bincount(y).tolist())
