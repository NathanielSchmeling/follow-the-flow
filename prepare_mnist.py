"""Convert the four MNIST .gz files (or torchvision's download) into data/mnist.pt.
Usage: python prepare_mnist.py            (downloads via torchvision)
       python prepare_mnist.py DIR        (uses train-images/labels .gz files already in DIR)"""
import gzip, os, sys, numpy as np, torch
os.makedirs("data", exist_ok=True)
if len(sys.argv) > 1:
    d = sys.argv[1]
    with gzip.open(os.path.join(d, "train-images-idx3-ubyte.gz")) as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(os.path.join(d, "train-labels-idx1-ubyte.gz")) as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    x, y = torch.tensor(x), torch.tensor(y, dtype=torch.long)
else:
    import torchvision
    ds = torchvision.datasets.MNIST("data", train=True, download=True)
    x, y = ds.data.reshape(-1, 784), ds.targets
torch.save({"x": x.contiguous(), "y": y.contiguous()}, "data/mnist.pt")
print("saved data/mnist.pt", tuple(x.shape), "labels", torch.bincount(y).tolist())
