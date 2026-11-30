import os
from torchvision.datasets import MNIST

for split, is_train in (("train", True), ("test", False)):
    ds = MNIST(root="data/_raw", train=is_train, download=True)
    for i, (img, label) in enumerate(ds):
        d = os.path.join("data", split, "images", str(label))
        os.makedirs(d, exist_ok=True)
        img.save(os.path.join(d, f"{i}.png"))
    print(f"{split}: {len(ds)} images")