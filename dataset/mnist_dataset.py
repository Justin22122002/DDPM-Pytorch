import glob
import os

import torch
import torchvision
from PIL import Image
from PIL.Image import Image as PILImage
from torch import Tensor
from tqdm import tqdm
from torch.utils.data.dataset import Dataset
from typing_extensions import override


class MnistDataset(Dataset[torch.Tensor]):
    r"""
    Nothing special here. Just a simple dataset class for mnist images.
    Created a dataset class rather using torchvision to allow
    replacement with any other image dataset
    """
    def __init__(self, split: str, im_path: str, im_ext: str = 'png') -> None:
        r"""
        Init method for initializing the dataset properties
        :param split: train/test to locate the image files
        :param im_path: root folder of images
        :param im_ext: image extension. assumes all
        images would be this type.
        """
        self.split: str = split
        self.im_ext: str = im_ext
        self.images: list[str]
        self.labels: list[int]
        self.images, self.labels = self.load_images(im_path)

    def load_images(self, im_path: str) -> tuple[list[str], list[int]]:
        r"""
        Gets all images from the path specified
        and stacks them all up
        :param im_path:
        :return:
        """
        assert os.path.exists(im_path), "images path {} does not exist".format(im_path)
        ims: list[str] = []
        labels: list[int] = []
        for d_name in tqdm(os.listdir(im_path)):
            for fname in glob.glob(os.path.join(im_path, d_name, '*.{}'.format(self.im_ext))):
                ims.append(fname)
                labels.append(int(d_name))
        print('Found {} images for split {}'.format(len(ims), self.split))
        return ims, labels

    def __len__(self) -> int:
        return len(self.images)

    @override
    def __getitem__(self, index: int) -> Tensor:
        im: PILImage = Image.open(self.images[index])
        im_tensor: torch.Tensor = torchvision.transforms.ToTensor()(im)

        # Convert input to -1 to 1 range.
        im_tensor = (2 * im_tensor) - 1
        return im_tensor
