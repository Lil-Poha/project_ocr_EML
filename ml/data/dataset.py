import cv2, numpy as np, pandas as pd, torch
from PIL import Image
from torch.utils.data import Dataset
from .charset import Charset

def image_tensor(img, height, max_width, min_width=1):
    width = min(max(min_width, round(img.shape[1] * height / img.shape[0])), max_width)
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(img.astype(np.float32) / 127.5 - 1)[None]


class HTRDataset(Dataset):
    def __init__(self, csv, charset_path, split, height=64, max_width=1024, transform=None,
                 min_width=1):
        df = pd.read_csv(csv, dtype=str, keep_default_na=False)
        self.df = (df if split == "all" else df[df.split == split]).reset_index(drop=True)
        self.charset = Charset.load(charset_path)
        self.h, self.maxw, self.transform = height, max_width, transform
        self.min_width = min_width

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        with Image.open(r.path) as image:
            img = np.array(image.convert("L"))
        if self.transform:
            img = self.transform(img)               # аугментации позже
        target = torch.tensor(self.charset.encode(r.text), dtype=torch.long)
        return image_tensor(img, self.h, self.maxw, self.min_width), target

def collate_fn(batch):
    imgs, targets = zip(*batch)
    image_lengths = torch.tensor([im.shape[-1] for im in imgs], dtype=torch.long)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    B, H = len(imgs), imgs[0].shape[1]
    images = torch.ones(B, 1, H, int(image_lengths.max()))        # паддинг белым
    padded = torch.zeros(B, int(target_lengths.max()), dtype=torch.long)
    for k, (im, t) in enumerate(zip(imgs, targets)):
        images[k, :, :, :im.shape[-1]] = im
        padded[k, :len(t)] = t
    return images, padded, target_lengths, image_lengths
