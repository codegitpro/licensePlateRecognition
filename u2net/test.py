import os
from typing import Union, List
import torch
from torch.utils import data

from u2net.dataset import Dataset
from u2net.model import u2net_full
from u2net.tools import Compose, ToTensor, Resize, Normalize
from u2net.utils import evaluate


class SODPresetEval:
    def __init__(self, base_size: Union[int, List[int]], mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.transforms = Compose([
            ToTensor(),
            Resize(base_size, resize_mask=False),
            Normalize(mean=mean, std=std),
        ])

    def __call__(self, img, target):
        return self.transforms(img, target)


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    assert os.path.exists(args.weights), f"weights {args.weights} not found."

    test_dataset = Dataset(args.data_path,data="test", transforms=SODPresetEval([320, 320]))

    # 多线程普通电脑设为0
    num_workers = 0
    test_data_loader = data.DataLoader(test_dataset,
                                      batch_size=1,  # must be 1
                                      num_workers=num_workers,
                                      pin_memory=True,
                                      shuffle=False,
                                      collate_fn=test_dataset.collate_fn)

    model = u2net_full()
    pretrain_weights = torch.load(args.weights, map_location='cpu')
    if "model" in pretrain_weights:
        model.load_state_dict(pretrain_weights["model"])
    else:
        model.load_state_dict(pretrain_weights)
    model.to(device)

    mae_metric, f1_metric = evaluate(model, test_data_loader, device=device)
    print(mae_metric, f1_metric)


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="pytorch u2net validation")

    parser.add_argument("--data-path", default="D:/Graduation Project/DATA/U2NETDATA/SmallU2net/", help="DUTS root")
    parser.add_argument("--weights", default="../weights/U2NET.pth")
    parser.add_argument("--device", default="cuda", help="training device")
    parser.add_argument('--print-freq', default=10, type=int, help='print frequency')

    # args = parser.parse_args()
     # jupyter中使用
    args = parser.parse_args(args=[])
    return args


if __name__ == '__main__':
    args = parse_args()
    main(args)