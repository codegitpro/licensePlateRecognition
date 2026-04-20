import os

import cv2
import torch.utils.data as data


class Dataset(data.Dataset):
    def __init__(self, root: str, data: str = "train", transforms=None):
        assert os.path.exists(root), f"path '{root}' does not exist."
        if data == "train":
            self.image_root = os.path.join(root, "train", "Image")
            self.mask_root = os.path.join(root, "train", "Mask")
        elif data == "test":
            self.image_root = os.path.join(root, "test", "Image")
            self.mask_root = os.path.join(root, "test", "Mask")
        elif data == "val":
            self.image_root = os.path.join(root, "val", "Image")
            self.mask_root = os.path.join(root, "val", "Mask")
        assert os.path.exists(self.image_root), f"path '{self.image_root}' does not exist."
        assert os.path.exists(self.mask_root), f"path '{self.mask_root}' does not exist."

        image_names = [p for p in os.listdir(self.image_root) if p.endswith(".jpg")]
        # Mask中图片是jpg格式
        mask_names = [p for p in os.listdir(self.mask_root) if p.endswith(".jpg")]
        # 如果图片不存在,中断提示
        assert len(image_names) > 0, f"not find any images in {self.image_root}."

        # check images and mask
        # 检测train中图片名称是否与test中图片名称一一对应
        re_mask_names = []
        for p in image_names:
            assert p in mask_names, f"{p} has no corresponding mask."
            re_mask_names.append(p)
        mask_names = re_mask_names

        self.images_path = [os.path.join(self.image_root, n) for n in image_names]
        self.masks_path = [os.path.join(self.mask_root, n) for n in mask_names]

        self.transforms = transforms

    def __getitem__(self, idx):
        image_path = self.images_path[idx]
        mask_path = self.masks_path[idx]
        image = cv2.imread(image_path, flags=cv2.IMREAD_COLOR)
        assert image is not None, f"failed to read image: {image_path}"
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # BGR -> RGB
        h, w, _ = image.shape

        target = cv2.imread(mask_path, flags=cv2.IMREAD_GRAYSCALE)
        assert target is not None, f"failed to read mask: {mask_path}"

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target

    def __len__(self):
        return len(self.images_path)

    @staticmethod
    def collate_fn(batch):
        images, targets = list(zip(*batch))
        batched_imgs = cat_list(images, fill_value=0)
        batched_targets = cat_list(targets, fill_value=0)

        return batched_imgs, batched_targets


def cat_list(images, fill_value=0):
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs


# if __name__ == '__main__':
#     # 加载训练集
#     train_dataset = Dataset("D:/Graduation Project/DATA/U2NETDATA/SmallU2net/", train=True)
#     # train_dataset 是一个包含image和mask的数据集
#     print(len(train_dataset))
#     # 加载测试集
#     val_dataset = Dataset("D:/Graduation Project/DATA/U2NETDATA/SmallU2net/", train=False)
#     print(len(val_dataset))
#
#     #i表示读取的图像,t表示i图像对应的mask图像
#     i, t = train_dataset[0]
