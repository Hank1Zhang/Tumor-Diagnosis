import json
import os
import torch.utils.data as data
from PIL import Image
import logging
from feature_extractor import FeatureExtractor
import torch




def make_dataset_old(root):
    """
    root
    ├── imgs
    │    ├── benign
    │    │     ├── image1.jpg
    │    │     ├── image2.jpg
    │    │     └── ...
    │    └── malignant
    │          ├── image1.jpg
    │          ├── image2.jpg
    │          └── ...
    └── masks
        ├── benign
        │     ├── image1_mask.png
        │     ├── image2_mask.png
        │     └── ...
        └── malignant
                ├── image1_mask.png
                ├── image2_mask.png
                └── ...
    """
    img_num_class = [cla for cla in os.listdir(os.path.join(root, 'imgs'))
                 if os.path.isdir(os.path.join(root, 'imgs', cla))]
    # img_num_class = [benign, malignant]
    img_num_class.sort()

    # class_indices = {'benign': 0, 'malignant': 1}
    class_indices = dict((k, v) for v, k in enumerate(img_num_class))
    
    json_str = json.dumps(dict((val, key) for key, val in class_indices.items()), indent=1)
    with open('class_indices.json', 'w') as json_file:
        json_file.write(json_str)

    image_class1 = class_indices['benign']
    # a = [(img_path, gt_path, label), ...] as [(img_path, gt_path, 0), ...]
    a = [(os.path.join(root, 'imgs', 'benign', img_name),
             os.path.join(root, 'masks', 'benign', img_name.split('.')[0] + '_mask.png'),
             image_class1) for img_name in os.listdir(os.path.join(root, 'imgs', 'benign'))]

    image_class2 = class_indices['malignant']

    b = [(os.path.join(root, 'imgs', 'malignant', img_name),
             os.path.join(root, 'masks', 'malignant', img_name.split('.')[0] + '_mask.png'),
             image_class2) for img_name in os.listdir(os.path.join(root, 'imgs', 'malignant'))]
    c = a+b
    return c

def make_dataset(root):
    """
    root
     ├── benign
     │    ├── benign (1).png
     │    ├── benign (1)_mask.png
     │    ├── benign (2).png
     │    ├── benign (2)_mask.png
     │    └── ...
     └── malignant
          ├── malignant (1).png
          ├── malignant (1)_mask.png
          ├── malignant (2).png
          ├── malignant (2)_mask.png
          └── ...
    """

    # 1. 获取所有类别文件夹(如 benign, malignant)
    classes = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    classes.sort()

    # 2. 为类别创建索引并写入 class_indices.json
    class_indices = {cls_name: idx for idx, cls_name in enumerate(classes)}
    with open('class_indices.json', 'w', encoding='utf-8') as f:
        # json 中写入 "索引: 类名" 的映射，保持与原代码一致
        json.dump({idx: cls_name for cls_name, idx in class_indices.items()}, f, indent=1)

    # 3. 遍历每个类别文件夹，并生成 (image_path, mask_path, class_index) 元组
    dataset = []
    for cls_name in classes:
        cls_idx = class_indices[cls_name]
        cls_folder = os.path.join(root, cls_name)

        # 列出该类别文件夹中的所有文件
        file_list = os.listdir(cls_folder)
        file_list.sort()
        # 过滤出原图(不含 "_mask" 字样)
        images = [f for f in file_list if '_mask' not in f]

        for img_file in images:
            # 与原图对应的 mask 命名方式: "xxx.png" -> "xxx_mask.png"
            mask_file = img_file.split('.')[0] + '_mask.png'

            img_path = os.path.join(cls_folder, img_file)
            mask_path = os.path.join(cls_folder, mask_file)

            dataset.append((img_path, mask_path, cls_idx))

    return dataset

def make_dataset_udiat(root):
    classes = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    classes.sort()
    class_indices = {cls_name: idx for idx, cls_name in enumerate(classes)}
    with open('class_indices.json', 'w', encoding='utf-8') as f:
        # json 中写入 "索引: 类名" 的映射，保持与原代码一致
        json.dump({idx: cls_name for cls_name, idx in class_indices.items()}, f, indent=1)
    dataset = []
    for cls_name in classes:
        cls_idx = class_indices[cls_name]
        cls_folder = os.path.join(root, cls_name)
        frame_folder = os.path.join(cls_folder, 'frame')
        mask_folder = os.path.join(cls_folder, 'mask')
        # 列出该类别文件夹中的所有文件
        imgs_list = os.listdir(frame_folder)
        for img_file in imgs_list:
            img_path = os.path.join(frame_folder, img_file)
            mask_path = os.path.join(mask_folder, img_file)
            dataset.append((img_path, mask_path, cls_idx))
    return dataset




class ImageFolder_udiat(data.Dataset):
    def __init__(self, root, joint_transform=None, transform=None, target_transform=None, logger:logging.Logger = None):
        self.root  = root
        self.imgs = make_dataset_udiat(root)
        self.feature_extractor = FeatureExtractor(self.imgs, logger=logger)
        self.joint_transform = joint_transform
        self.transform = transform
        self.target_transform = target_transform


    def __getitem__(self, index):
        img_path, gt_path, label = self.imgs[index]
        img = Image.open(img_path).convert('RGB')
        target = Image.open(gt_path).convert('L')
        cla = label
        if self.joint_transform is not None:
            img, target = self.joint_transform(img, target)

        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        feature = self.feature_extractor.get_feature_by_path(img_path)
        feature = torch.tensor(feature, dtype=torch.float)
        return img, target, cla, feature

    def __len__(self):
        return len(self.imgs)
    #ori image Folder
# class ImageFolder(data.Dataset):
#     def __init__(self, root, joint_transform=None, transform=None, target_transform=None, logger:logging.Logger = None):
#         self.root  = root
#         self.imgs = make_dataset(root)
#         self.feature_extractor = FeatureExtractor(self.imgs, logger=logger)
#         self.joint_transform = joint_transform
#         self.transform = transform
#         self.target_transform = target_transform


#     def __getitem__(self, index):
#         img_path, gt_path, label = self.imgs[index]
#         img = Image.open(img_path).convert('RGB')
#         target = Image.open(gt_path).convert('L')
#         cla = label
#         if self.joint_transform is not None:
#             img, target = self.joint_transform(img, target)

#         if self.transform is not None:
#             img = self.transform(img)
#         if self.target_transform is not None:
#             target = self.target_transform(target)
#         feature = self.feature_extractor.get_feature_by_path(img_path)
#         feature = torch.tensor(feature, dtype=torch.float)
#         return img, target, cla, feature

#     def __len__(self):
#         return len(self.imgs)

class ImageFolder(data.Dataset):
    def __init__(self, root, joint_transform=None, transform=None, target_transform=None, logger:logging.Logger = None):
        self.root = root
        self.imgs = make_dataset(root)
        self.feature_extractor = FeatureExtractor(self.imgs, logger=logger)
        self.joint_transform = joint_transform
        self.transform = transform
        self.target_transform = target_transform

        # Store the filenames for later use
        self.image_paths = [img[0] for img in self.imgs]  # Extracting image paths

    def __getitem__(self, index):
        # 读取图像和掩膜
        img_path, gt_path, label = self.imgs[index]
        img = Image.open(img_path).convert('RGB')
        target = Image.open(gt_path).convert('L')
        cla = label

        # 联合变换
        if self.joint_transform is not None:
            img, target = self.joint_transform(img, target)

        # 单独变换
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)

        # 特征提取
        feature = self.feature_extractor.get_feature_by_path(img_path)
        feature = torch.tensor(feature, dtype=torch.float)

        # 返回五元组：img, target, cla, feature, index, image_path
        return img, target, cla, feature, index, img_path  # Added img_path here

    def __len__(self):
        return len(self.imgs)


class ImageFolder2(data.Dataset):
    def __init__(self, root, joint_transform=None, transform=None, target_transform=None):
        self.root  = root
        self.imgs = make_dataset(root)
        self.joint_transform = joint_transform
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index):
        img_path, gt_path = self.imgs[index]
        img = Image.open(img_path).convert('RGB')
        target = Image.open(gt_path).convert('L')
        if self.joint_transform is not None:
            img, target = self.joint_transform(img, target)

        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.imgs)



