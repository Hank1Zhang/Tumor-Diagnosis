import json
import os
import torch.utils.data as data
from PIL import Image
import logging
from feature_extractor import FeatureExtractor
import torch




def make_dataset_old(root):
    img_num_class = [cla for cla in os.listdir(os.path.join(root, 'imgs'))
                 if os.path.isdir(os.path.join(root, 'imgs', cla))]

    img_num_class.sort()


    class_indices = dict((k, v) for v, k in enumerate(img_num_class))
    
    json_str = json.dumps(dict((val, key) for key, val in class_indices.items()), indent=1)
    with open('class_indices.json', 'w') as json_file:
        json_file.write(json_str)

    image_class1 = class_indices['benign']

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


    classes = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    classes.sort()


    class_indices = {cls_name: idx for idx, cls_name in enumerate(classes)}
    with open('class_indices.json', 'w', encoding='utf-8') as f:

        json.dump({idx: cls_name for cls_name, idx in class_indices.items()}, f, indent=1)


    dataset = []
    for cls_name in classes:
        cls_idx = class_indices[cls_name]
        cls_folder = os.path.join(root, cls_name)


        file_list = os.listdir(cls_folder)
        file_list.sort()

        images = [f for f in file_list if '_mask' not in f]

        for img_file in images:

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

        json.dump({idx: cls_name for cls_name, idx in class_indices.items()}, f, indent=1)
    dataset = []
    for cls_name in classes:
        cls_idx = class_indices[cls_name]
        cls_folder = os.path.join(root, cls_name)
        frame_folder = os.path.join(cls_folder, 'frame')
        mask_folder = os.path.join(cls_folder, 'mask')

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


class ImageFolder(data.Dataset):
    def __init__(self, root, joint_transform=None, transform=None, target_transform=None, logger:logging.Logger = None):
        self.root = root
        self.imgs = make_dataset(root)
        self.feature_extractor = FeatureExtractor(self.imgs, logger=logger)
        self.joint_transform = joint_transform
        self.transform = transform
        self.target_transform = target_transform

        self.image_paths = [img[0] for img in self.imgs]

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

        return img, target, cla, feature, index, img_path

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



