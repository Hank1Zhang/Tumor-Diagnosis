import math
import os
import random
import numpy as np
import torch
from sklearn.model_selection import KFold
from torch import optim
from torch.autograd import Variable
from joint_transforms import *
from torchvision import transforms
from datasets_test13 import ImageFolder                        #zhk改test
from torch.utils.data import DataLoader,SubsetRandomSampler
import torch.nn as nn
from utils import DiceLoss, dice_coef, AutomaticWeightedLoss, \
    AutoWeightedLoss, AutoLoss, metric_seg, cmp_3, metric_seg_1
import torch.backends.cudnn as cudnn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from MyModel_test10 import MyModel as MyModel            #zhk改test
import logging
from sklearn.metrics import roc_auc_score
from earlystop import EarlyStopping
import torch.nn.functional as F
from pca_features_test10 import MethodBShapePCA          #zhk改test

def test_and_save_predictions(model, fusion_module, test_loader, save_csv_path, device):
    model.eval()
    predictions = []
    
    with torch.no_grad():
        for i, (input, target, label, features, indices, img_paths) in enumerate(test_loader):
            # Perform inference
            input = input.to(device)
            target = target.to(device)
            label = label.long().to(device)
            features = features.to(device)

            # Get model predictions (classification and segmentation)
            p_deep, p_seg = model(input, features)

            # Apply fusion module
            p_final, alpha = fusion_module(p_deep, p_deep)  # We can use p_deep for both since fusion is based on classification

            # Get the predicted class labels (argmax for classification)
            p_deep_label = torch.argmax(p_deep, dim=1).cpu().numpy()  # The class predictions from deep model
            p_final_label = torch.argmax(p_final, dim=1).cpu().numpy()  # The class predictions after fusion

            # Save the predictions to the list
            for idx in range(len(input)):
                image_name = img_paths[idx].split('/')[-1]  # Extract the actual filename from the image path
                predictions.append({
                    'Image Name': image_name,
                    'Predicted Class (p_deep)': p_deep_label[idx],
                    'Predicted Class (p_final)': p_final_label[idx]
                })

    # Write the predictions to CSV
    with open(save_csv_path, mode='w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['Image Name', 'Predicted Class (p_deep)', 'Predicted Class (p_final)'])
        writer.writeheader()
        for prediction in predictions:
            writer.writerow(prediction)

    print(f"Predictions saved to {save_csv_path}")


class FusionModule(nn.Module):
    def __init__(self):
        super(FusionModule, self).__init__()
        self.raw_alpha = nn.Parameter(torch.tensor(0.0))  # 标量参数，训练优化

    def forward(self, p_deep, p_shape):
        alpha = torch.sigmoid(self.raw_alpha)  # 映射到0~1
        p_final = alpha * p_deep + (1 - alpha) * p_shape
        return p_final, alpha




# 设置 logging
logging.basicConfig(filename="log.txt", level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger()

train_path = "D:\\1.dataset\\16.BenignMagDiagnosis"
#train_path ="/content/drive/MyDrive/10.BUS/merged_BUSI/merged_BUSI"

joint_transforms=Compose([
    Resize((256,256)),
    RandomHorizontallyFlip(0.6),
    RandomRotate(30),
    RandomVerticalFlip(0.6)
    ])

val_transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor(),
    transforms.Normalize([0.3302, 0.3302, 0.3302], [0.2231, 0.2231, 0.2231])
])

# ,
#     transforms.Normalize([0.248, 0.248, 0.248], [0.151, 0.151, 0.151])

transform = transforms.Compose([
    transforms.ToTensor(),
     transforms.Normalize([0.3302, 0.3302, 0.3302], [0.2231, 0.2231, 0.2231])
])

# ,
#     transforms.Normalize([0.248, 0.248, 0.248], [0.151, 0.151, 0.151])

#transforms.Normalize([0.330, 0.330, 0.330], [0.204, 0.204, 0.204])

target_transform = transforms.ToTensor()
val_target_transform = transforms.Compose([transforms.Resize((256,256)), transforms.ToTensor()])  #transforms.Resize((256,256)),

import csv
def main():
    train_path = "D:\\1.dataset\\16.BenignMagDiagnosis"
    train_set = ImageFolder(train_path, joint_transforms, transform, target_transform, logger=logger)
    test_set = ImageFolder(train_path, None, val_transform, val_target_transform, logger=logger)

    cv = KFold(n_splits=5, random_state=42, shuffle=True)




    for fold, (train_idx, test_idx) in enumerate(cv.split(train_set), 1):
        print(f"\nCross validation fold {fold}")

        # Data loading
        train_sampler = SubsetRandomSampler(train_idx)
        test_sampler = SubsetRandomSampler(test_idx)

        train_loader = DataLoader(train_set, batch_size=8, sampler=train_sampler, shuffle=False)
        val_loader = DataLoader(test_set, batch_size=4, sampler=test_sampler, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=4, sampler=test_sampler, shuffle=False)

        # Method B initialization
        method_b = MethodBShapePCA(train_path)
        method_b.preprocess_and_extract_features()
        method_b.train(train_indices=train_idx, test_indices=test_idx)
        p_b_train = method_b.predict_by_indices(train_idx)
        p_b_test = method_b.predict_by_indices(test_idx)

        # Model and fusion module initialization
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        net = MyModel().to(device)
        fusion_module = FusionModule().to(device)

        # Train model
        train_loss_val, val_loss_val, pre_ji_val, pre_dice_val, hd95_val, asd_val, pre_class_acc_val, pre_val, recall_val, f1_val, auc_val = train(
            net, fusion_module, method_b, train_loader, val_loader, test_loader,
            fold, num_epochs=90, device=device,  # 这里将 epoch 设置为 90
            p_b_train=p_b_train, p_b_test=p_b_test,
            train_idx=train_idx, test_idx=test_idx
        )


        # After training, make predictions and save them to CSV
        test_predictions_path = f"test_predictions_fold_{fold}.csv"
        test_and_save_predictions(net, fusion_module, test_loader, test_predictions_path, device)

        torch.cuda.empty_cache()


def save_test_classification_to_csv(model, test_loader, csv_file_path, device, fusion_module):
    model.eval()
    predictions = []
    
    with torch.no_grad():
        for i, (input, target, label, features, indices, img_paths) in enumerate(test_loader):
            input = input.to(device)
            target = target.to(device)
            label = label.long().to(device)
            features = features.to(device)

            # Get model predictions (classification and segmentation)
            p_deep, _ = model(input, features)  # We only need the classification output
            p_deep = torch.argmax(p_deep, dim=1)  # Predicted class label from model

            # Get method B predictions (using p_b_test for testing)
            p_shape = torch.tensor(p_b_test[indices], device=device, dtype=p_deep.dtype)

            # Fuse the results using FusionModule
            p_final, _ = fusion_module(p_deep, p_shape)

            # Convert the predicted class labels to a numpy array
            p_deep = p_deep.cpu().numpy()
            p_shape = p_shape.cpu().numpy()
            p_final = torch.argmax(p_final, dim=1).cpu().numpy()

            # Save predictions to a list of dictionaries
            for idx in range(len(input)):
                image_name = img_paths[idx].split('/')[-1]  # Extract the actual filename from the image path
                
                predictions.append({
                    'Image Name': image_name,  # Use the real image name
                    'Predicted Class (Deep)': p_deep[idx],
                    'Predicted Class (Shape)': p_shape[idx],
                    'Predicted Class (Fusion)': p_final[idx]
                })

    # Write the predictions to CSV
    with open(csv_file_path, mode='w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['Image Name', 'Predicted Class (Deep)', 'Predicted Class (Shape)', 'Predicted Class (Fusion)'])
        writer.writeheader()
        for prediction in predictions:
            writer.writerow(prediction)

    print(f"Predictions for fold saved to {csv_file_path}")

class AvgMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
def train(model, fusion_module, method_b,
          train_loader, val_loader, test_loader,
          fold, num_epochs, device,
          p_b_train=None, p_b_test=None,
          train_idx=None, test_idx=None):

    # —— 构造「全局idx → p_b_train 行号」映射 ——  
    # p_b_train.shape[0] == len(train_idx)
    if p_b_train is not None and train_idx is not None:
        pos_map = {orig: pos for pos, orig in enumerate(train_idx)}

    # 初始化度量工具
    avg_train_loss = AvgMeter()
    avg_train_dice = AvgMeter()
    avg_train_ji   = AvgMeter()

    bce_logit = DiceLoss().cuda()
    bc_class  = nn.CrossEntropyLoss().cuda()
    awl       = AutomaticWeightedLoss().cuda()

    # 为 LR 调度准备
    params    = [p for p in model.parameters() if p.requires_grad] + [awl.params]
    optimizer = optim.Adam(params, lr=1e-4, weight_decay=1e-4)
    lf        = lambda x: ((1 + math.cos(x * math.pi / num_epochs)) / 2) * (1 - 0.1) + 0.1
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

    # 早停、保存路径等
    save_dir = './Result/pth'
    os.makedirs(save_dir, exist_ok=True)
    save_path = f'{save_dir}/Train_{fold}_folder_model.pth'
    early_stopping = EarlyStopping(patience=10, verbose=False, path=save_path, mode='max')

    # 记录曲线数据
    train_loss_pic, val_loss_pic = [], []
    train_dice_pic, val_dice_pic = [], []
    train_ji_pic,   val_ji_pic   = [], []

    for epoch in range(num_epochs):
        model.train()
        avg_train_loss.reset(); avg_train_dice.reset(); avg_train_ji.reset()

        for step, batch in enumerate(train_loader):
            # 假设 Dataset __getitem__ 返回 (images, masks, labels, features, idx)
            images, masks, labels, features, indices, img_paths = batch

            images   = images.to(device)
            masks    = masks.to(device)
            labels   = labels.to(device)
            features = features.to(device)

            optimizer.zero_grad()
            class_logits, seg_logits = model(images, features)

            # —— 根据 batch 中的全局 idx，取出对应的 p_b_train ——  
            if p_b_train is not None:
                # indices 是 Tensor of shape [batch_size], 取出对应行号
                positions = [pos_map[int(i)] for i in indices]
                p_b_batch = torch.tensor(p_b_train[positions], 
                                        device=device, 
                                        dtype=class_logits.dtype)
            else:
                p_b_batch = torch.zeros_like(class_logits)

            # —— 融合 A/B 输出 ——  
            fused_output, alpha = fusion_module(class_logits, p_b_batch)

            # —— 损失计算 & 反向传播 ——  
            seg_loss   = bce_logit(seg_logits, masks)
            class_loss = bc_class(fused_output, labels)
            loss       = awl(seg_loss, class_loss)
            dc, jc     = metric_seg_1(seg_logits, masks)

            loss.backward()
            optimizer.step()

            # —— 更新训练指标 ——  
            avg_train_loss.update(loss.item(), images.size(0))
            avg_train_dice.update(dc, images.size(0))
            avg_train_ji.update(jc, images.size(0))

        # —— epoch 结束，记录曲线数据 ——  
        train_loss_pic.append(avg_train_loss.avg)
        train_dice_pic.append(avg_train_dice.avg)
        train_ji_pic.append(avg_train_ji.avg)

        # —— 验证集评估 —— 只在每个epoch结束后调用一次
        avg_val_loss, seg_dice, ji, hd95, asd, class_acc, pre, recall, f1score = validate(model, val_loader)
        val_loss_pic.append(avg_val_loss)
        val_dice_pic.append(seg_dice)
        val_ji_pic.append(ji)

        # 打印并 early stopping
        score = 0.7 * seg_dice + 0.3 * class_acc
        #score = class_acc
        print(f'Epoch {epoch+1}/{num_epochs} — TrainLoss: {avg_train_loss.avg:.4f}, '
              f'ValLoss: {avg_val_loss:.4f}, Acc: {class_acc:.2%}, Dice: {seg_dice:.2%}, JA: {ji:.2%}')
        if early_stopping(score, model):
            break

        scheduler.step()

    # —— 测试集评估 & 曲线保存略 ——  
    # 修改：解包 test() 返回的 15 个值
    pre_ji, pre_dice, hd95, asd, pre_class_acc, pre, recall, f1, auc, pre_seg_ji, pre_seg_dice, pre_seg_hd95, pre_seg_asd, pre_class_accuracy, pre_class_precision, pre_class_recall, pre_class_f1 = test(save_path, model, test_loader, fold)

    # # 现在可以使用所有的指标：
    # print(f"Test Result (Fusioned):")
    # print(f"Jaccard: {pre_ji:.2%}, Dice: {pre_dice:.2%}, HD95: {hd95:.2f}, ASD: {asd:.2f}")
    # print(f"Class Accuracy: {pre_class_acc:.2%}, Precision: {pre_class_precision:.2%}, Recall: {pre_class_recall:.2%}, F1-Score: {pre_class_f1:.2%}, AUC: {auc:.2%}")

    print(f"Test Result (Before Fusion):")
    print(f"Segmentation Jaccard: {pre_seg_ji:.2%}, Dice: {pre_seg_dice:.2%}, HD95: {pre_seg_hd95:.2f}, ASD: {pre_seg_asd:.2f}")
    print(f"Classification Accuracy: {pre_class_accuracy:.2%}, Precision: {pre_class_precision:.2%}, Recall: {pre_class_recall:.2%}, F1-Score: {pre_class_f1:.2%}")

    # 返回训练和验证结果
    return (avg_train_loss.avg, avg_val_loss, 
            pre_ji, pre_dice, hd95, asd, pre_class_acc, pre, recall, f1, auc)
# 更新 validate 函数
def validate(model, val_loader):
    losses = AvgMeter()
    avg_val_dice = AvgMeter()
    avg_val_jc = AvgMeter()
    avg_val_hd = AvgMeter()
    avg_val_asd = AvgMeter()

    bce_logit = DiceLoss().cuda()
    class_logit = nn.CrossEntropyLoss().cuda()

    val_preds = []
    val_trues = []

    model.eval()

    with torch.no_grad():
        torch.cuda.empty_cache()
        for i, (input, target, label, features, _, img_paths) in enumerate(val_loader):  # Unpack the 6 elements
            input = input.cuda()
            target = target.cuda()
            label = label.long().cuda()  # Ensure label is LongTensor
            features = features.cuda()

            pre_class, output = model(input, features)

            seg_loss = bce_logit(output, target)
            class_loss = class_logit(pre_class, label)
            loss = 0.5 * seg_loss + 0.5 * class_loss

            dc, jc, hdc, asdc = metric_seg(output, target)

            avg_val_dice.update(dc, input.size(0))
            avg_val_jc.update(jc, input.size(0))
            avg_val_hd.update(hdc, input.size(0))
            avg_val_asd.update(asdc, input.size(0))

            predict_class = torch.argmax(pre_class, dim=1)  # No need for sigmoid
            val_preds.extend(predict_class.detach().cpu().numpy())
            val_trues.extend(label.detach().cpu().numpy())

            losses.update(loss.item(), input.size(0))

    val_loss = losses.avg

    sklearn_accuracy = accuracy_score(val_trues, val_preds)
    sklearn_precision = precision_score(val_trues, val_preds, average='weighted')
    sklearn_recall = recall_score(val_trues, val_preds, average='macro')
    sklearn_f1 = f1_score(val_trues, val_preds, average='weighted')

    return val_loss, np.around(avg_val_dice.avg, 3), np.around(avg_val_jc.avg, 3), \
           np.around(avg_val_hd.avg, 3), np.around(avg_val_asd.avg, 3), \
           sklearn_accuracy, sklearn_precision, sklearn_recall, sklearn_f1

def test(save_path, model, test_loader, fold):
    JI = []
    Dices = []
    test_preds = []
    test_trues = []
    test_probs = []  # Store classification probabilities for AUC
    HD95_1 = []
    ASD_1 = []

    # Saving the results before fusion
    pre_class_preds = []  # Saving class predictions before fusion
    pre_seg_preds = []    # Saving segmentation predictions before fusion

    weights_path = save_path
    assert os.path.exists(weights_path), f"file: '{weights_path}' does not exist."
    model.load_state_dict(torch.load(weights_path))

    model.eval()
    with torch.no_grad():
        print("Testing started...")
        for i, (input, target, label, features, _, img_paths) in enumerate(test_loader):  # Unpack 6 elements
            image = Variable(input).cuda()
            target = Variable(target).cuda()
            label = Variable(label).long().cuda()  # Ensure label is long
            features = Variable(features).cuda()

            pro_class, pro_seg = model(image, features)

            # Take softmax probabilities and store the probability for class 1
            pro_class_softmax = torch.softmax(pro_class, dim=1)
            positive_probs = pro_class_softmax[:, 1]
            test_probs.extend(positive_probs.detach().cpu().numpy())

            predict_class = torch.argmax(pro_class, dim=1)
            test_preds.extend(predict_class.detach().cpu().numpy())
            test_trues.extend(label.detach().cpu().numpy())

            # Save the class and segmentation predictions before fusion
            pre_class_preds.extend(predict_class.detach().cpu().numpy())  # Save class predictions
            pre_seg_preds.extend(pro_seg.detach().cpu().numpy())  # Save segmentation predictions

            batch_size = image.size(0)

            for j in range(batch_size):
                mask = target[j].cpu()
                pred_mask = pro_seg[j].cpu()

                mask = mask.squeeze(0) if mask.dim() == 3 else mask
                pred_mask = pred_mask.squeeze(0) if pred_mask.dim() == 3 else pred_mask

                pred_mask_sigmoid = torch.sigmoid(pred_mask)

                pro = np.array(pred_mask_sigmoid)
                tgt = np.array(mask)

                pro = (pro >= 0.5).astype(np.uint8)
                tgt = (tgt >= 0.5).astype(np.uint8)

                TP = float(np.sum(np.logical_and(pro == 1, tgt == 1)))
                TN = float(np.sum(np.logical_and(pro == 0, tgt == 0)))
                FP = float(np.sum(np.logical_and(pro == 1, tgt == 0)))
                FN = float(np.sum(np.logical_and(pro == 0, tgt == 1)))

                JA = TP / ((TP + FN + FP) + 1e-5)
                DI = 2 * TP / ((2 * TP + FN + FP) + 1e-5)

                Dices.append(DI)
                JI.append(JA)

                hd95, asd = cmp_3(pro, tgt)
                HD95_1.append(hd95)
                ASD_1.append(asd)

    sklearn_accuracy = accuracy_score(test_trues, test_preds)
    sklearn_precision = precision_score(test_trues, test_preds, average='weighted')
    sklearn_recall = recall_score(test_trues, test_preds, average='macro')
    sklearn_f1 = f1_score(test_trues, test_preds, average='weighted')

    try:
        sklearn_auc = roc_auc_score(test_trues, test_probs)
    except:
        sklearn_auc = float('nan')

    # Print results before fusion
    print(f"Test Result (Before Fusion):")
    print(f"Segmentation Jaccard: {np.mean(JI):.2%}, Dice: {np.mean(Dices):.2%}, HD95: {np.mean(HD95_1):.2f}, ASD: {np.mean(ASD_1):.2f}")
    print(f"Classification Accuracy: {sklearn_accuracy:.2%}, Precision: {sklearn_precision:.2%}, Recall: {sklearn_recall:.2%}, F1-Score: {sklearn_f1:.2%}")

    # Calculate results for class predictions and segmentation before fusion
    pre_class_accuracy = accuracy_score(test_trues, pre_class_preds)
    pre_class_precision = precision_score(test_trues, pre_class_preds, average='weighted')
    pre_class_recall = recall_score(test_trues, pre_class_preds, average='macro')
    pre_class_f1 = f1_score(test_trues, pre_class_preds, average='weighted')

    pre_seg_dice = np.mean(Dices)
    pre_seg_ji = np.mean(JI)
    pre_seg_hd95 = np.mean(HD95_1)
    pre_seg_asd = np.mean(ASD_1)

    print("Returning test results...")
    return (
        np.around(np.mean(JI), 3),
        np.around(np.mean(Dices), 3),
        np.around(np.mean(HD95_1), 3),
        np.around(np.mean(ASD_1), 3),
        sklearn_accuracy,
        sklearn_precision,
        sklearn_recall,
        sklearn_f1,
        sklearn_auc,
        pre_seg_ji, pre_seg_dice, pre_seg_hd95, pre_seg_asd,  # Segmentation results before fusion
        pre_class_accuracy, pre_class_precision, pre_class_recall, pre_class_f1  # Classification results before fusion
    )

if __name__ == "__main__":
    seed = 2
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    main()
