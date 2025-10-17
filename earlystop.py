import torch
import logging

class EarlyStopping:
    def __init__(self, mode='max', patience=10, delta=0, verbose=False, path='checkpoint.pth'):
        """
        初始化早停条件
        :param mode: 指定优化方向（'max'表示分数越高越好，'min'表示分数越低越好）
        :param patience: 当验证集性能在patience个epoch内没有改善时，提前停止
        :param delta: 性能改善的最小值，如果改善值小于delta，认为没有改善
        :param verbose: 是否打印早停信息
        :param path: 保存最好的模型路径
        """
        self.mode = mode
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.path = path
        self.best_score = None
        self.epochs_without_improvement = 0
        self.best_model = None

        if self.mode not in ['max', 'min']:
            raise ValueError("mode should be 'max' or 'min'")

    def __call__(self, score, model):
        """
        每一轮训练后调用，检查验证集性能是否有改善
        :param score: 当前epoch的验证集分数（如youden_index或loss）
        :param model: 当前的模型
        :return: 是否应该停止训练
        """
        if self.best_score is None:
            self.best_score = score
            self.best_model = model.state_dict()
        else:
            improvement = False

            if self.mode == 'max':
                improvement = score > self.best_score + self.delta
            elif self.mode == 'min':
                improvement = score < self.best_score - self.delta

            if improvement:
                self.best_score = score
                self.epochs_without_improvement = 0
                self.best_model = model.state_dict()
            else:
                self.epochs_without_improvement += 1

                if self.epochs_without_improvement >= self.patience:
                    if self.verbose:
                        logging.info(f"Early stopping triggered after {self.patience} epochs without improvement.")
                    if self.best_model is not None:
                        self.save_checkpoint()
                    return True  # 停止训练

        return False

    def save_checkpoint(self):
        """保存模型的检查点"""
        if self.verbose:
            logging.info(f"Best model saved with score: {self.best_score}")
        torch.save(self.best_model, self.path)
