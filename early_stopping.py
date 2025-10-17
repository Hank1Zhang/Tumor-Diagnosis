import torch
import logging

class EarlyStopping:
    def __init__(self, mode='max', patience=10, delta=0, verbose=False, path='checkpoint.pth'):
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
                    return True

        return False

    def save_checkpoint(self):
        if self.verbose:
            logging.info(f"Best model saved with score: {self.best_score}")
        torch.save(self.best_model, self.path)
