import sys
import os

from torch_geometric.loader import DataLoader
from torch.amp.grad_scaler import GradScaler

import torch
import numpy as np
from sklearn.metrics import roc_auc_score
import copy

class FullySupervisedTrainer:
    def __init__(self,model, optimizer, criterion, scheduler, device = None):
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        
        self.grad_scaler = GradScaler(self.device)
        
    def train_one_epoch(self, dataloader: DataLoader) -> dict:
        self.model.train()
        
        total_loss = 0.0
        task_preds = []
        task_labels = []

        
        for images, labels in dataloader:
            
            images = images.to(self.device)
            labels = labels.to(self.device).float()

            self.optimizer.zero_grad()
            
            with torch.autocast(device_type=self.device.type, dtype=torch.float16,enabled=True):
                _ , logits = self.model(images)
                logits = logits.squeeze(-1)
                loss = self.criterion(logits, labels)
            
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
            
            total_loss += loss.item()
            
            probs = torch.sigmoid(logits)
            task_preds.append(probs.detach().cpu())
            task_labels.append(labels.cpu())
            
        all_preds = torch.cat(task_preds, dim=0).numpy()
        all_targets = torch.cat(task_labels, dim=0).numpy()
        
        train_auc = roc_auc_score(all_targets, all_preds)
        avg_loss = total_loss / len(dataloader)
        
        return {
            'avg_loss': avg_loss,
            'roc_auc': train_auc
        }
        
    @torch.inference_mode()
    def validate(self, dataloader:DataLoader):
        
        total_loss = 0.0
        self.model.eval()
        
        task_preds = []
        task_labels = []
                
        
        for images, labels in dataloader:
            
            images = images.to(self.device)
            labels = labels.to(self.device).float()
            
            with torch.no_grad():
                
                with torch.amp.autocast(self.device.type):         
                    _, logits = self.model(images) 
                    logits = logits.squeeze(-1)
                
            loss = self.criterion(logits, labels)
            
            total_loss += loss.item()
            
            task_preds.append(logits.detach().cpu())
            task_labels.append(labels.cpu())
        
        val_logits = torch.concat(task_preds, dim=0).numpy()
        val_labels = torch.concat(task_labels,dim=0).numpy()
        
        print('all_pred: ', val_logits.shape)
        val_pr_auc = roc_auc_score(val_labels,val_logits)
        
        avg_loss = total_loss / len(dataloader)
        
        return {
            'avg_loss': avg_loss,
            'roc_auc': val_pr_auc
        }
    
    def fit(self, data_loaders: dict, cfg: dict):
        
        num_epochs = cfg.get('num_epochs', 5)
        
        best_model_weight = copy.deepcopy(self.model.state_dict())
        best_auc = 0.0
        patient = 5
        
        print('=' * 20 + ' CHECK CONFIG ' + '=' * 20)
        print(f"Device:       {self.device}")
        print(f"Model:        {self.model.__class__.__name__}")
        print(f"Criterion:    {self.criterion.__class__.__name__}")
        print(f"Optimizer:    {self.optimizer.__class__.__name__}")
        print(f"Scheduler:    {self.scheduler.__class__.__name__ if getattr(self, 'scheduler', None) else 'None'}")
        print('=' * 54)
        
        print('=' * 20 + ' START TRIANING ' + '=' * 20)
        
        for epoch in range(1, num_epochs + 1):
            
            train_metrics = self.train_one_epoch(dataloader=data_loaders["train"])
            val_metrics = self.validate(dataloader=data_loaders["val"])

            if self.scheduler is not None:
                
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['avg_loss'])
                else:
                    self.scheduler.step()

            train_auc = train_metrics.get("roc_auc", np.nan)
            val_auc = val_metrics.get("roc_auc", np.nan)

            if val_auc > best_auc:
                best_model_weight = copy.deepcopy(self.model.state_dict())
                best_auc = val_auc
                patient = 5
            else:
                patient -= 1
            
            if patient == 0:
                print(
                    f"Early stopping triggered at epoch {epoch}. Best Val AUC: {best_auc:.4f}"
                )
                break

            print(
                f"Epoch {epoch:02d}/{num_epochs:02d} | "
                f"Train Loss {train_metrics['avg_loss']:.4f} | Val Loss {val_metrics['avg_loss']:.4f} | "
                f"ROC-AUC: Train: {train_auc:.4f} | Val: {val_auc:.4f} | "
            )
        
        saved_path = cfg.get('save_dir')
        print( f"Best ROC-AUC: {best_auc}")
        self.model.load_state_dict(best_model_weight)
        os.makedirs(saved_path, exist_ok=True)
        
        torch.save(best_model_weight, os.path.join(saved_path, f'{self.model.__class__.__name__}_tu_bound.pth'))
        print(f'Model weights has saved to {saved_path}')
        print('Training Complete')
            
                
          