import copy
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from typing import List, Optional
from losses.dlc_loss import DANNLoss
from utils.mulititask_eval import eval_metrics
from sklearn.metrics import average_precision_score
import os

class ADVTrainer:
    def __init__(self, model, d_classifier, optimizer, criterion, scheduler, device = None):
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
        else:
            self.device = torch.device(device)
        
    
        self.model = model.to(self.device)  
        self.d_classifier = d_classifier
           
        self.criterion = criterion.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        
        self.use_bf16 = (
            self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        
        print(f'Is BF16 available: {self.use_bf16}')
    
    def train_one_epoch(self, dataloader: DataLoader, prog) -> dict:
        
        sur_train_loader = dataloader.get('sur_train')
        tgt_train_loader = dataloader.get('tgt_train')
        
        self.model.train()
        self.d_classifier.train()
        
        total_loss = 0.0
        sur_preds = []
        sur_labels = []
            
        source_iter = iter(sur_train_loader)
        target_iter = iter(tgt_train_loader)
        num_batches = min(len(sur_train_loader), len(tgt_train_loader))
            
        current_alpha = 2.0 / (1.0 + np.exp(-10 * prog)) - 1.0

        for _ in range(num_batches):
            
            src_imgs, src_labels = next(source_iter)
            tgt_imgs, _ = next(target_iter)

            src_imgs, src_labels, tgt_imgs = src_imgs.to(self.device), src_labels.to(self.device), tgt_imgs.to(self.device)
            self.optimizer.zero_grad()
            
            src_features, src_logits = self.model(src_imgs)
            tgt_features, _ = self.model(tgt_imgs)

            cls_loss = self.criterion_cls(src_logits, src_labels)
            domain_loss, domain_acc = DANNLoss(src_features, tgt_features, self.d_classifier, coeff=current_alpha)
            
            loss = cls_loss + domain_loss
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            running_domain_acc += domain_acc
            
        avg_loss = total_loss / len(dataloader)
        avg_dcls_acc = running_domain_acc / num_batches
        sur_train_score = eval_metrics(y_true = sur_labels, y_pred=sur_preds)
        
        return {
            'avg_loss': avg_loss,
            'roc_auc': sur_train_score,
            'avg_dcls_acc': avg_dcls_acc,
            'alpha': current_alpha
        }
    
        
    @torch.inference_mode()
    def validate(
        self,
        dataloader,
        task_names=None
    ):
        
        self.model.eval()

        results = {}

        for domain in ['sur', 'tgt']:

            loader = dataloader[domain]

            total_loss = 0.0
            total_samples = 0

            all_probs = []
            all_labels = []

            for images, labels in loader:

                images = images.to(self.device)
                labels = labels.to(self.device).float()

                # Forward
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.use_bf16
                ):
                    _, logits = self.model(images)

                logits = logits.float()

                # Binary output: [B, 1] -> [B]
                if logits.ndim == 2 and logits.shape[1] == 1:
                    logits = logits.squeeze(1)

                if labels.ndim == 2 and labels.shape[1] == 1:
                    labels = labels.squeeze(1)

                # Loss
                loss = self.criterion(logits, labels)

                if not torch.isfinite(loss):
                    raise RuntimeError("Validation loss contains NaN/Inf.")

                total_loss += loss.item() * images.size(0)
                total_samples += images.size(0)

                # Predictions
                probs = torch.sigmoid(logits)

                all_probs.append(probs.cpu())
                all_labels.append(labels.cpu())

            # Convert to NumPy
            val_probs = torch.cat(all_probs, dim=0).numpy()
            val_labels = torch.cat(all_labels, dim=0).numpy()

            # ROC-AUC
            val_score = eval_metrics(
                val_labels,
                val_probs,
                task_names=task_names
            )

            if isinstance(val_score, dict):
                val_auc = np.nanmean(list(val_score.values()))
            else:
                val_auc = val_score

            # Average Precision
            val_ap = average_precision_score(
                val_labels,
                val_probs
            )

            results[domain] = {
                'avg_loss': total_loss / total_samples,
                'roc_auc': val_auc,
                'ap': val_ap
            }

        return results
    
    def fit(self, data_loaders: dict, cfg: dict):

        num_epochs = cfg.get('num_epochs', 5)
        task_names = cfg.get('task_names', None)
        pretrained_path = cfg.get('pretrained_path')
        patience = cfg.get('patience', 5)

        # --------------------------------------------------
        # Load Pretrained Weights
        # --------------------------------------------------

        if pretrained_path:

            state_dict = torch.load(
                pretrained_path,
                map_location=self.device
            )

            filtered_state_dict = {
                k: v for k, v in state_dict.items()
                if not k.startswith("classifier")
            }

            self.model.load_state_dict(
                filtered_state_dict,
                strict=False
            )

            print("Successfully loaded pretrained weights.")


        print('=' * 20 + ' CHECK CONFIG ' + '=' * 20)
        print(f"Device:       {self.device}")
        print(f"Model:        {self.model.__class__.__name__}")
        print(f"Criterion:    {self.criterion.__class__.__name__}")
        print(f"Optimizer:    {self.optimizer.__class__.__name__}")
        print(f"Scheduler:    {self.scheduler.__class__.__name__ if self.scheduler else 'None'}")
        print(f"Selection:    Target Validation AP")
        print(f"Patience:     {patience}")
        print('=' * 54)

        best_ap = -float('inf')
        best_model_weight = None
        counter = 0

        # --------------------------------------------------
        # Training Loop
        # --------------------------------------------------

        print('=' * 20 + ' START TRAINING ' + '=' * 20)

        for epoch in range(1, num_epochs + 1):

            # Training
            train_metrics = self.train_one_epoch(
                dataloader=data_loaders['train'],
                task_names=task_names
            )

            # Validation: Source + Target
            val_metrics = self.validate(
                dataloader=data_loaders['val'],
                task_names=task_names
            )

            sur_metrics = val_metrics['sur']
            tgt_metrics = val_metrics['tgt']

            train_loss = train_metrics['avg_loss']
            dcls_acc =  train_metrics['avg_dcls_acc']
            alpha = train_metrics['alpha']
            
            sur_ap = sur_metrics['ap']
            tgt_ap = tgt_metrics['ap']

            # --------------------------------------------------
            # Scheduler
            # --------------------------------------------------

            if self.scheduler is not None:

                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    self.scheduler.step(tgt_metrics['avg_loss'])

                else:
                    self.scheduler.step()

            # --------------------------------------------------
            # Model Selection: Target AP
            # --------------------------------------------------

            if np.isfinite(tgt_ap) and tgt_ap > best_ap:

                best_ap = tgt_ap
                best_model_weight = copy.deepcopy(
                    self.model.state_dict()
                )

                best_sur_ap = sur_ap
                counter = 0

            else:
                counter += 1

            # --------------------------------------------------
            # Logging
            # --------------------------------------------------

            print(
                f"Epoch {epoch:02d}/{num_epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Sur AP: {sur_ap:.4f} | "
                f"Tgt AP: {tgt_ap:.4f} | "
                f"Tgt AUC: {tgt_metrics['roc_auc']:.4f}"
                f''
                f'Domain Classifier Acc: {dcls_acc}'
                f"Alpha: {alpha:.4f}"
            )

            # Early Stopping
            if counter >= patience:

                print(
                    f"Early stopping at epoch {epoch}. "
                    f"Best Target AP: {best_ap:.4f}"
                )

                break

        # --------------------------------------------------
        # Save Best Model
        # --------------------------------------------------

        if best_model_weight is None:
            raise RuntimeError(
                "Training failed: no valid Target Validation AP."
            )

        self.model.load_state_dict(best_model_weight)

        save_dir = cfg.get('save_dir', './checkpoints')
        expt_name = cfg.get('expt_name', 'experiment')

        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(
            save_dir,
            f"{self.model.__class__.__name__}_{expt_name}.pth"
        )

        torch.save(best_model_weight, save_path)

        print('=' * 54)
        print(f"Best Target AP: {best_ap:.4f}")
        print(f"Source AP at Best Checkpoint: {best_sur_ap:.4f}")
        print(f"Model saved to: {save_path}")
        print("Training Complete.")

        return {
            'best_target_ap': best_ap,
            'best_source_ap': best_sur_ap,
            'save_path': save_path
        }