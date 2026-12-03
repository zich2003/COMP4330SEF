import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .trainer_bn import BNTrainer


class TENTTrainer(BNTrainer):
    
    @torch.enable_grad()
    
    def adapt(self, target_loader) -> None:
        self.model.eval()
        
        total_loss = 0.0
        samples = 0
        
        for batch in target_loader:
            
            images = batch[0] if isinstance(batch, (tuple, list)) else batch
            images = images.to(self.device)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            outputs = self.model(images)
            logits = outputs[-1] if isinstance(outputs, (tuple, list)) else outputs
            logits = logits.float().reshape(images.size(0), -1)

            if logits.shape[1] == 1:
                log_probs = torch.cat((F.logsigmoid(-logits), F.logsigmoid(logits)), dim=1)
                
            elif logits.shape[1] == 2:
                log_probs = F.log_softmax(logits, dim=1)
                
            else:
                raise ValueError('TENTTrainer supports binary models with 1 or 2 logits.')
            
            loss = -(log_probs.exp() * log_probs).sum(1).mean()
            
            if not torch.isfinite(loss):
                raise RuntimeError('TENT entropy contains NaN/Inf.')
            
            loss.backward()
            
            self.optimizer.step()
            
            total_loss += loss.item() * images.size(0)
            samples += images.size(0)
            
        if samples == 0:
            raise ValueError('TENT requires non-empty target data.')
        
        print(f'TENT mean entropy: {total_loss / samples:.4f}')

    def fit(self, data_loaders, cfg, save=True):
        
        cfg = cfg or {}
        
        epochs = int(cfg.get('num_epochs', 1))
        
        lr = float(cfg.get('lr', 0.0001))
        
        if epochs < 1 or lr <= 0:
            raise ValueError('Require num_epochs >= 1 and lr > 0.')
        
        if cfg.get('pretrained_path'):
            state = torch.load(cfg['pretrained_path'], map_location=self.device, weights_only=True)
            self.source_model.load_state_dict(state, strict=True)
            
        self.model = copy.deepcopy(self.source_model)
        
        val_loader = data_loaders['val']['tgt']
        before, before_probs = self.evaluate(self.source_model, val_loader, 'Before TENT')

        self.model.eval().requires_grad_(False)
        
        params = []
        
        for layer in self.model.modules():
            
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.requires_grad_(True)
                layer.track_running_stats = False
                layer.running_mean = None
                layer.running_var = None
                params.extend(layer.parameters(recurse=False))
                
        if not params:
            raise ValueError('TENT requires affine BatchNorm layers, such as ResNet or DenseNet.')
        
        self.optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
        
        for epoch in range(epochs):
            print(f'Epoch {epoch + 1}/{epochs}')
            
            self.adapt(data_loaders['train']['tgt'])
            
        after, after_probs = self.evaluate(self.model, val_loader, 'After TENT')

        save_path = self.save_model('tent_model.pth') if save else None
        
        return {
                'before': before, 
                'after': after, 
                'before_probs': before_probs,
                'after_probs': after_probs, 
                'model': self.model, 
                'save_path': save_path
                }
