import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .trainer_bn import BNTrainer

class EATATrainer(BNTrainer):

    def log_probs(self, images):
        outputs = self.model(images)
        logits = outputs[-1] if isinstance(outputs, (tuple, list)) else outputs
        logits = logits.float().reshape(images.size(0), -1)
        
        if logits.shape[1] == 1:
            return torch.cat((F.logsigmoid(-logits), F.logsigmoid(logits)), dim=1)
        
        if logits.shape[1] == 2:
            return F.log_softmax(logits, dim=1)
        
        raise ValueError('EATA supports binary models with 1 or 2 logits.')

    @torch.enable_grad()
    def estimate_fisher(self, loader, max_samples=2000):
  
        self.model.eval()
        
        diagonal = {name: torch.zeros_like(p) for name, p in self.params.items()}

        count = 0
        
        for batch in loader:
            images = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(self.device)
            
            for sample in images:
                if count >= max_samples:
                    break
                
                self.model.zero_grad(set_to_none=True)
                
                log_probs = self.log_probs(sample.unsqueeze(0))
                
                F.nll_loss(log_probs, log_probs.detach().argmax(1)).backward()
                
                for name, parameter in self.params.items():
                    
                    if parameter.grad is not None:
                        diagonal[name].add_(parameter.grad.detach().square())
                        
                count += 1
                
            if count >= max_samples:
                break
            
        if count == 0:
            raise ValueError('Fisher estimation requires non-empty source data.')
        
        self.fishers = {
            name: (value / count, self.params[name].detach().clone()) for name, value in diagonal.items()
        }
        
        self.model.zero_grad(set_to_none=True)

    @torch.enable_grad()
    def adapt(self, target_loader) -> None:
        self.model.eval()

        for module in self.model.modules():
            
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.train()
                
        selected = 0
        
        for batch in target_loader:
            images = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(self.device)
            
            self.optimizer.zero_grad(set_to_none=True)
            log_probs = self.log_probs(images)
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(1)

            keep = torch.isfinite(entropy) & (entropy < self.e_margin)
            if self.current_probs is not None:
                similarity = F.cosine_similarity(probs.detach(), self.current_probs[None], dim=1)
                keep &= similarity.abs() < self.d_margin
                
            if not keep.any():
                continue
            

            mean_probs = probs[keep].detach().mean(0)
            self.current_probs = (mean_probs if self.current_probs is None else
                                  0.9 * self.current_probs + 0.1 * mean_probs)

            losses = entropy[keep]
            loss = (losses * torch.exp(self.e_margin - losses.detach())).mean()
            for name, (fisher, reference) in self.fishers.items():
                loss = loss + self.fisher_alpha * (fisher * (self.params[name] - reference).square()).sum()
            if not torch.isfinite(loss):
                raise RuntimeError('EATA loss contains NaN/Inf.')
            loss.backward()
            self.optimizer.step()
            selected += int(keep.sum())
            
        self.model.eval()
        self.selected_samples = selected

    def fit(self, data_loaders, cfg, save=True):
        cfg = cfg or {}
        
        self.e_margin = float(cfg.get('e_margin', 0.4 * math.log(2)))
        self.d_margin = float(cfg.get('d_margin', 0.95))
        
        self.fisher_alpha = float(cfg.get('fisher_alpha', 2000.0))
        
        lr = float(cfg.get('lr', 0.0001))
        
        fisher_samples = int(cfg.get('fisher_samples', 2000))
        
        if not (0 < self.e_margin <= math.log(2) and 0 <= self.d_margin <= 1):
            raise ValueError('Invalid entropy or diversity threshold.')
        
        if self.fisher_alpha < 0 or lr <= 0 or fisher_samples <= 0:
            raise ValueError('Require fisher_alpha >= 0, lr > 0 and fisher_samples > 0.')
        
        source_loader = data_loaders['train'].get('sur')
        
        if self.fisher_alpha > 0 and source_loader is None:
            
            raise ValueError(
                "EATA requires train['sur'] for Fisher estimation; "
                'set fisher_alpha=0 explicitly for ETA.'
            )
            
        pretrained = cfg.get('pretrained_path')
        if pretrained:
            state = torch.load(pretrained, map_location=self.device, weights_only=True)
            self.source_model.load_state_dict(state, strict=True)
            
        self.model.load_state_dict(self.source_model.state_dict(), strict=True)
        self.current_probs = None
        self.fishers = {}
        
        self.model.eval()
        self.model.requires_grad_(False)
        
        for layer in self.model.modules():
            if isinstance(layer, (nn.modules.batchnorm._BatchNorm, nn.LayerNorm, nn.GroupNorm)):
                layer.requires_grad_(True)
                
        self.params = {name: p for name, p in self.model.named_parameters() if p.requires_grad}
        
        if not self.params:
            raise ValueError('EATA requires normalization affine parameters.')
        
        self.optimizer = torch.optim.SGD(self.params.values(), lr=lr, momentum=0.9)
        
   
        val_loader = data_loaders['val']['tgt']
        before, before_probs = self.evaluate(self.source_model, val_loader, 'Before EATA')
        if self.fisher_alpha > 0:
            self.estimate_fisher(source_loader, fisher_samples)
            
        self.adapt(data_loaders['train']['tgt'])
        after, after_probs = self.evaluate(self.model, val_loader, 'After EATA')

        output_model = cfg.get('expt_name')
        save_path = self.save_model(f'{output_model}.pth') if save else None
        
        
        return {
            'before': before, 'after': after, 'before_probs': before_probs,
            'after_probs': after_probs, 'model': self.model,
            'save_path': save_path, 'selected_samples': self.selected_samples
        }
