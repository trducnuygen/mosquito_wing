# losses.py (patched)
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

class MosLoss(nn.Module):
    def __init__(self, config):
        super(MosLoss, self).__init__()
        self.config = config
        self.loss_dict = copy.deepcopy(config.loss_dict)
        assert len(self.loss_dict) > 0
        self.lweights = []
        self.mag_scale = []
        for k,v in self.loss_dict.items():
            assert 'weight' in v
            assert 'mag_scale' in v
            self.lweights.append(v['weight'])
            self.mag_scale.append(v['mag_scale'])
            del v['weight']
            del v['mag_scale']
        self.lweights = torch.tensor(self.lweights).cuda()
        self.mag_scale = torch.tensor(self.mag_scale).cuda()
        assert self.lweights.sum() == 1

        self.losses = [globals()[k](**v) for k,v in self.loss_dict.items()]

    def forward(self, inputs, targets, reduction=None):
        if len(targets.shape) != len(inputs.shape):
            if self.config.genus:
                raise NotImplementedError
            else:
                # Check if targets are already one-hot encoded
                if targets.dim() > 1 and targets.shape[1] > 1:
                    # Already one-hot, use as-is
                    pass
                else:
                    # Convert to one-hot
                    temp = torch.zeros((targets.shape[0], self.config.num_species),
                                        device=targets.device)
                    temp.scatter_(1, targets.view(-1, 1), 1)
                    targets = temp
                    
        loss = self.losses[0](inputs, targets)*self.mag_scale[0]
        # print("l0:", loss)
        for i in range(1, len(self.losses)):
            l_i = self.losses[i](inputs, targets)*self.mag_scale[i]
            # print("l{}:".format(i), l_i)
            loss += l_i
        # print("Weights: ", self.lweights)
        loss = (loss*self.lweights).sum()
        return loss
    

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, reduction='mean'):
        super().__init__()
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, input, target):
        """
        input: logits tensor of shape (B, C)
        target: either LongTensor of shape (B,) with class indices
                or Float/Double Tensor of shape (B, C) with one-hot targets
        """
        if input.ndim != 2:
            raise ValueError("FocalLoss expects input of shape (B, C) logits.")

        log_prob = F.log_softmax(input, dim=1)  # (B, C)
        prob = torch.exp(log_prob)  # stable softmax

        # target handling
        if target is None:
            raise ValueError("FocalLoss requires target")
        if target.dtype.is_floating_point and target.ndim == input.ndim:
            # one-hot targets
            target_float = target.to(dtype=prob.dtype, device=prob.device)
            prob_at_target = (prob * target_float).sum(dim=1)
            log_prob_at_target = (log_prob * target_float).sum(dim=1)
        else:
            # assume integer class indices
            if target.ndim == 2 and target.size(1) == 1:
                target = target.squeeze(1)
            target_long = target.to(dtype=torch.long, device=input.device)
            prob_at_target = prob.gather(1, target_long.unsqueeze(1)).squeeze(1)
            log_prob_at_target = log_prob.gather(1, target_long.unsqueeze(1)).squeeze(1)

        focal_term = (1.0 - prob_at_target) ** self.gamma
        loss = - focal_term * log_prob_at_target

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
