"""Modèle I-JEPA PyTorch dérivé de l'architecture du notebook 02."""
from __future__ import annotations
import copy
import torch
from torch import nn

class PatchEncoder(nn.Module):
    def __init__(self, embed_dim=128, patch_size=8):
        super().__init__(); self.patch_size=patch_size
        self.conv=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(inplace=True),nn.BatchNorm2d(32),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(inplace=True),nn.BatchNorm2d(64),
            nn.Conv2d(64,128,3,padding=1),nn.ReLU(inplace=True),nn.BatchNorm2d(128))
        self.proj=nn.Linear(128*patch_size*patch_size,embed_dim)
    def forward(self,x):
        x=self.conv(x); b,c,h,w=x.shape; p=self.patch_size
        if h%p or w%p: raise ValueError(f"Dimensions {h}x{w} non divisibles par patch_size={p}")
        x=x.unfold(2,p,p).unfold(3,p,p).permute(0,2,3,1,4,5).contiguous()
        x=x.reshape(b,-1,c*p*p)
        return torch.relu(self.proj(x))

class JEPAPredictor(nn.Module):
    def __init__(self,embed_dim=128,hidden_dim=256):
        super().__init__(); self.net=nn.Sequential(nn.LayerNorm(embed_dim),nn.Linear(embed_dim,hidden_dim),nn.ReLU(inplace=True),nn.Linear(hidden_dim,embed_dim))
    def forward(self,x): return self.net(x)

class JEPAClassifier(nn.Module):
    def __init__(self,embed_dim=128,num_classes=5,hidden_dims=(128,64),dropout_rate=.2):
        super().__init__(); layers=[]; d=embed_dim
        for h in hidden_dims: layers += [nn.Linear(d,h),nn.BatchNorm1d(h),nn.ReLU(inplace=True),nn.Dropout(dropout_rate)]; d=h
        layers += [nn.Linear(d,num_classes)]; self.net=nn.Sequential(*layers)
    def forward(self,x): return self.net(x)

class IJEPAModel(nn.Module):
    """Classification + prédiction latente JEPA avec target encoder EMA."""
    def __init__(self,embed_dim=128,num_classes=5,img_size=64,patch_size=8,lambda_jepa=.5,ema_decay=.996):
        super().__init__(); self.embed_dim=embed_dim; self.num_classes=num_classes; self.patch_size=patch_size
        self.lambda_jepa=lambda_jepa; self.ema_decay=ema_decay; n=(img_size//patch_size)**2
        self.encoder=PatchEncoder(embed_dim,patch_size); self.target_encoder=copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters(): p.requires_grad=False
        self.predictor=JEPAPredictor(embed_dim); self.classifier=JEPAClassifier(embed_dim,num_classes)
        self.pos_embedding=nn.Parameter(torch.randn(1,n,embed_dim)*.02); self.mask_token=nn.Parameter(torch.randn(1,1,embed_dim)*.02)
    @torch.no_grad()
    def update_target_encoder(self):
        for p,t in zip(self.encoder.parameters(),self.target_encoder.parameters()):
            t.mul_(self.ema_decay).add_(p,alpha=1-self.ema_decay)
        # Les statistiques BatchNorm font partie de l'état de l'encodeur cible.
        source_buffers = dict(self.encoder.named_buffers())
        for name, target_buffer in self.target_encoder.named_buffers():
            source_buffer = source_buffers[name]
            if target_buffer.is_floating_point():
                target_buffer.mul_(self.ema_decay).add_(source_buffer, alpha=1-self.ema_decay)
            else:
                target_buffer.copy_(source_buffer)
    def compute_jepa_loss(self,images,target_data):
        masks,lengths=target_data; zc=self.encoder(images);
        self.target_encoder.eval()
        with torch.no_grad(): zt=self.target_encoder(images)
        losses=[]
        for b in range(zc.shape[0]):
            ctx=zc[b]; ctx_mean=ctx.mean(0,keepdim=True)
            for j in range(masks.shape[1]):
                length=int(lengths[b,j].item())
                if length<=0: continue
                idx=masks[b,j,:length].long(); pos=self.pos_embedding[0,idx]
                inp=ctx_mean.expand(length,-1)+self.mask_token[0].expand(length,-1)+pos
                pred=self.predictor(inp.unsqueeze(0)).squeeze(0)
                losses.append(torch.mean((pred-zt[b,idx])**2))
        return torch.stack(losses).mean() if losses else zc.new_zeros(())
    def forward(self,images,target_data=None,compute_jepa=False):
        z=self.encoder(images); logits=self.classifier(z.mean(dim=1))
        loss=self.compute_jepa_loss(images,target_data) if compute_jepa and target_data is not None else None
        return logits,loss
