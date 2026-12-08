"""VAE résiduel PyTorch correspondant au notebook 03_anomalies_vae_residuel."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self,in_channels,out_channels,stride=1):
        super().__init__(); self.conv1=nn.Conv2d(in_channels,out_channels,3,stride=stride,padding=1); self.conv2=nn.Conv2d(out_channels,out_channels,3,padding=1)
        self.skip=nn.Identity() if in_channels==out_channels and stride==1 else nn.Conv2d(in_channels,out_channels,1,stride=stride)
    def forward(self,x): return F.relu(self.conv2(F.relu(self.conv1(x)))+self.skip(x))

class ResidualUpBlock(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__(); self.conv1=nn.Conv2d(in_channels,out_channels,3,padding=1); self.conv2=nn.Conv2d(out_channels,out_channels,3,padding=1); self.skip=nn.Conv2d(in_channels,out_channels,1)
    def forward(self,x):
        x=F.interpolate(x,scale_factor=2,mode="nearest"); return F.relu(self.conv2(F.relu(self.conv1(x)))+self.skip(x))

class Sampling(nn.Module):
    def forward(self,mean,logvar): return mean+torch.exp(.5*logvar)*torch.randn_like(mean)

class VAEEncoder(nn.Module):
    def __init__(self,input_channels=3,latent_dim=128,base=32,input_size=240):
        super().__init__(); self.stem=nn.Sequential(nn.Conv2d(input_channels,base,3,padding=1),nn.ReLU(inplace=True))
        self.blocks=nn.Sequential(ResidualBlock(base,base),ResidualBlock(base,base*2,2),ResidualBlock(base*2,base*2),ResidualBlock(base*2,base*4,2),ResidualBlock(base*4,base*4),ResidualBlock(base*4,base*8,2),ResidualBlock(base*8,base*8))
        self.pool=nn.AdaptiveAvgPool2d(1); self.mean=nn.Linear(base*8,latent_dim); self.logvar=nn.Linear(base*8,latent_dim); self.sampling=Sampling()
    def forward(self,x):
        h=self.pool(self.blocks(self.stem(x))).flatten(1); m=self.mean(h); lv=self.logvar(h); return m,lv,self.sampling(m,lv)

class VAEDecoder(nn.Module):
    def __init__(self,output_channels=3,latent_dim=128,base=32,output_size=240):
        super().__init__(); self.output_size=output_size; h0=output_size//8; w0=output_size//8
        self.fc=nn.Linear(latent_dim,h0*w0*base*8); self.shape=(base*8,h0,w0)
        self.blocks=nn.Sequential(ResidualBlock(base*8,base*8),ResidualUpBlock(base*8,base*4),ResidualBlock(base*4,base*4),ResidualUpBlock(base*4,base*2),ResidualBlock(base*2,base*2),ResidualUpBlock(base*2,base),ResidualBlock(base,base))
        self.out=nn.Conv2d(base,output_channels,3,padding=1)
    def forward(self,z):
        x=F.relu(self.fc(z)).view(z.shape[0],*self.shape); x=self.blocks(x)
        if x.shape[-2:]!=(self.output_size,self.output_size): x=F.interpolate(x,size=(self.output_size,self.output_size),mode="bilinear",align_corners=False)
        return self.out(x)

class ResidualVAE(nn.Module):
    def __init__(self,encoder,decoder,beta=.001,add_noise=True,noise_std=.2,dropout_rate=0.):
        super().__init__(); self.encoder=encoder; self.decoder=decoder; self.beta=beta; self.add_noise=add_noise; self.noise_std=noise_std; self.dropout_rate=dropout_rate
    def encode(self,x):
        mean,logvar,z=self.encoder(x); return mean,logvar
    def decode(self,z): return self.decoder(z)
    def forward(self,x):
        mean,logvar,z=self.encoder(x); return self.decoder(z),mean,logvar,z
    def add_training_noise(self,x):
        if not self.add_noise: return x
        x=x+torch.randn_like(x)*self.noise_std
        if self.dropout_rate>0: x=F.dropout(x,p=self.dropout_rate,training=True)
        return x.clamp(0,1)
    def loss_function(self,x,reconstruction_logits,mean,logvar):
        # BCE sur les pixels, somme spatiale et canaux comme dans le notebook Keras.
        recon=F.binary_cross_entropy_with_logits(reconstruction_logits,x,reduction="none").flatten(1).sum(1).mean()
        kl=(-.5*(1+logvar-mean.pow(2)-logvar.exp()).sum(1)).mean()
        return recon+self.beta*kl,recon,kl
    def training_step(self,x):
        noisy=self.add_training_noise(x); logits,mean,logvar,_=self(noisy); return self.loss_function(x,logits,mean,logvar)
    @torch.no_grad()
    def reconstruction_error(self,x,batch_mean=True):
        logits,_,_,_=self(x); recon=torch.sigmoid(logits); errors=(x-recon).pow(2).flatten(1).mean(1); return errors.mean() if batch_mean else errors

def build_vae(input_shape=(240,240,3),latent_dim=128,base=32,beta=.001,**kwargs):
    h,w,c=input_shape; enc=VAEEncoder(c,latent_dim,base,h); dec=VAEDecoder(c,latent_dim,base,h)
    return ResidualVAE(enc,dec,beta=beta,**kwargs)
