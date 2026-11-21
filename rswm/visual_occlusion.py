"""Static image-only T occluders and a parameter-matched frozen-feature adapter."""
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F


def block_mask(image):
    rgb=np.asarray(image,dtype=np.float32)
    colors=np.array([[119,136,153],[143,163,184]],dtype=np.float32)
    return np.min(np.linalg.norm(rgb[...,None,:]-colors,axis=-1),axis=-1)<=24


def polygon(spec,scale):
    # Origin is inside both rectangles: increasing scale yields nested silhouettes.
    p=np.array([[-30,-12],[30,-12],[30,8],[10,8],[10,42],[-10,42],[-10,8],[-30,8]],float)*scale
    a=spec['angle'];rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return p@rot.T+np.asarray(spec['center'])


def occlusion_mask(shape,spec,level):
    if level=='clean':return np.zeros(shape[:2],bool)
    m=Image.new('L',(shape[1],shape[0]),0)
    ImageDraw.Draw(m).polygon([tuple(p) for p in polygon(spec,spec['scales'][level])],fill=255)
    return np.asarray(m)>0


def fraction(image,spec,level):
    b=block_mask(image);return float((b&occlusion_mask(image.shape,spec,level)).sum()/max(1,b.sum()))


def make_spec(image,seed):
    b=block_mask(image);yy,xx=np.where(b)
    if len(xx)<25:raise ValueError('No identifiable clean block for occluder placement')
    rng=np.random.default_rng(seed)
    center=np.array([xx.mean(),yy.mean()])+rng.uniform(-12,12,2)
    spec={'seed':int(seed),'center':center.tolist(),'angle':float(rng.uniform(-np.pi,np.pi)),
          'color':(np.array([150,148,151])+rng.integers(-6,7,3)).tolist(),'scales':{}}
    for name,target in [('mild',.20),('strong',.40)]:
        lo,hi=0.,5.;best=None
        for _ in range(24):
            scale=(lo+hi)/2;spec['scales'][name]=scale
            value=fraction(image,spec,name)
            if best is None or abs(value-target)<best[0]:best=(abs(value-target),scale,value)
            if value<target:lo=scale
            else:hi=scale
        spec['scales'][name]=best[1]
        spec[name+'_initial_fraction']=best[2]
        if best[0]>.035:raise ValueError('Could not calibrate partial occlusion')
    return spec


def apply(image,spec,level):
    out=np.asarray(image).copy()
    if level=='clean':return out
    mask=occlusion_mask(out.shape,spec,level)
    out[mask]=np.asarray(spec['color'],dtype=out.dtype)
    return out


class ContextResidualHead(nn.Module):
    """Frozen DINO + local, neighborhood and global context, 12,288 trainable weights."""
    def __init__(self,tail,dim=384,rank=8,blend=.1):
        super().__init__();self.reference=tail.requires_grad_(False);self.blend=blend
        self.down=nn.Linear(3*dim,rank,bias=False)
        self.up=nn.Linear(rank,dim,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,h):
        with torch.no_grad():z=self.reference(h)
        b,n,d=z.shape;s=int(n**.5)
        if s*s!=n:raise ValueError('Expected square patch grid')
        near=F.avg_pool2d(z.transpose(1,2).reshape(b,d,s,s),3,stride=1,padding=1,count_include_pad=False)
        near=near.flatten(2).transpose(1,2)
        glob=z.mean(1,keepdim=True).expand_as(z)
        return z+self.blend*self.up(F.gelu(self.down(torch.cat([z,near,glob],dim=-1))))
