import os
import sys
import torch
import torch.nn as nn

from .module.HRNet48 import get_seg_model
from .module.Unet import get_unet_model, get_unet_down_model
from .mul_points_sampling import  vert_align_optimized_G1

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "../", "../"))
sys.path.insert(0, os.path.join(BASE_DIR, "../"))
 

from torch.nn import functional as F

_FEAT_DIMS = {
    "resnet18": (64, 128, 256, 512),
    "resnet34": (64, 128, 256, 512),
    "resnet50": (256, 512, 1024, 2048),
    "resnet101": (256, 512, 1024, 2048),
    "resnet152": (256, 512, 1024, 2048),
    "hrnet18": (18, 36, 72, 144),
    "hrnet48": (48, 96, 192, 384),
    "resnet101_fpn": (256, 256, 256, 256),
    "unet": (512, 256, 128, 64),
    "unet_down": (512, 256, 128, 64),
    "vgg16": (64, 128, 256, 512)
}


def vert_align_custom(feats, verts, interp_mode='bilinear', padding_mode='zeros', align_corners=True):
    if torch.is_tensor(verts):
        if verts.dim() != 3:
            raise ValueError("verts tensor should be 3 dimensional")
        grid = verts
    else:
        raise ValueError(
            "verts must be a tensor or have a "
            + "`points_padded' or`verts_padded` attribute."
        )
    grid = grid[:, None, :, :2]   
    if torch.is_tensor(feats):
        feats = [feats]
    for feat in feats:
        if feat.dim() != 4:
            raise ValueError("feats must have shape (N, C, H, W)")
        if grid.shape[0] != feat.shape[0]:
            raise ValueError("inconsistent batch dimension")
     
    feats_sampled = []
     
    for feat in feats:
         
        feat_sampled = F.grid_sample(
            feat,
            grid,
            mode=interp_mode,
            padding_mode=padding_mode,
            align_corners=align_corners,
        )   
         
        feat_sampled = feat_sampled.squeeze(dim=2).transpose(1, 2)   
        feats_sampled.append(feat_sampled)
     
    feats_sampled = torch.cat(feats_sampled, dim=2)   
    return feats_sampled


class InputEmbed(nn.Module):
    def __init__(self, cfg, 
                 is_mulpts_sampling=False, pool_method='max_avg_cat'):
        super().__init__()
        print(f"> InputEmbed: {cfg.MODEL.BACKBONE}")   
        if cfg.MODEL.BACKBONE == "hrnet48":   
            self.EmbedBackbone = get_seg_model(cfg)
        elif cfg.MODEL.BACKBONE == 'unet':   
            self.EmbedBackbone = get_unet_model(cfg)
        elif cfg.MODEL.BACKBONE == 'unet_down':   
            self.EmbedBackbone = get_unet_down_model(cfg)
        else:
            raise NotImplementedError

        self.is_mulpts_sampling = is_mulpts_sampling
         
        self.EmbedDim = _FEAT_DIMS[cfg.MODEL.BACKBONE]
         
        if pool_method == 'max_avg_cat' and self.is_mulpts_sampling:
            self.bottleneck = nn.Linear(sum(self.EmbedDim) * 2, cfg.input_embed_dim)
        else:
            self.bottleneck = nn.Linear(sum(self.EmbedDim), cfg.input_embed_dim)
        self.do_clus = cfg.do_clus   
        nn.init.normal_(self.bottleneck.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.bottleneck.bias, 0)

        self.vert_align_func = vert_align_optimized_G1

    def forward(self, image, x, mulpts_coords=None, pool_method: str = 'max_avg'):
        if self.do_clus:   
            batch, clus, pts_num, xy = x.shape    
            x = x.view(batch, clus*pts_num, xy)  
        device, dtype = x.device, x.dtype         
        img_feats = self.EmbedBackbone(image)
        factor = torch.tensor([1, 1], device=device, dtype=dtype).view(1, 1, 2)   
        xy_norm = x * factor   
        if not self.is_mulpts_sampling:
            vert_align_feats = vert_align_custom(img_feats, xy_norm)
        elif self.is_mulpts_sampling:
            vert_align_feats = self.vert_align_func(img_feats, mulpts_coords, pool_method=pool_method)

        vert_align_feats = self.bottleneck(vert_align_feats)                     

        if self.do_clus:
            vert_align_feats = vert_align_feats.view(batch, clus, pts_num, -1)   

        return vert_align_feats


