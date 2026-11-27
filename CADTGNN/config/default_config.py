from yacs.config import CfgNode as CN
import os
import torch

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))   
GPU_NUM = torch.cuda.device_count()   

 
_C = CN()
 
_C.batch_size = 1                    
_C.test_batch_size = 1               
_C.epoch = 500                       
_C.learning_rate = 1e-4              
_C.root = "{}/datasets/dwg".format(ROOT)   

 
_C.do_norm = True       
_C.WORKERS = 2          
_C.img_size = 800       
_C.filter_num = 16      
_C.aug_ratio = 0        
_C.max_prim = 20000     

 
_C.optimizer = "Adam"           
_C.weight_decay = 1e-4          
_C.betas = (0.9, 0.999)         
_C.momentum = 0.9
_C.alpha = 0.9
_C.lr_decay = 0.5               
_C.step_size = 20               
_C.LEARNING_RATE_CLIP = 1e-5    
_C.MOMENTUM_ORIGINAL = 0.1           
_C.MOMENTUM_DECCAY = 0.5             
_C.epoch_warmup = 0                  
_C.learning_rate_warmup = 1e-5       
_C.offset_weight = 0.3               

 
_C.model = CN()
_C.num_class = 35          
_C.input_dim = 2           
_C.input_embed_dim = 384   
_C.inter_dim = 384         
_C.am_softmax = True       
 
_C.model.model_k = "2_4_8_16_32"   
_C.model.model_nn = "4_8_16_32"   
 

 
_C.MODEL = CN()
_C.MODEL.NAME = 'HRNet48'                                                                   
_C.MODEL.DOPRETRAINED = False                                                               
_C.MODEL.PRETRAINED = f'{ROOT}/pretrained_model_pth/hrnetv2_w48_imagenet_pretrained.pth'    
_C.MODEL.BACKBONE = 'hrnet48'                                                               
_C.MODEL.EXTRA = CN(new_allowed=True)                                                       


_C.log_dir = f'{ROOT}/logs'                   
_C.resume_ckpt = False                        
_C.load_ckpt = False                          
_C.eval_only = False                          
_C.test_only = False                          
_C.save_pred_dir = _C.log_dir + f"/weight/"   
_C.save_step = 50                             
_C.seed = 100

 
_C.gcn = CN()
_C.gcn.input_dim = 11        
_C.gcn.inter_dim = 66        
_C.gcn.out_dim = 220         
_C.gcn.mlpin_dim = None      


def update_config(cfg, args):
    cfg.defrost()   
    if args.cfg is not None:
        print(f"reading {cfg.MODEL.NAME} backbone cfg parameters")
        cfg.merge_from_file(args.cfg)   
    cfg.merge_from_list(args.opts)

    cfg.freeze()   

    if args.data_root is not None:
        cfg.defrost()
        cfg.root = args.data_root
    if args.seed is not None:
        cfg.defrost()
        cfg.seed = args.seed
    if args.centerpts_input_dim is not None:
        cfg.defrost()
        cfg.input_dim = args.centerpts_input_dim
    if args.nodes_input_dim is not None:
        cfg.defrost()
        cfg.gcn.input_dim = args.nodes_input_dim
    if args.GCN_inter_dim is not None:
        cfg.defrost()
        cfg.gcn.inter_dim = args.GCN_inter_dim
    if args.GCN_output_dim is not None:
        cfg.defrost()
        cfg.gcn.out_dim = args.GCN_output_dim
    if args.GCN_mlpin_dim is not None:
        cfg.defrost()
        cfg.gcn.mlpin_dim = args.GCN_mlpin_dim
    if args.cls_num is not None:
        cfg.defrost()
        cfg.num_class = args.cls_num
    if args.epoch is not None:
        cfg.defrost()
        cfg.epoch = args.epoch
    if args.epoch_warmup is not None:
        cfg.defrost()
        cfg.epoch_warmup = args.epoch_warmup
    if args.pretrained_model is not None:
        cfg.defrost()
        cfg.MODEL.PRETRAINED = args.pretrained_model
    if args.embed_backbone is not None:
        cfg.defrost()
        cfg.MODEL.BACKBONE = args.embed_backbone
    if args.max_prim is not None:
        cfg.defrost()
        cfg.max_prim = args.max_prim
    if args.log_dir is not None:
        cfg.defrost()
        cfg.log_dir = os.path.join(ROOT, args.log_dir)
        cfg.save_pred_dir = os.path.join(ROOT, args.log_dir, 'weight')
    if args.load_ckpt is not None:
        cfg.defrost()
        cfg.load_ckpt = args.load_ckpt
    if args.resume_ckpt is not None:
        cfg.defrost()
        cfg.resume_ckpt = args.resume_ckpt
    if args.save_step is not None:
        cfg.defrost()
        cfg.save_step = args.save_step
    if args.img_size is not None:
        cfg.defrost()
        cfg.img_size = args.img_size
    if args.lr_rate_decay_step is not None:
        cfg.defrost()
        cfg.step_size = args.lr_rate_decay_step
    if args.lr_rate is not None:
        cfg.defrost()
        cfg.learning_rate = args.lr_rate
    if args.lr_clip is not None:
        cfg.defrost()
        cfg.LEARNING_RATE_CLIP = args.lr_clip
    if args.filter_num is not None:
        cfg.defrost()
        cfg.filter_num = args.filter_num
    if args.model_k is not None:
        cfg.defrost()
        cfg.model.model_k = args.model_k
    if args.model_nn is not None:
        cfg.defrost()
        cfg.model.model_nn = args.model_nn
    if args.val_only:
        cfg.defrost()
        cfg.eval_only = args.val_only
    if args.test_only:
        cfg.defrost()
        cfg.test_only = args.test_only
    if args.do_pretrained_backbone:
        cfg.defrost()
        cfg.MODEL.DOPRETRAINED = args.do_pretrained_backbone
    if hasattr(args, "lr_decay") and args.lr_decay is not None:
        cfg.defrost()
        cfg.lr_decay = args.lr_decay
     
    return cfg


if __name__ == "__main__":
    print("start:")
    print(GPU_NUM)






























