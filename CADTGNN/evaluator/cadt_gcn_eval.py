
import os
import torch
from tqdm import tqdm
import numpy as np


class AnnoList:
    def __init__(self):
         
        self.anno_list_all = {
            'single door': 0,
            'double door': 1,
            'sliding door': 2,
            'folding door': 3,
            'revolving door': 4,
            'rolling door': 5,

            'window': 6,
            'bay window': 7,
            'blind window': 8,
            'opening symbol': 9,

            'sofa': 10,
            'bed': 11,
            'chair': 12,
            'table': 13,
            'TV cabinet': 14,
            'Wardrobe': 15,
            'cabinet': 16,
            'gas stove': 17,
            'sink': 18,
            'refrigerator': 19,
            'airconditioner': 20,
            'bath': 21,
            'bath tub': 22,
            'washing machine': 23,   
            'squat toilet': 24,
            'urinal': 25,
            'toilet': 26,
            'stairs': 27,

            'elevator': 28,
            'escalator': 29,

            'row chairs': 30,
            'parking spot': 31,
            'wall': 32,
            'curtain wall': 33,
            'railing': 34,

        }
        self.anno_list_all_reverse = {v: k for k, v in self.anno_list_all.items()}

         
        self.anno_list_noBG = {
            'single door': 0,
            'double door': 1,
            'sliding door': 2,
            'folding door': 3,
            'revolving door': 4,
            'rolling door': 5,

            'window': 6,
            'bay window': 7,
            'blind window': 8,
            'opening symbol': 9,

            'sofa': 10,
            'bed': 11,
            'chair': 12,
            'table': 13,
            'TV cabinet': 14,
            'Wardrobe': 15,
            'cabinet': 16,
            'gas stove': 17,
            'sink': 18,
            'refrigerator': 19,
            'airconditioner': 20,
            'bath': 21,
            'bath tub': 22,
            'washing machine': 23,   
            'squat toilet': 24,
            'urinal': 25,
            'toilet': 26,
            'stairs': 27,

            'elevator': 28,
            'escalator': 29,
        }
        self.anno_list_noBG_reverse = {v: k for k, v in self.anno_list_noBG.items()}

         
        self.anno_list_door_wind = {
            'single door': 0,
            'double door': 1,
            'sliding door': 2,

            'window': 3,
            'bay window': 4,
            'blind window': 5,
            'opening symbol': 6,

        }
        self.anno_list_door_wind_reverse = {v: k for k, v in self.anno_list_door_wind.items()}

ROOT = os.path.abspath(os.path.dirname(__file__)) 



def do_eval_CADTGCN(model, loaders, logger, cfg, epoch, device=None):

    logger.info(f'> Conducting do_eval')                              
    all_preds_dict = {}
    with torch.no_grad():                                             
        model = model.eval()                                          
        anno_list = AnnoList().anno_list_all_reverse      
        class_num = len(anno_list)                                    
        cnt_prd, cnt_gt, cnt_tp = [torch.Tensor([0 for x in range(0, class_num+1)]).cuda() for _ in range(3)]
        with tqdm(loaders, total=len(loaders), smoothing=0.9) as _tqdm:
            conf_mat = np.zeros((class_num + 1, class_num + 1), dtype=np.int32)
            for i, data_dict in enumerate(_tqdm):
                datas = data_dict['graph']
                image, xy, target, nns, mulpts_coords = data_dict['tensor']
                datas, image, xy, target, nns = datas.to(device), image.to(device), xy.to(device), target.to(device), nns.to(device)
                if isinstance(mulpts_coords[0], str) or isinstance(mulpts_coords, str) or mulpts_coords is None:   
                    seg_pred = model(image, xy, nns, datas)
                else:   
                    seg_pred = model(image, xy, nns, datas,
                                     mulpts_coords=mulpts_coords,)
                seg_pred = seg_pred.contiguous().view(-1, cfg.num_class+1)   
                target = target.view(-1, 1)[:, 0]                            
                pred_choice = seg_pred.data.max(1)[1]
                xy = xy.squeeze(0)                                           

                for prd, gt in zip(pred_choice, target):
                    conf_mat[gt, prd] += 1
                    cnt_prd[prd] += 1       
                    cnt_gt[gt] += 1         
                    if prd == gt:           
                        cnt_tp[gt] += 1
            all_cls_gt_counts = []
            all_cls_f1 = []
            cls_score = {}
            cls_id = 0
            precision = cnt_tp[cls_id]/(cnt_prd[cls_id]+1e-4)       
            recall = cnt_tp[cls_id]/(cnt_gt[cls_id]+1e-4)           
            f1 = (2*precision*recall) / (precision + recall+1e-4)   
             
            logger.info("ID:[{:3s}], CLASS:[{:20s}], Pred Num: [{:0>7}], GT Num: [{:0>7}], F1:[{:.2%}], Precision:[{:.2%}], Recall:[{:.2%}]".format(\
                str(cls_id), "BG", cnt_prd[cls_id], cnt_gt[cls_id], f1, precision, recall))
            cls_score[cls_id] = {"precision": precision, "recall": recall, "f1": f1}
             
            for cls_id in range(1, class_num+1):
                precision = cnt_tp[cls_id]/(cnt_prd[cls_id]+1e-4)   
                recall = cnt_tp[cls_id]/(cnt_gt[cls_id]+1e-4)       
                f1 = (2*precision*recall) / (precision + recall+1e-4)
                logger.info("ID:[{:3s}], CLASS:[{:20s}], Pred Num: [{:0>7}], GT Num: [{:0>7}], F1:[{:.2%}], Precision:[{:.2%}], Recall:[{:.2%}]".format(\
                    str(cls_id), anno_list[cls_id], cnt_prd[cls_id], cnt_gt[cls_id], f1, precision, recall))
                cls_score[cls_id] = {"precision": precision, "recall": recall, "f1": f1}

                all_cls_f1.append(f1)
                all_cls_gt_counts.append(cnt_gt[cls_id])

            tp = sum(cnt_tp[1:])      
            gt = sum(cnt_gt[1:])      
            pred = sum(cnt_prd[1:])   
            precision = tp / pred     
            recall = tp / gt          
            f1 = (2*precision*recall) / (precision + recall+1e-4)       

            total_samples = sum(cnt_gt[1:])
            if total_samples == 0:
                weighted_f1 = 0.0
            else:
                normalized_weights = [w / total_samples for w in all_cls_gt_counts]
                 
                weighted_f1 = sum(f1 * weight for f1, weight in zip(all_cls_f1, normalized_weights))
            logger.info(f'Total FG Precision:{precision}, Recall:{recall}, F1:{f1}, wF1:{weighted_f1}')   

    return f1, precision, recall, cls_score, seg_pred, conf_mat, all_preds_dict


def get_eval_criteria(epoch):
    eval = False
    if epoch < 45:
        if epoch % 5 == 0:
            eval = True
    if 45 <= epoch < 1e5:
        if epoch % 1 == 0:
            eval = True
    if epoch == 0 or epoch == 1:
        eval = True
    return eval

