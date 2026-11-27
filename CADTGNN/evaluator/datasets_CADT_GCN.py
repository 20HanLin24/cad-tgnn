"""
HiConSpot Model
Pointcept detached version

Author: Han Lin (hcl0jf26@gmail.com)
Please cite our work if the code is helpful to you.
"""
import os

import glob

import random

from copy import copy
from glob import glob
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import torchvision.transforms as transforms

from torch_geometric.data import Data


from typing import (
    Any,
    Callable,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
)
from torch import Tensor
from collections.abc import Sequence
from torch_geometric.data.data import BaseData as GraphBaseData

from ..cadtgnn.mul_points_sampling import get_sampled_points_by_ndft

IndexType = Union[slice, Tensor, np.ndarray, Sequence]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def split_point_sets_to_individual_tensors(point_sets: List[List[Tuple[float, float]]]) -> List[torch.Tensor]:

    point_tensor = torch.tensor(point_sets, dtype=torch.float32)   

    individual_tensors = []
    for i in range(point_tensor.shape[1]):
        points_at_position_i = point_tensor[:, i, :]   
        individual_tensors.append(points_at_position_i)

    return individual_tensors


def contains_tensor(data):
    if torch.is_tensor(data):
        return True
    elif isinstance(data, (list, tuple)):
        return any(contains_tensor(x) for x in data)
    elif isinstance(data, dict):
        return any(contains_tensor(v) for v in data.values())
    else:
        return False


def imagenet_preprocess():
    return T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def file2create_graph_data(node_features, knn_indices, target, enable_edge_features=False, edge_features=None):

    num_nodes = len(node_features)

    edge_index = []
    edge_attr = []
    for i in range(num_nodes):
        neighbors = knn_indices[i]   
        all_elements = neighbors
        if len(neighbors) > 30:
            neighbors = [i]
            need_num = 30 - len(neighbors)
            candidate_elements = [elem for elem in all_elements if elem not in neighbors]
            random_elems = random.sample(candidate_elements, min(need_num, len(candidate_elements)))
            neighbors = neighbors + random_elems
        elif len(neighbors) <= 0:
            neighbors = [i]
         
        for j, neighbor in enumerate(neighbors):
             
            edge_index.append([i, neighbor])   
             
            if enable_edge_features and edge_features is not None:
                 
                dist = edge_features['dist'][i][j]
                angle = edge_features['angle'][i][j]
                ratio = edge_features['ratio'][i][j]
                relation = edge_features['relation'][i][j]   
                 
                if hasattr(relation, 'tolist'):
                    relation_list = relation.tolist()
                else:
                    relation_list = list(relation)   
                 
                edge_attr.append([dist, angle, ratio] + relation_list)

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    if enable_edge_features and edge_features is not None:
        edge_attr = torch.tensor(edge_attr, dtype=torch.float).contiguous()
    else:
        edge_attr = None

    x = torch.tensor(node_features, dtype=torch.float)
     
    y = torch.tensor(target, dtype=torch.int16).view(-1, 1)[:, 0]
     
    if enable_edge_features:
        data = Data(x=x, y=y, edge_index=edge_index, edge_attr=edge_attr)
     
    else:
        data = Data(x=x, y=y, edge_index=edge_index)
    graph_data = data

    return graph_data




class CADTGCNDataset(Dataset):
    def __init__(self, root='datasets/dwg', split='train', cfg=None, max_prim=8000, do_norm=False, filter=True, logger=None,
                 enable_edge_features=False,
                 is_mulpts_sampling=False, scale_dist_sampling=False):

        self.set_random_seed(100)   
        self.root = root   
        self.split = split   
        self.max_prim = max_prim   
        self.debug = None
        self.filter = filter
        self.is_mulpts_sampling = is_mulpts_sampling   
        self.maxpatch_pointsnum = 0
        self.enable_edge_features = enable_edge_features
         
        if logger is not None:
            printf = logger.info
        else:
            printf = print
        if cfg is not None:
            self.root = cfg.root   
            self.filter_num = cfg.filter_num
            self.size = cfg.img_size
            self.aug_ratio = cfg.aug_ratio   
            self.set_random_seed(cfg.seed)   
        else:
            self.size = 800
            self.filter_num = 16
            self.aug_ratio = 0
         
        transform = [T.ToTensor()]
        if do_norm:
            transform.append(imagenet_preprocess())   
        self.transform = T.Compose(transform)   
         
        self.npy_path_list = glob(os.path.join(self.root, split, "npy", "*.npy"))   
        self.npy_path_list = sorted(self.npy_path_list)
         
        self.image_path_list = glob(os.path.join(self.root, split, "png", "*.jpg"))   
        self.image_path_list = sorted(self.image_path_list)
        assert len(self.image_path_list) == len(self.npy_path_list)   

         
        print(" > before filter_smallset:", len(self.npy_path_list))
        npy_save_path = os.path.join(self.root,
                                     f"filtered_file_path_list_{split}_flt{self.filter_num}_max{max_prim}.npy")
        if not os.path.exists(npy_save_path):   
            self.image_path_list, self.npy_path_list, max_pointsnum = self.filter_smallset()
            self.maxpatch_pointsnum = max_pointsnum
        self.length = len(self.npy_path_list)
        
        printf(f" > after filter_smallset: {len(self.npy_path_list)}; maxpatch_pointsnum = {self.maxpatch_pointsnum}")

         
        if not os.path.exists(os.path.join(self.root, 'graph_processed')):
            os.makedirs(os.path.join(self.root, 'graph_processed'))   

        if self.is_mulpts_sampling:
            self.get_sampled_points = get_sampled_points_by_ndft(scale_dist_sampling=scale_dist_sampling)


    def filter_smallset(self):
        anno_path_list_new = []   
        image_path_list_new = []   
        max_pointsnum = 0
        for idx, ann_path in enumerate(self.npy_path_list):
            adj_node_classes = np.load(ann_path, allow_pickle=True).item()   
            target = adj_node_classes["cat"]   
            if len(target) > max_pointsnum:
                max_pointsnum = len(target)
            if self.split == "training":   
                if self.max_prim >= len(target) >= self.filter_num:   
                    anno_path_list_new.append(self.npy_path_list[idx])   
                    image_path_list_new.append(self.image_path_list[idx])   
            else:   
                if len(target) >= self.filter_num:   
                    anno_path_list_new.append(self.npy_path_list[idx])   
                    image_path_list_new.append(self.image_path_list[idx])   
        return image_path_list_new, anno_path_list_new, max_pointsnum

    def set_random_seed(self, seed, deterministic=False):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True   
            torch.backends.cudnn.benchmark = False   

    def len(self):
        return len(self.npy_path_list)

    def _get(self, idx):
        npy_path = self.npy_path_list[idx]
        npy_data = np.load(npy_path, allow_pickle=True).item()   
        nodes = npy_data["nd_ft"]
        nd_ft_list = np.array(copy(npy_data["nd_ft"]), dtype=np.float32).tolist()
        target = npy_data["cat"]
        if not self.enable_edge_features:   
            thresh_nns = npy_data["res_with_edge_nns_dict"]["thresh_nns"]   
            graph_data = file2create_graph_data(nodes, thresh_nns, target)
        else:   
            res_with_edge_nns_dict = npy_data["res_with_edge_nns_dict"]
            thresh_nns = res_with_edge_nns_dict["thresh_nns"]   
            edge_features = npy_data["edge_features"]
            graph_data = file2create_graph_data(nodes, thresh_nns, target,
                                                enable_edge_features=self.enable_edge_features,
                                                edge_features=edge_features)
        img_path = self.image_path_list[idx]
            
        assert os.path.basename(img_path).split(".")[0] == os.path.basename(npy_path).split(".")[0]
            
        image = Image.open(img_path).convert("RGB")
        if self.split == 'train':
            image = image.resize((self.size, self.size))
            
        trans_tensor = transforms.ToTensor()
        image = trans_tensor(image)

        center = npy_data["ct_norm_z2o"]   
        center = 2 * np.array(center, dtype=np.float32) - 1   
        xy = torch.from_numpy(center)

        target = torch.from_numpy(np.array(target, dtype=np.long))   
        nns = npy_data["nns"]   
        nns = torch.from_numpy(np.array(nns, dtype=np.long))   

        basename = os.path.basename(img_path).split('.')[0]   
        mulpts_coords = [None]
        if self.is_mulpts_sampling:   
            mulpts_segs = self.get_sampled_points.get_fixed_length_pointsets(
                nd_ft_list=nd_ft_list, max_points=self.maxpoint, arc_type="mid", size=(self.size, self.size))    
            mulpts_coords = split_point_sets_to_individual_tensors(mulpts_segs)   

            return {"graph": graph_data,
                    "tensor": (image, xy, target, nns, mulpts_coords, basename)}
        else:
            return {"graph": graph_data, "tensor": (image, xy, target, nns, basename, basename)}

    def __len__(self) -> int:
        r"""The number of examples in the dataset."""
        return len(self.npy_path_list)

    def __getitem__(self, idx):
        return self._get(idx)
    def collate_fn(self, batch):

        images = torch.stack([item['tensor'][0] for item in batch])
        xy = torch.stack([item['tensor'][1] for item in batch])
        targets = torch.stack([item['tensor'][2] for item in batch])

        nns = torch.stack([item['tensor'][3] for item in batch])

        if not isinstance(batch[0]['tensor'][5], str):
            nodes_or_str = torch.stack([item['tensor'][5] for item in batch])
        else:
            nodes_or_str = [item['tensor'][5] for item in batch]
        graphs = [item['graph'] for item in batch]

         
        from torch_geometric.data import Batch
        batched_graphs = Batch.from_data_list(graphs)

         
        first_any_values = batch[0]['tensor'][4]   
        if isinstance(first_any_values[0], str) or isinstance(first_any_values, str) or first_any_values[0] is None:
            mulpts_coords = [item['tensor'][4] for item in batch]
        else:
            mulpts_coords = self._process_any_values(batch)
            
        return {'graph': batched_graphs, 'tensor': (
            images, xy, targets, nns, mulpts_coords, nodes_or_str)}



    def _process_any_values(self, batch):
        first_any_values = batch[0]['tensor'][6]
        max_points = len(first_any_values)
        batch_size = len(batch)
         
        batched_any_values = []

        for point_idx in range(max_points):
            point_tensors = []
            for item in batch:
                any_values_item = item['tensor'][6]   
                point_tensor = any_values_item[point_idx]   
                point_tensors.append(point_tensor)

             
            stacked_tensor = torch.stack(point_tensors)   
            batched_any_values.append(stacked_tensor)

        return batched_any_values


def create_CADTGCN_dataloader(root='datasets/dwg', split='train', cfg=None, batch_size=1, shuffle=False, logger=None,
                              num_workers=0, drop_last=False, do_norm=False, enable_edge_features=False, 
                              max_prim=8000,
                              pin_memory=False, persistent_workers=False,
                              is_mulpts_sampling=False,
                              scale_dist_sampling=False):

    dataset = CADTGCNDataset(root=root, split=split, cfg=cfg, do_norm=do_norm, logger=logger,
                             enable_edge_features=enable_edge_features, 
                             is_mulpts_sampling=is_mulpts_sampling, 
                             scale_dist_sampling=scale_dist_sampling, max_prim=max_prim)

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size if cfg else batch_size,
        shuffle=shuffle,
        num_workers=cfg.WORKERS if cfg else num_workers,   
        collate_fn=dataset.collate_fn,   
        drop_last=drop_last,
        pin_memory=pin_memory,           
        persistent_workers=persistent_workers,   
    )

    return dataloader


     
     
     
     
     
     
     
     
     

     
     
     
     
     
     
     
     
     
     
     

     
     


