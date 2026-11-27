"""
HiConSpot Model
Pointcept detached version

Author: Han Lin (hcl0jf26@gmail.com)
Please cite our work if the code is helpful to you.
"""
import math
import warnings
from collections import defaultdict

from torch.nn import functional as F
import torch
import torch.nn as nn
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


def get_sted_angle(start_point, end_point, center_point, z):
     
    x1, y1 = start_point
    x2, y2 = end_point
    x0, y0 = center_point

    start_vec = (x1 - x0, y1 - y0)
    end_vec = (x2 - x0, y2 - y0)

     
    start_rad = math.atan2(start_vec[1], start_vec[0])
    end_rad = math.atan2(end_vec[1], end_vec[0])

     
    def to_positive_degrees(rad):
        deg = math.degrees(rad)
        return deg % 360

    start_angle = to_positive_degrees(start_rad)
    end_angle = to_positive_degrees(end_rad)
    stp, edp = start_point, end_point

    if z == 1:   
        if end_angle <= start_angle:
            end_angle += 360
    elif z == -1:   
        start_angle, end_angle = end_angle, start_angle
        stp, edp = end_point, start_point
        if end_angle <= start_angle:
            end_angle += 360

    return start_angle, end_angle, stp, edp


def vert_align_optimized_G1(
        feats: Union[torch.Tensor, List[torch.Tensor]],
        point_tensors: List[torch.Tensor],
        interp_mode: str = 'bilinear',
        padding_mode: str = 'zeros',
        align_corners: bool = True,
        pool_method: str = 'max_avg',):

    if torch.is_tensor(feats):
        feats = [feats]
    device = feats[0].device
    batch_size = feats[0].shape[0]
    max_points = len(point_tensors)
    v_points = point_tensors[0].shape[1]
     
    all_points = torch.stack(point_tensors, dim=0)
     
    grid = all_points.transpose(0, 1).reshape(batch_size, 1, -1, 2).to(device)

    grid_norm = grid.clone()
    grid_norm[..., 0] = 2 * grid_norm[..., 0] - 1
    grid_norm[..., 1] = -1 * (2 * grid_norm[..., 1] - 1)   

    sampled_list = []
    for feat in feats: 
        s = F.grid_sample(feat, grid_norm, mode=interp_mode,
                          padding_mode=padding_mode, align_corners=align_corners)
        sampled_list.append(s.squeeze(2).transpose(1, 2))   

    all_sampled_features = torch.cat(sampled_list, dim=-1)   
     
    all_sampled_features = all_sampled_features.view(batch_size, max_points, v_points, -1)
     
    valid_mask = (all_points.transpose(0, 1).to(device) != -1.0).any(dim=-1, keepdim=True)

    masked_features = all_sampled_features * valid_mask.float()

    if pool_method == 'max':
        inf_mask = all_sampled_features.masked_fill(~valid_mask, float('-inf'))
        combined_feats = inf_mask.max(dim=1)[0]
        combined_feats = torch.where(combined_feats == float('-inf'),
                                     torch.zeros_like(combined_feats),
                                     combined_feats)

    elif pool_method == 'sum':
        combined_feats = masked_features.sum(dim=1)

    elif pool_method == 'avg':
        sum_f = masked_features.sum(dim=1)
        count = valid_mask.float().sum(dim=1).clamp(min=1.0)
        combined_feats = sum_f / count

    elif pool_method == 'max_avg' or pool_method == 'max_avg_cat':
        inf_mask = all_sampled_features.masked_fill(~valid_mask, float('-inf'))
        max_f = inf_mask.max(dim=1)[0]
        max_f = torch.where(max_f == float('-inf'), torch.zeros_like(max_f), max_f)
        sum_f = masked_features.sum(dim=1)
        count = valid_mask.float().sum(dim=1).clamp(min=1.0)
        avg_f = sum_f / count

        if pool_method == 'max_avg':
            combined_feats = max_f + avg_f
        else:
            combined_feats = torch.cat([max_f, avg_f], dim=-1)

    return combined_feats   


class get_sampled_points_by_ndft:
    def __init__(
            self, scale_threshhold: list = None,
            scale_dist_sampling: bool = True,
            max_points=None,
        ):
        self.scale_dist_sampling = scale_dist_sampling
        self.max_points = max_points
        if scale_threshhold is None:
             
            self.SCALE_THRESHOLDS = [
                (0.00, 0.10, 0.005, 1),
                (0.10, 0.40, 0.010, 20),
                (0.40, 1.00, 0.020, 40),
            ]
        else:
            self.SCALE_THRESHOLDS = scale_threshhold

    def _convert_svg2cad(self, pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:

        out = []
        for (x, y) in pts:
            if abs(x + 1.0) < 1e-8 and abs(y + 1.0) < 1e-8:
                 
                out.append((x, y))
            else:
                out.append((x, 1.0 - y))
        return out

    def get_fixed_length_pointsets(self, nd_ft_list: List[List[float]], max_points: int = None,
                                   arc_type="center", size=(1200, 1200)) -> List[List[Tuple[float, float]]]:
        PAD_VALUE = (-1.0, -1.0)
         
        sampled_points = self.get_sampled_points_from_center_by_scale_nd_ft(
                nd_ft_list=nd_ft_list, arc_type=arc_type, size=size)
         
        if self.max_points is None:
            max_points = max(len(points) for points in sampled_points)
        else:
            max_points = self.max_points
         
        fixed_length_points = []
        for points in sampled_points:
            current_length = len(points)
            if current_length >= max_points:
                 
                fixed_points = points[:max_points]
            else:
                 
                fixed_points = points + [PAD_VALUE] * (max_points - current_length)
             
            fixed_points = self._convert_svg2cad(fixed_points)
            fixed_length_points.append(fixed_points)
        return fixed_length_points

    def get_sampled_points_from_center_by_scale_nd_ft(self, nd_ft_list: List[List[float]], arc_type="center",
                                                      size=(1200, 1200)) -> List[List[Tuple[float, float]]]:
        all_sampled_points = []

        for nd_ft in nd_ft_list:
            entity_type = nd_ft[7:]   

            if entity_type == [1, 0, 0, 0]:   
                sampled_points = self._sample_line_segment(nd_ft)
            elif entity_type == [0, 1, 0, 0]:   
                if arc_type == "center":
                    sampled_points = self._sample_arc_segment_center(nd_ft, size)
                else:
                    sampled_points = self._sample_arc_segment_mid(nd_ft, size)
            elif entity_type == [0, 0, 1, 0]:   
                sampled_points = self._sample_circle(nd_ft)
            elif entity_type == [0, 0, 0, 1]:   
                sampled_points = self._sample_ellipse(nd_ft)
            else:
                 
                sampled_points = []

            all_sampled_points.append(sampled_points)

        return all_sampled_points

    def _sample_line_segment(self, nd_ft: List[float]) -> List[Tuple[float, float]]:
        length = nd_ft[0]   
        cx, cy = nd_ft[1], nd_ft[2]   
        x1, y1, x2, y2 = nd_ft[3], nd_ft[4], nd_ft[5], nd_ft[6]   

        sampled_points = []
         
        dx = x2 - x1
        dy = y2 - y1
        if length > 0:
            unit_dx = dx / length
            unit_dy = dy / length
        else:
            unit_dx, unit_dy = 0, 0

        num_points = self._get_sample_count_by_length(length)
         
        if self.max_points is not None and num_points > self.max_points:
            num_points = self.max_points

        if length < 0.005:
            sampled_points.append((cx, cy))
            return sampled_points
        elif 0.005 <= length < 0.01:
            sampled_points.append((cx, cy))
            sampled_points.append((x1, y1))
            sampled_points.append((x2, y2))
            return sampled_points

        sampled_points.append((cx, cy))   

        if num_points > 1:
            steps_from_center = (num_points - 1) // 2
            if steps_from_center > 0:
                step_ratio = 1.0 / steps_from_center
            else:
                step_ratio = 1.0

            for step in range(1, steps_from_center + 1):
                ratio = step * step_ratio
                dist = ratio * (length / 2)
                 
                x_pos = cx + dist * unit_dx
                y_pos = cy + dist * unit_dy
                sampled_points.append((x_pos, y_pos))
                 
                x_neg = cx - dist * unit_dx
                y_neg = cy - dist * unit_dy
                sampled_points.append((x_neg, y_neg))

        return sampled_points

    def _sample_arc_segment_center(self, nd_ft: List[float], size) -> List[Tuple[float, float]]:
        length = nd_ft[0]   
        cx, cy = nd_ft[1], nd_ft[2]   
        start_x, start_y, end_x, end_y = nd_ft[3], nd_ft[4], nd_ft[5], nd_ft[6]   

        sampled_points = []

        radius = math.sqrt((start_x - cx) ** 2 + (start_y - cy) ** 2)
         
        stp, edp, cp = (start_x * size[0], start_y * size[1]), (end_x * size[0], end_y * size[1]), (cx * size[0], cy * size[1])
        start_angle, end_angle, stp, edp = get_sted_angle(stp, edp, cp, z=1)
        start_rad = start_angle * math.pi / 180
        end_rad = end_angle * math.pi / 180
         
        if end_rad < start_rad:
            end_rad += 2 * math.pi
         
        mid_rad = (start_rad + end_rad) / 2
         
        num_points = self._get_sample_count_by_length(length)
        if self.max_points is not None and num_points > self.max_points:
            num_points = self.max_points
         
        if num_points == 1:
            x_mid = cx + radius * math.cos(mid_rad)
            y_mid = cy + radius * math.sin(mid_rad)
            sampled_points.append((x_mid, y_mid))
            return sampled_points
         
        angle_span = end_rad - start_rad
        step_rad = angle_span / (num_points - 1)
         
        radians = []
        center_index = (num_points - 1) // 2

        for i in range(num_points):
            if i <= center_index:
                rad = mid_rad - (center_index - i) * step_rad
            else:
                rad = mid_rad + (i - center_index) * step_rad
            radians.append(rad)
         
        for rad in radians:
            x = cx + radius * math.cos(rad)
            y = cy + radius * math.sin(rad)
            sampled_points.append((x, y))

        return sampled_points

    def _sample_arc_segment_mid(self, nd_ft: List[float], size) -> List[Tuple[float, float]]:
        length = nd_ft[0]   
        mid_x, mid_y = nd_ft[1], nd_ft[2]   
        start_x, start_y, end_x, end_y = nd_ft[3], nd_ft[4], nd_ft[5], nd_ft[6]   

        sampled_points = []
         
        circle_result = self.calculate_circle_from_three_points(
            (start_x, start_y), (mid_x, mid_y), (end_x, end_y)
        )

        if circle_result:
            center, radius = circle_result
        else:
            return self._sample_line_segment_fallback(nd_ft)
         
        stp, edp, cp = (start_x * size[0], start_y * size[1]), (end_x * size[0], end_y * size[1]), (center[0] * size[0], center[1] * size[1])
        start_angle, end_angle, stp, edp = get_sted_angle(stp, edp, cp, z=1)
        start_angle_rad, end_angle_rad = math.radians(start_angle), math.radians(end_angle)
         
        if end_angle_rad < start_angle_rad:
            end_angle_rad += 2 * math.pi
         
        num_points = self._get_sample_count_by_length(length)
        if self.max_points is not None and num_points > self.max_points:
            num_points = self.max_points

        if num_points == 1:
             
            sampled_points.append((mid_x, mid_y))
            return sampled_points
        elif num_points == 3:
             
            sampled_points.append((mid_x, mid_y))
            sampled_points.append((start_x, start_y))
            sampled_points.append((end_x, end_y))
            return sampled_points
        else:
             
            angle_span = end_angle_rad - start_angle_rad
            step_angle = angle_span / (num_points - 1)

            for i in range(num_points):
                angle = start_angle_rad + i * step_angle
                x = center[0] + radius * math.cos(angle)
                y = center[1] + radius * math.sin(angle)
                sampled_points.append((x, y))

            return sampled_points

    def _sample_circle(self, nd_ft: List[float]) -> List[Tuple[float, float]]:
        circumference = nd_ft[0]   
        cx, cy = nd_ft[1], nd_ft[2]   
        left_x, left_y, right_x, right_y = nd_ft[3], nd_ft[4], nd_ft[5], nd_ft[6]   

        sampled_points = []
         
        radius = math.sqrt((right_x - cx) ** 2 + (right_y - cy) ** 2)
         
        num_points = self._get_sample_count_by_length(circumference)
        if self.max_points is not None and num_points > self.max_points:
            num_points = self.max_points
         
        if num_points == 1:
            sampled_points.append((cx, cy))
            return sampled_points
         
        sampled_points.append((cx, cy))   
         
        for i in range(num_points - 1):
            angle = 2 * math.pi * i / (num_points - 1)   
            x = cx + radius * math.cos(angle)
            y = cy + radius * math.sin(angle)
            sampled_points.append((x, y))

        return sampled_points

    def _sample_ellipse(self, nd_ft: List[float]) -> List[Tuple[float, float]]:
        length_sum = nd_ft[0]   
        cx, cy = nd_ft[1], nd_ft[2]   
        major_axis_end_x, major_axis_end_y = nd_ft[3], nd_ft[4]   
        minor_axis_end_x, minor_axis_end_y = nd_ft[5], nd_ft[6]   

        sampled_points = []
         
        a = math.sqrt((major_axis_end_x - cx) ** 2 + (major_axis_end_y - cy) ** 2)   
        b = math.sqrt((minor_axis_end_x - cx) ** 2 + (minor_axis_end_y - cy) ** 2)   
        h = (a - b) ** 2 / (a + b) ** 2

        rotation = math.atan2(major_axis_end_y - cy, major_axis_end_x - cx)

        c = math.pi * (a + b) * (1 + 3 * (h ** 2) / math.sqrt(4 - 3 * (h ** 2)))

        num_points = self._get_sample_count_by_length(c)
        if self.max_points is not None and num_points > self.max_points:
            num_points = self.max_points

        if num_points == 1:
            sampled_points.append((cx, cy))
            return sampled_points

        sampled_points.append((cx, cy))   

        for i in range(num_points - 1):
            angle = 2 * math.pi * i / (num_points - 1)   

            x_rotated = a * math.cos(angle) * math.cos(rotation) - b * math.sin(angle) * math.sin(rotation)
            y_rotated = a * math.cos(angle) * math.sin(rotation) + b * math.sin(angle) * math.cos(rotation)
            x = cx + x_rotated
            y = cy + y_rotated
            sampled_points.append((x, y))

        return sampled_points

    def _get_sample_count_by_length(
        self, length: float, 
        step_distance: float = 0.014,) -> int:
        num_points = 1   
        step_distance = self.step_distance if self.step_distance else step_distance
         
        if self.scale_dist_sampling:
            for min_len, max_len, step, points_count in self.SCALE_THRESHOLDS:
                if min_len <= length < max_len:
                    min_points = points_count
                    half_length = length / 2
                    max_steps = int(half_length / step)
                    num_points += max_steps * 2
                    if num_points < min_points:
                        num_points = min_points
                    break

            if length >= 1.0:
                num_points = self.max_points if self.max_points is not None else 31   

        if self.max_points is not None and num_points > self.max_points:
            num_points = self.max_points

        return num_points

    def _sample_line_segment_fallback(self, nd_ft):
        length = nd_ft[0]   
        cx, cy = (nd_ft[3] + nd_ft[5])/2, (nd_ft[4] + nd_ft[6])/2   
        x1, y1, x2, y2 = nd_ft[3], nd_ft[4], nd_ft[5], nd_ft[6]   

        sampled_points = []
        num_points = self._get_sample_count_by_length(length)
         
        dx = x2 - x1
        dy = y2 - y1
        if length > 0:
            unit_dx = dx / length
            unit_dy = dy / length
        else:
            unit_dx, unit_dy = 0, 0

         
        if length < 0.05:
            sampled_points.append((cx, cy))
            return sampled_points
        elif 0.05 <= length < 0.1:
            sampled_points.append((cx, cy))
            sampled_points.append((x1, y1))
            sampled_points.append((x2, y2))
            return sampled_points

         
        sampled_points.append((cx, cy))

        if num_points > 1:
            steps_from_center = (num_points - 1) // 2
            if steps_from_center > 0:
                step_ratio = 1.0 / steps_from_center
            else:
                step_ratio = 1.0

            for step in range(1, steps_from_center + 1):
                ratio = step * step_ratio
                dist = ratio * (length / 2)

                 
                x_pos = cx + dist * unit_dx
                y_pos = cy + dist * unit_dy
                sampled_points.append((x_pos, y_pos))

                x_neg = cx - dist * unit_dx
                y_neg = cy - dist * unit_dy
                sampled_points.append((x_neg, y_neg))

        return sampled_points

    def calculate_circle_from_three_points(self, p1, p2, p3):

        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
         
        if abs((y2 - y1) * (x3 - x2) - (y3 - y2) * (x2 - x1)) < 1e-10:
            return None
        A = x2 - x1
        B = y2 - y1
        C = x3 - x1
        D = y3 - y1
        E = A * (x1 + x2) + B * (y1 + y2)   
        F = C * (x1 + x3) + D * (y1 + y3)   
        G = 2 * (A * (y3 - y2) - B * (x3 - x2))   

        if abs(G) < 1e-10:
            return None
         
        center_x = (D * E - B * F) / G
        center_y = (A * F - C * E) / G
         
        radius = math.sqrt((x1 - center_x) ** 2 + (y1 - center_y) ** 2)

        return (center_x, center_y), radius

