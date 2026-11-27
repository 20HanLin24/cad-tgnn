"""
HiConSpot Model
Pointcept detached version

Author: Han Lin (hcl0jf26@gmail.com)
Please cite our work if the code is helpful to you.
"""

import torch

def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst
    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def calculate_angle_between_segments(seg1, seg2):

    vec1 = seg1[2:] - seg1[:2]
    vec2 = seg2[2:] - seg2[:2]

    norm1 = torch.norm(vec1)
    norm2 = torch.norm(vec2)
    if norm1 < 1e-10 or norm2 < 1e-10:
        return torch.tensor(0.0)

    cos_angle = torch.abs(torch.dot(vec1, vec2)) / (norm1 * norm2)
    cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
    return torch.acos(cos_angle)


def calculate_length_ratio(seg1, seg2):

    len1 = torch.norm(seg1[2:] - seg1[:2])
    len2 = torch.norm(seg2[2:] - seg2[:2])
    if len1 + len2 < 1e-8:
        return torch.tensor(0.5)
    return len1 / (len1 + len2)


def are_segments_connected(a1, a2, b1, b2, tol) -> bool:

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def _distance(p1, p2) -> float:
        x1, y1 = p1[0], p1[1]
        x2, y2 = p2[0], p2[1]
        return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5

    def point_on_segment(p, s1, s2):
        seg_len = _distance(s1, s2)
        if seg_len == 0:
            return _distance(p, s1) <= tol
        if abs(cross(p, s1, s2)) / (seg_len + 1e-12) > tol:
            return False
        return (min(s1[0], s2[0]) - tol <= p[0] <= max(s1[0], s2[0]) + tol and
                min(s1[1], s2[1]) - tol <= p[1] <= max(s1[1], s2[1]) + tol)

    def segments_collapse():
        if max(a1[0], a2[0]) < min(b1[0], b2[0]) - tol: return False
        if min(a1[0], a2[0]) > max(b1[0], b2[0]) + tol: return False
        if max(a1[1], a2[1]) < min(b1[1], b2[1]) - tol: return False
        if min(a1[1], a2[1]) > max(b1[1], b2[1]) + tol: return False

        c1 = cross(a1, a2, b1)
        c2 = cross(a1, a2, b2)
        a_len = _distance(a1, a2)
        if a_len == 0:
            cond_res1, cond_res2 = abs(c1), abs(c2)
        else:
            cond_res1, cond_res2 = abs(c1) / a_len, abs(c2) / a_len

        if cond_res1 < tol and cond_res2 < tol:
            a_minx, a_miny = min(a1[0], a2[0]), min(a1[1], a2[1])
            a_maxx, a_maxy = max(a1[0], a2[0]), max(a1[1], a2[1])
            b_minx, b_miny = min(b1[0], b2[0]), min(b1[1], b2[1])
            b_maxx, b_maxy = max(b1[0], b2[0]), max(b1[1], b2[1])
            return not (a_maxx < b_minx - tol or b_maxx < a_minx - tol or
                        a_maxy < b_miny - tol or b_maxy < a_miny - tol)
        return False

    return (point_on_segment(a1, b1, b2) or point_on_segment(a2, b1, b2) or
            point_on_segment(b1, a1, a2) or point_on_segment(b2, a1, a2) or
            segments_collapse())


def calculate_geometric_relations(seg1, seg2, tol=1e-5, angle_tol=0.03):
    """
    [垂直, 正交, 平行, 端点相连, 一般相接, 相离]
    """
    vec1 = seg1[2:] - seg1[:2]
    vec2 = seg2[2:] - seg2[:2]

    norm1 = torch.norm(vec1)
    norm2 = torch.norm(vec2)
    if norm1 < tol or norm2 < tol:
        return torch.tensor([0, 0, 0, 0, 0, 1])

    dot_product = torch.dot(vec1, vec2)
    cross_product = vec1[0] * vec2[1] - vec1[1] * vec2[0]
    cos_angle = dot_product / (norm1 * norm2)
    sin_angle = cross_product / (norm1 * norm2)
    cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
    sin_angle = torch.clamp(sin_angle, -1.0, 1.0)

    endpoints1 = [seg1[:2], seg1[2:]]
    endpoints2 = [seg2[:2], seg2[2:]]
    is_end_connected = False
    for ep1 in endpoints1:
        for ep2 in endpoints2:
            if torch.norm(ep1 - ep2) < tol:
                is_end_connected = True
                break
        if is_end_connected:
            break
    is_connected = are_segments_connected(seg1[:2], seg1[2:], seg2[:2], seg2[:2], tol)

    is_vertical = torch.abs(cos_angle) < angle_tol and is_end_connected
    is_orthogonal = torch.abs(cos_angle) < angle_tol and is_connected
    is_parallel = torch.abs(sin_angle) < angle_tol and not is_connected

    if is_vertical:
        return torch.tensor([1, 0, 0, 0, 0, 0])
    elif is_orthogonal:
        return torch.tensor([0, 1, 0, 0, 0, 0])
    elif is_parallel:
        return torch.tensor([0, 0, 1, 0, 0, 0])
    elif is_end_connected:
        return torch.tensor([0, 0, 0, 1, 0, 0])
    elif is_connected:
        return torch.tensor([0, 0, 0, 0, 1, 0])
    else:
        return torch.tensor([0, 0, 0, 0, 0, 1])


def get_knn_with_geometric_relations(segments, max_degree=128, thresh=0.0025, k=3, tol=1e-5, dist_tol=1e-5, angle_tol=0.03):
    segments = torch.tensor(segments, dtype=torch.float64)
    n = segments.shape[0]
    if n == 0:
        return {
            "nns_list": [],
            "thresh_nns_list": [],
            "dist_in_thresh_list": [],
            "geometric_relations_list": []
        }

    starts = segments[:, :2]
    ends = segments[:, 2:]
    all_points = torch.cat([starts, ends], dim=0)

    point_on_segment = torch.zeros((n, n), dtype=torch.bool)
    for i in range(n):
        s_i = starts[i]
        e_i = ends[i]
        seg_vec = e_i - s_i
        seg_len_sq = torch.dot(seg_vec, seg_vec)
        if seg_len_sq < tol ** 2:
            is_coincident = torch.norm(all_points - s_i, dim=1) < tol
            point_on_segment[i] = is_coincident[:n] | is_coincident[n:]
            continue
        vec_to_start = all_points - s_i
        cross = vec_to_start[:, 0] * seg_vec[1] - vec_to_start[:, 1] * seg_vec[0]
        dot_product = torch.abs(torch.sum(vec_to_start * seg_vec, dim=1))
        seg_norm = torch.norm(seg_vec)
        on_segment = (torch.abs(cross) / seg_norm < dist_tol) & (dot_product >= -dist_tol) & (dot_product <= seg_len_sq + dist_tol)
        start_on_seg = on_segment[:n]
        end_on_seg = on_segment[n:]
        point_on_segment[i] = start_on_seg | end_on_seg

    nns_list = []
    thresh_nns_list = []
    dist_in_thresh_list = []
    geometric_relations_list = []

    for i in range(n):
        seg = segments[i]
        i_start = seg[:2].unsqueeze(0).unsqueeze(0)
        i_end = seg[2:].unsqueeze(0).unsqueeze(0)
        p_start = segments[:, :2].unsqueeze(0)
        p_end = segments[:, 2:].unsqueeze(0)

        dist_istart_pstart = square_distance(i_start, p_start)[0, :]
        dist_istart_pend = square_distance(i_start, p_end)[0, :]
        dist_iend_pstart = square_distance(i_end, p_start)[0, :]
        dist_iend_pend = square_distance(i_end, p_end)[0, :]

        dist_cat = torch.cat([dist_istart_pstart, dist_istart_pend, dist_iend_pstart, dist_iend_pend], dim=0)
        dist_min = torch.min(dist_cat, dim=0)[0]
        dist_min[point_on_segment[i]] = 0.0

        dist_in_thresh = dist_min.clone()
        thresh_element_num = int(torch.sum(dist_in_thresh <= thresh))
        distzero_num = int(torch.sum(dist_in_thresh == 0))

        near_idx = dist_min.argsort()[:max_degree].numpy().tolist()
        dist_sorted_thresh = dist_in_thresh.sort()
        thresh_near_values = dist_sorted_thresh.values[:thresh_element_num].numpy().tolist()
        thresh_near_idx = dist_sorted_thresh.indices[:thresh_element_num].numpy().tolist()

         
        if thresh_element_num > k:
            if distzero_num > k:
                thresh_near_idx = thresh_near_idx[:distzero_num]
                thresh_near_values = thresh_near_values[:distzero_num]
            else:
                thresh_near_idx = thresh_near_idx[:k+1]
                thresh_near_values = thresh_near_values[:k+1]

         
        seg_i = segments[i]
        geo_rels = []
        for j in thresh_near_idx:
            if j == i:
                rel = torch.tensor([0, 0, 0, 0, 0, 0])
            else:
                seg_j = segments[j]
                rel = calculate_geometric_relations(seg_i, seg_j, dist_tol, angle_tol=angle_tol)
            geo_rels.append(rel.numpy())

        nns_list.append(near_idx)
        thresh_nns_list.append(thresh_near_idx)
        dist_in_thresh_list.append(thresh_near_values)
        geometric_relations_list.append(geo_rels)

    return {
        "nns_list": nns_list,
        "thresh_nns_list": thresh_nns_list,
        "dist_in_thresh_list": dist_in_thresh_list,
        "geometric_relations_list": geometric_relations_list
    }

