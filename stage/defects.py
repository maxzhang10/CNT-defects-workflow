#用于构建缺陷
from ase import Atom

from numpy.linalg import norm
from ase.io import write
import numpy as np
from ase.build import sort

if __package__:
    from .defect_angles import normalize_sw_direct
else:
    from defect_angles import normalize_sw_direct

def find_nearest(tube, ind1, only_C=True):
    pos_all = tube.positions
    symbols = np.array(tube.get_chemical_symbols())
    if symbols[ind1 - 1] != "C":
        raise ValueError(f"目标原子 {ind1} 不是 C 原子，无法构造 CNT 缺陷。")
    
    
    pos1 = tube.positions[ind1 - 1]
    
    
    # 去掉自己
    mask = np.ones(len(pos_all), dtype=bool)
    mask[ind1 - 1] = False
    # 计算所有原子的距离 ,pos_all[mask]——形状从 (N,3) 变成 (N-1,3)。
    # np.linalg.norm 意义是 用 NumPy 的线性代数子模块的范数函数
    
    # 找到最近的三个。np.argsort(dists)[:3]将dists按数值大小排序后 取最小的前三个
    # np.where(mask)[0]的0是为了把元组中的数组提取出来

    if only_C:
        mask &= (symbols == "C")

    
    candidate_indices = np.where(mask)[0]   
    dists = np.linalg.norm(pos_all[mask] - pos1, axis=1)   

    if len(candidate_indices) < 3:
        raise ValueError(
            f"目标原子 {ind1} 周围可用的 C 近邻不足 3 个。"
        ) 
    order = np.argsort(dists)[:3]             #argsort指从小到大排序并且返回索引
    nearest_idx = candidate_indices[order]        # 映射回原始索引
    nearest_dist = dists[order]

    return list(zip(nearest_dist[:3], nearest_idx))

#在tube中序号为ind2的C原子附近加3个H原子,H原子位置在ind2和3个近邻原子的连线上，距离近邻原子固定距离 可修改距离
def add_Hatom(tube, ind2):
    new_tube = tube.copy()
    ind = ind2 - 1
    pos1 = new_tube.positions[ind]
    nearest = find_nearest(new_tube, ind2)
    for i in range(3):
        neighbor_index = nearest[i][1]
        pos_neighbor = new_tube.positions[neighbor_index]
        direction = pos1 - pos_neighbor
        direction /= np.linalg.norm(direction)
        Hpos = pos_neighbor + 0.7 * direction
        new_tube.append(Atom('H', Hpos))
    return new_tube

#用于删除tube中序号为ind3的C原子
def delete_atoms(tube,ind3):
    ind = ind3-1
    new_tube = tube.copy()
    del new_tube[ind]
    return new_tube

#用于删除tube中序号为ind4和ind5的C原子，构造DV缺陷
def delete_DV(tube, ind4, ind5):
    new_tube = tube.copy()
    # 永远从大索引删到小索引，避免任何索引重排风险
    for k in sorted([ind4 - 1, ind5 - 1], reverse=True):
        del new_tube[k]
    return new_tube
def rotate_vector(v, axis, theta):
    """绕任意轴旋转向量 v，右手法则，θ 为弧度"""
    axis = axis / np.linalg.norm(axis)
    v_rot = (v * np.cos(theta) +
             np.cross(axis, v) * np.sin(theta) +
             axis * np.dot(axis, v) * (1 - np.cos(theta)))
    return v_rot

def _sw_rotation(tube, ind1, ind2):
    """Return the midpoint, outward radial axis and final C–C bond vector."""
    r1, r2 = tube.positions[ind1 - 1], tube.positions[ind2 - 1]
    center = 0.5 * (r1 + r2)
    # 从管轴指向键中点的径向即局部管壁法向。连续造缺陷时沿用初始管轴。
    axis_xy = tube.info.get("cnt_axis_xy")
    if axis_xy is None:
        axis_xy = tube.positions[tube.numbers == 6, :2].mean(axis=0)
    axis = np.zeros(3)
    axis[:2] = center[:2] - axis_xy
    if np.linalg.norm(axis) < 1e-6:
        raise ValueError("键中点位于管轴上，无法定义径向旋转轴")
    return center, axis, rotate_vector(r2 - r1, axis, np.pi / 2)


def add_57(tube, ind1, ind2):
    """绕键中点的径向轴旋转 90°，形成 Stone–Wales 缺陷。"""
    center, _, bond = _sw_rotation(tube, ind1, ind2)
    new_tube = tube.copy()
    new_tube.positions[ind1 - 1] = center - bond / 2
    new_tube.positions[ind2 - 1] = center + bond / 2
    return new_tube


def select_sw_bond(tube, center, SW_direct="random", rng=None, neighbor_rank=None, *,
                   classify_random=False):
    """Select by the final undirected bond angle, independent of atom ordering."""
    mode = normalize_sw_direct(SW_direct)
    neighbors = find_nearest(tube, center)
    if neighbor_rank is not None and mode != "random":
        raise ValueError("显式 neighbor_rank 不能与指定的 SW_direct 方向同时使用")
    if neighbor_rank is None and mode == "random":
        if rng is None:
            rng = np.random.default_rng()
        neighbor_rank = int(rng.integers(len(neighbors)))

    candidates = []
    ranks = range(len(neighbors))
    if neighbor_rank is not None and not classify_random:
        ranks = [int(neighbor_rank)]
    for rank in ranks:
        partner = int(neighbors[rank][1]) + 1
        _, radial, bond = _sw_rotation(tube, center, partner)
        angle = float(np.degrees(np.arctan2(norm(bond[:2]), abs(bond[2]))))
        # Orient the undirected bond toward +z. Positive tilt follows increasing
        # azimuth even across the atan2 seam or when the endpoints are exchanged.
        circumferential = radial[0] * bond[1] - radial[1] * bond[0]
        tilt = 1 if circumferential * bond[2] >= 0 else -1
        if angle < 1e-8 or 90 - angle < 1e-8:
            tilt = 0
        candidates.append(dict(neighbor_rank=rank, neighbor_index=partner,
                               rotated_angle_deg=angle, tilt_sign=tilt))
    if len(candidates) == 1:
        return candidates[0]
    angle_tol_deg = 1e-6
    if mode == "random":
        # Keep the sampled bond, including either tilt of a symmetry-related pair.
        selected = candidates[neighbor_rank]
        angles = [c["rotated_angle_deg"] for c in candidates]
        angle = selected["rotated_angle_deg"]
        if angle - min(angles) <= angle_tol_deg:
            selected["sw_orientation"] = "ax"
        elif max(angles) - angle <= angle_tol_deg:
            selected["sw_orientation"] = "he"
        else:
            selected["sw_orientation"] = "mid"
        return selected
    extremum = min if mode == "ax" else max
    target = extremum(c["rotated_angle_deg"] for c in candidates)
    # Allow for roundoff when symmetry gives two equal and opposite tilts.
    tied = [c for c in candidates if abs(c["rotated_angle_deg"] - target) <= angle_tol_deg]
    return max(tied, key=lambda c: c["tilt_sign"])

 #构造 divacancy：删除 index1 (1-based) 和它的第 neighbor_rank 个最近邻
def CNT_DV(tube,index1,neighbor_rank=1):
    #因为在find_nearest已经考虑了坐标序数错位1，此处的index 从1开始！！
    near_list = find_nearest(tube,index1)
    nb0 = near_list[neighbor_rank][1]    #nb0 指的是三个近邻原子里的0号，可以修改neighbor_rank为 1、2 来改变DV缺陷方向
    tube_DV = delete_DV(tube, index1,nb0+1)  #是从0开始计数 所以要加一
    return tube_DV
def CNT_MVH (tube, index2):
    tube_MVH = delete_atoms(add_Hatom(tube, index2), index2) 
    #Atoms.append() 只会把新原子加在列表末尾，所以先加H没问题，不会改变C的索引
    return tube_MVH

def CNT_5775(tube, index3, neighbor_rank=None, rng=None, SW_direct="random"):
    choice = select_sw_bond(tube, index3, SW_direct, rng, neighbor_rank)
    return add_57(tube, index3, choice["neighbor_index"])



