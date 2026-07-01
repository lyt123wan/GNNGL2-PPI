import re

import torch
from torch_cluster import random_walk
from torch_geometric.data import Data
from torch_sparse import SparseTensor  # for propagation


"""
子图构造工具。

这个项目的模型不只在原始 PPI 图上做一次消息传递，还会先为每个原始节点
构造一个局部子图，然后把所有局部子图打包成一个互不连通的大图，交给
SubgraphGNNKernel 编码。

下面几个张量是理解本文件的关键：
    node_mask: [num_subgraphs, num_nodes]
        node_mask[i, j] 表示“原始节点 j 是否属于以原始节点 i 为中心的子图”。

    edge_mask: [num_subgraphs, num_edges]
        edge_mask[i, e] 表示“原始边 e 是否属于以原始节点 i 为中心的子图”。

    subgraphs_nodes: [2, num_node_copies]
        node_mask 的稀疏 COO 表示。第 0 行是子图编号，第 1 行是原始节点编号。
        同一个原始节点如果出现在多个子图里，会在这里出现多次。

    subgraphs_edges: [2, num_edge_copies]
        edge_mask 的稀疏 COO 表示。第 0 行是子图编号，第 1 行是原始边编号。

    combined_subgraphs: [2, num_combined_edges]
        把所有子图合并后的 edge_index。这里的节点编号不是原始图节点编号，
        而是“节点副本”的紧凑编号。
"""


class SubgraphsData(Data):
    """
    PyG Data 的子类，用来告诉 PyTorch Geometric 如何 batch 自定义字段。

    PyG 的 DataLoader 会把多个图的张量拼接到一起。普通 edge_index 怎么加
    节点偏移量，PyG 已经内置知道；但本项目新增了 subgraphs_*、
    combined_subgraphs 等索引张量，所以需要在 __inc__ / __cat_dim__ 里补充
    它们的拼接规则。
    """

    def __inc__(self, key, value, *args, **kwargs):
        # 当前这张原始图的节点数和边数。后面 batch 多张图时，引用原始节点 /
        # 原始边的 mapper 张量都要按这两个数量做偏移。
        num_nodes = self.num_nodes
        num_edges = self.edge_index.size(-1)#[2,N_edges]->[N_edges,2]

        if bool(re.search('(combined_subgraphs)', key)):
            # combined_subgraphs 是“合并后的子图大图”的 edge_index。
            # 它引用的是节点副本编号，也就是 subgraphs_nodes_mapper 的行号，
            # 因此下一张图的 combined_subgraphs 要整体加上当前图的节点副本数。
            return getattr(self, key[:-len('combined_subgraphs')] + 'subgraphs_nodes_mapper').size(0)
        elif bool(re.search('(subgraphs_batch)', key)):
            # subgraphs_batch 为每个节点副本记录它属于哪个子图，取值通常是
            # 0..num_subgraphs-1。batch 下一张图时，要从当前最大子图编号之后接上。
            return 1 + getattr(self, key)[-1]
        elif bool(re.search('(nodes_mapper)|(selected_supernodes)', key)):
            # 这些字段存的是原始图节点编号，所以偏移量是原始节点数。
            return num_nodes
        elif bool(re.search('(edges_mapper)', key)):
            # 这些字段存的是原始图边编号，所以偏移量是原始边数。
            # batched_edge_attr[subgraphs_edges_mapper] should be
            # batched_combined_subgraphs_edge_attr.
            return num_edges
        else:
            return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if bool(re.search('(combined_subgraphs)', key)):
            # edge_index 的形状是 [2, num_edges]，batch 时应该沿边这一维拼接。
            return -1
        else:
            return super().__cat_dim__(key, value, *args, **kwargs)


def k_hop_subgraph(edge_index, num_nodes, num_hops):
    """
    为每个节点构造 k-hop 局部子图的 dense mask。

    对每个中心节点 i，返回的 node_mask[i] 会标记哪些原始节点在 num_hops
    步传播范围内。这里的传播方向由 edge_index 的方向决定；如果原图是无向图
    或 edge_index 已经包含双向边，那它就是通常意义上的 k-hop 邻域。

    Returns:
        node_mask: [num_nodes, num_nodes]，bool 矩阵。
        hop_indicator: [num_nodes, num_nodes]，整数矩阵。
            hop_indicator[i, j] 表示节点 j 到中心节点 i 的最短 hop 距离；
            如果在 num_hops 内不可达，则为 -1。
    """
    print('==============k_hop_subgraph==================')

    row, col = edge_index

    # sparse_adj 是邻接矩阵 A，其中 A[row[e], col[e]] = 1。
    # 用 SparseTensor 做矩阵乘法，可以一次性扩展所有节点的可达范围，
    # 避免用 Python 循环逐条边处理。
    sparse_adj = SparseTensor(row=row, col=col, sparse_sizes=(num_nodes, num_nodes))

    # hop_masks[0] 是单位矩阵：每个节点到自己距离为 0。
    # 后续每乘一次邻接矩阵，就相当于沿边多走一步。
    hop_masks = [torch.eye(num_nodes, dtype=torch.bool, device=edge_index.device)]

    # -1 表示“还没有在限定 hop 内到达”。每一轮只填充仍为 -1 的位置，
    # 因此 hop_indicator 保存的是第一次到达时的距离，也就是最短 hop 距离。
    hop_indicator = row.new_full((num_nodes, num_nodes), -1)
    hop_indicator[hop_masks[0]] = 0

    for i in range(num_hops):
        next_mask = sparse_adj.matmul(hop_masks[i].float()) > 0
        hop_masks.append(next_mask)
        hop_indicator[(hop_indicator == -1) & next_mask] = i + 1

    # 上面的矩阵乘法按邻接矩阵方向展开。转置之后，约定为：
    #   第 0 维 / 行：子图中心节点编号
    #   第 1 维 / 列：被纳入这个子图的原始节点编号
    # 后续 edge_mask、to_sparse、模型 forward 都依赖这个约定。
    hop_indicator = hop_indicator.T  # N x N
    node_mask = (hop_indicator >= 0)  # N x N dense mask matrix

    return node_mask, hop_indicator


def combine_subgraphs(edge_index, subgraphs_nodes, subgraphs_edges, num_selected=None, num_nodes=None):
    """
    把所有抽取出来的子图打包成一个互不连通的大 edge_index。

    同一个原始节点可能同时出现在多个子图里。对子图 GNN 来说，
    “节点 7 在子图 3 中的副本”和“节点 7 在子图 12 中的副本”必须是两个
    不同节点，否则不同子图的消息传递会串在一起。

    Args:
        edge_index: 原始图的 edge_index，形状 [2, num_edges]。
        subgraphs_nodes: to_sparse() 产生的节点成员 COO 张量。
        subgraphs_edges: to_sparse() 产生的边成员 COO 张量。
        num_selected: 子图 / 中心节点数量；默认用 subgraphs_nodes 推断。
        num_nodes: 原始图节点数；默认用 subgraphs_nodes 推断。

    Returns:
        combined_subgraphs: 合并后的子图大图 edge_index，节点编号是节点副本编号。
    """
    if num_selected is None:
        num_selected = subgraphs_nodes[0][-1] + 1
    if num_nodes is None:
        num_nodes = subgraphs_nodes[1].max() + 1

    # 先根据 subgraphs_edges 取出每个子图包含的原始边。
    # 此时边的两个端点仍然是“原始节点编号”。
    combined_subgraphs = edge_index[:, subgraphs_edges[1]]

    # node_label_mapper[subgraph_id, original_node_id] -> node_copy_id。
    # 不存在的 pair 保持为 -1；只要 edge_mask 和 node_mask 是一致构造的，
    # 后面不会访问到这些 -1 位置。
    node_label_mapper = edge_index.new_full((num_selected, num_nodes), -1)
    node_label_mapper[subgraphs_nodes[0], subgraphs_nodes[1]] = torch.arange(len(subgraphs_nodes[1]))
    node_label_mapper = node_label_mapper.reshape(-1)

    # 临时把每条边的端点从 original_node_id 变成扁平 pair id：
    #   pair_id = subgraph_id * num_nodes + original_node_id
    # 这样同一个原始节点出现在不同子图时，会被分配到不同编号区间。
    inc = torch.arange(num_selected)*num_nodes
    combined_subgraphs += inc[subgraphs_edges[0]]

    # 再把 pair id 映射成紧凑的节点副本编号 0..num_node_copies-1。
    combined_subgraphs = node_label_mapper[combined_subgraphs]
    return combined_subgraphs


def random_walk_subgraph(edge_index, num_nodes, walk_length, p=1, q=1, repeat=1, cal_hops=True, max_hops=10):
    """
    用 node2vec 风格的随机游走，为每个节点采样一个局部子图。

    和 k_hop_subgraph() 不同，随机游走不会把固定 hop 内的所有节点都拿进来，
    而是从每个节点出发走若干步，只保留走到过的节点。对高度数图来说，
    这可以控制子图大小。

    Args:
        p: 控制是否倾向于立刻走回上一个节点。p 越大，越不容易立即回退。
        q: 控制 BFS / DFS 偏好。q > 1 更偏向近邻；q < 1 更容易走向远处。
        repeat: 每个起点重复随机游走的次数；最终子图取这些游走访问节点的并集。
        cal_hops: 是否额外计算 hop_indicator，供 hop embedding 使用。
        max_hops: 计算 hop_indicator 时最多扩展多少 hop。
    """
    row, col = edge_index
    start = torch.arange(num_nodes, device=edge_index.device)

    # 每次 random_walk 返回 [num_nodes, walk_length + 1]，包含起点自身。
    # repeat 多次后在最后一维拼起来，相当于每个起点有多条游走轨迹。
    walks = [random_walk(row, col,
                         start=start,
                         walk_length=walk_length,
                         p=p, q=q,
                         num_nodes=num_nodes) for _ in range(repeat)]
    walk = torch.cat(walks, dim=-1)

    # node_mask[i, j] = True 表示“从节点 i 出发的任意一次游走访问过节点 j”。
    node_mask = row.new_empty((num_nodes, num_nodes), dtype=torch.bool)
    node_mask.fill_(False)
    node_mask[start.repeat_interleave((walk_length + 1) * repeat), walk.reshape(-1)] = True

    if cal_hops:  # this is fast enough
        # 随机游走只告诉我们哪些节点被采样到了；模型还需要 hop 距离 embedding。
        # 因此这里继续做邻接矩阵扩展，直到所有采样节点都有 hop 值，或达到 max_hops。
        sparse_adj = SparseTensor(row=row, col=col, sparse_sizes=(num_nodes, num_nodes))
        hop_masks = [torch.eye(num_nodes, dtype=torch.bool, device=edge_index.device)]
        hop_indicator = row.new_full((num_nodes, num_nodes), -1)
        hop_indicator[hop_masks[0]] = 0
        for i in range(max_hops):
            next_mask = sparse_adj.matmul(hop_masks[i].float()) > 0
            hop_masks.append(next_mask)
            hop_indicator[(hop_indicator == -1) & next_mask] = i + 1
            if hop_indicator[node_mask].min() != -1:
                break
        return node_mask, hop_indicator
    return node_mask, None


def to_sparse(node_mask, edge_mask, hop_indicator):
    """
    把 dense membership mask 转成更紧凑的 COO 形式。

    dense mask 方便一次性计算，但模型真正需要的是“有哪些节点副本 / 边副本”
    以及它们来自哪个原始节点或原始边。
    """
    # subgraphs_nodes[0] 是子图编号，subgraphs_nodes[1] 是原始节点编号。
    # 每一列代表一个节点副本。
    subgraphs_nodes = node_mask.nonzero().T

    # subgraphs_edges[0] 是子图编号，subgraphs_edges[1] 是原始边编号。
    # 每一列代表一条边在某个子图中的副本。
    subgraphs_edges = edge_mask.nonzero().T

    if hop_indicator is not None:
        # 只保留真实节点副本上的 hop 距离，并且顺序与 subgraphs_nodes 的列对齐。
        hop_indicator = hop_indicator[subgraphs_nodes[0], subgraphs_nodes[1]]
    return subgraphs_nodes, subgraphs_edges, hop_indicator


def extract_subgraphs(edge_index, num_nodes, num_hops, walk_length=0, p=1, q=1, repeat=1, sparse=False):
    """
    训练和测试代码调用的高层入口。

    逻辑分三步：
        1. 根据参数选择 k-hop 扩展或随机游走，得到每个子图包含哪些节点。
        2. 对每个原始边 e=(u,v)，如果 u 和 v 都在某个子图中，就把这条边纳入该子图。
        3. 按需返回 dense mask，或进一步调用 to_sparse() 返回 COO 表示。
    """
    print('================extract_subgraphs==============')

    if walk_length > 0:
        node_mask, hop_indicator = random_walk_subgraph(edge_index, num_nodes, walk_length, p=p, q=q, repeat=repeat,
                                                        cal_hops=True)
    else:
        node_mask, hop_indicator = k_hop_subgraph(edge_index, num_nodes, num_hops)

    # 对每个子图 i、每条原始边 e=(u,v)，只有当 u 和 v 都属于子图 i 时，
    # edge_mask[i, e] 才为 True。
    edge_mask = node_mask[:, edge_index[0]] & node_mask[:, edge_index[1]]  # N x E dense mask matrix

    # 保留原来的调试输出，方便观察构图后的张量规模。
    print(node_mask.shape)
    print(hop_indicator.shape)
    print(edge_mask.shape)

    if not sparse:
        print('sparse == False')
        return node_mask, edge_mask, hop_indicator
    else:
        return to_sparse(node_mask, edge_mask, hop_indicator)
