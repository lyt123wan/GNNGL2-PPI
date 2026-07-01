import argparse
import math
import os
import pickle
import random
import time

import numpy as np
import torch
import torch.nn as nn

from asl import AsymmetricLossOptimized
from gnn_data import GNN_DATA
from gnn_model import GNNGL_PPI
from subgraph import SubgraphsData, extract_subgraphs, to_sparse, combine_subgraphs
from utils import Metrictor_PPI, print_file

# from tensorboardX import SummaryWriter

"""
GNN 训练入口。

这个脚本负责把 PPI 原始数据转换成图数据，构建子图相关特征，
再按 train/valid 切分训练边，最后训练并保存模型检查点。
主要流程是：
1. 读取蛋白质序列、预训练 embedding 和 PPI 边数据。
2. 构造图结构、子图结构和训练/验证划分。
3. 初始化 GNN 模型、损失函数和优化器。
4. 逐 epoch 训练，并在验证集上选择最佳模型。
"""

np.random.seed(1)
torch.manual_seed(1)
torch.cuda.manual_seed(1)


def boolean_string(s):
    if s not in {'False', 'True'}:
        raise ValueError('Not a valid boolean string')
    return s == 'True'


parser = argparse.ArgumentParser(description='Train Model')
parser.add_argument('--description', default=None, type=str,
                    help='train description')
parser.add_argument('--ppi_path', default=None, type=str,
                    help="ppi path")
parser.add_argument('--pseq_path', default=None, type=str,
                    help="protein sequence path")
parser.add_argument('--vec_path', default=None, type=str,
                    help='protein sequence vector path')
parser.add_argument('--pre_emb_path', default=None, type=str,
                    help='protein sequence pretrained emb path')
parser.add_argument('--go_onehot_path', default=None, type=str,
                    help='protein sequence pretrained emb path')
# parser.add_argument('--go_biobert_path', default=None, type=str,
#                     help='protein sequence pretrained emb path')
parser.add_argument('--pro_go_def_path', default=None, type=str,
                    help='protein sequence pretrained emb path')

parser.add_argument('--split_new', default=None, type=boolean_string,
                    help='split new index file or not')
parser.add_argument('--split_mode', default=None, type=str,
                    help='split method, random, bfs or dfs')
parser.add_argument('--train_valid_index_path', default=None, type=str,
                    help='cnn_rnn and gnn unified train and valid ppi index')
parser.add_argument('--use_lr_scheduler', default=None, type=boolean_string,
                    help="train use learning rate scheduler or not")
parser.add_argument('--save_path', default=None, type=str,
                    help='model save path')
parser.add_argument('--graph_only_train', default=None, type=boolean_string,
                    help='train ppi graph conctruct by train or all(train with test)')
parser.add_argument('--batch_size', default=None, type=int,
                    help="gnn train batch size, edge batch size")
parser.add_argument('--epochs', default=None, type=int,
                    help='train epoch number')


def train(model, graph, ppi_list, loss_fn, loss_asl,
          optimizer, device,
          result_file_path, save_path,
          batch_size=512, epochs=1000, scheduler=None,
          got=False):
    # global_step 仅用于记录训练过程中的累计 step。
    global_step = 0
    global_best_valid_f1 = 0.0
    global_best_valid_f1_epoch = 0

    # 原始图中无向边会被存成双向，因此实际边数要除以 2。
    truth_edge_num = graph.edge_index.shape[1] // 2

    for epoch in range(epochs):

        # 统计当前 epoch 的训练指标，便于输出 epoch 级别的平均结果。
        recall_sum = 0.0
        precision_sum = 0.0
        f1_sum = 0.0
        loss_sum = 0.0
        tensor_list=[]
        label_list=[]

        # 以边为 batch 单位训练，因此 step 数由训练边数量和 batch_size 决定。
        steps = math.ceil(len(graph.train_mask) / batch_size)

        model.train()

        # 训练前打乱边索引，避免每个 epoch 都按相同顺序喂入模型。
        random.shuffle(graph.train_mask)
        random.shuffle(graph.train_mask_got)

        for step in range(steps):
            # 最后一个 batch 可能不足 batch_size，所以单独切片处理。
            if step == steps - 1:
                if got:
                    train_edge_id = graph.train_mask_got[step * batch_size:]
                else:
                    train_edge_id = graph.train_mask[step * batch_size:]
            else:
                if got:
                    train_edge_id = graph.train_mask_got[step * batch_size: step * batch_size + batch_size]
                else:
                    train_edge_id = graph.train_mask[step * batch_size: step * batch_size + batch_size]

            # got=True 时使用额外构造的图边和标签；否则使用原始边属性。
            if got:
                output = model(graph.x, graph.edge_index_got, train_edge_id, graph.edge_go_got, graph)
                label = graph.edge_attr_got[train_edge_id]

            else:

                output= model(graph.x, graph.edge_index, train_edge_id, graph.edge_attr, graph)
                # output = model(train_edge_id, graph)
                label = graph.edge_attr_1[train_edge_id]

            label = label.type(torch.FloatTensor).to(device)

            # loss = loss_fn(output, label)

            # 这里实际采用 Asymmetric Loss 作为监督信号，适合多标签不平衡场景。
            loss_a = loss_asl(output, label)

            # loss = loss+0.001*loss_a
            loss = loss_a

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            m = nn.Sigmoid()
            # 将 logits 转成概率后再按 0.5 阈值转成二值预测，供指标计算使用。
            pre_result = (m(output) > 0.5).type(torch.FloatTensor).to(device)

            metrics = Metrictor_PPI(pre_result.cpu().data, label.cpu().data)

            metrics.show_result()

            recall_sum += metrics.Recall
            precision_sum += metrics.Precision
            f1_sum += metrics.F1
            loss_sum += loss.item()

            global_step += 1
            print_file("epoch: {}, step: {}, Train: label_loss: {}, precision: {}, recall: {}, f1: {}"
                       .format(epoch, step, loss.item(), metrics.Precision, metrics.Recall, metrics.F1))
            tensor_list.append(output)
            label_list.append(label)

        # 每个 epoch 保存一次训练过程 checkpoint，便于中断后恢复。
        torch.save({'epoch': epoch,
                    'state_dict': model.state_dict()},
                   os.path.join(save_path, 'gnn_model_train.ckpt'))

        # 验证阶段只计算指标，不参与梯度更新。
        valid_pre_result_list = []
        valid_label_list = []
        valid_loss_sum = 0.0

        model.eval()

        # 验证集同样按 batch 计算，避免一次性把所有边送进显存。
        valid_steps = math.ceil(len(graph.val_mask) / batch_size)

        with torch.no_grad():
            for step in range(valid_steps):
                # 验证集最后一个 batch 的处理逻辑与训练集一致。
                if step == valid_steps - 1:
                    valid_edge_id = graph.val_mask[step * batch_size:]
                else:
                    valid_edge_id = graph.val_mask[step * batch_size: step * batch_size + batch_size]

                output= model(graph.x, graph.edge_index, valid_edge_id, graph.edge_attr, graph)
                # output = model(valid_edge_id, graph)
                label = graph.edge_attr_1[valid_edge_id]
                label = label.type(torch.FloatTensor).to(device)

                # loss = loss_fn(output, label)
                loss_a = loss_asl(output, label)
                # loss=loss+0.001*loss_a
                loss = loss_a
                # l2_loss = mahalanobis_distances.pow(2).sum()
                valid_loss_sum += loss.item()
                m = nn.Sigmoid()
                pre_result = (m(output) > 0.5).type(torch.FloatTensor).to(device)

                valid_pre_result_list.append(pre_result.cpu().data)
                valid_label_list.append(label.cpu().data)

        valid_pre_result_list = torch.cat(valid_pre_result_list, dim=0)
        valid_label_list = torch.cat(valid_label_list, dim=0)
        metrics = Metrictor_PPI(valid_pre_result_list, valid_label_list)
        metrics.show_result()
        # 这里输出的是整个 epoch 的训练集平均指标。
        recall = recall_sum / steps
        precision = precision_sum / steps
        f1 = f1_sum / steps
        loss = loss_sum / steps

        valid_loss = valid_loss_sum / valid_steps

        # ReduceLROnPlateau 以训练 loss 为依据自适应降低学习率。
        if scheduler != None:
            scheduler.step(loss)
            print_file("epoch: {}, now learning rate: {}".format(epoch, scheduler.optimizer.param_groups[0]['lr']),
                       save_file_path=result_file_path)

        # 以验证集 F1 作为最优模型选择标准。
        if global_best_valid_f1 < metrics.F1:
            global_best_valid_f1 = metrics.F1
            global_best_valid_f1_epoch = epoch

            torch.save({'epoch': epoch,
                        'state_dict': model.state_dict()},
                       os.path.join(save_path, 'gnn_model_valid_best.ckpt'))

        print_file(
            "epoch: {}, Training_avg: label_loss: {}, recall: {}, precision: {}, F1: {}, Validation_avg: loss: {}, recall: {}, precision: {}, F1: {}, Best valid_f1: {}, in {} epoch"
                .format(epoch, loss, recall, precision, f1, valid_loss, metrics.Recall, metrics.Precision, metrics.F1,
                        global_best_valid_f1, global_best_valid_f1_epoch), save_file_path=result_file_path)


def main():
    args = parser.parse_args()

    # 1) 读取原始 PPI 数据，并生成统一的图数据对象。
    ppi_data = GNN_DATA(ppi_path=args.ppi_path)
    #ppi_data.get_graph_GO()

    print("+++++++++++++++++++++++use_get_feature_pretrained++++++++++++++++++++++++++++++++")
    # 2) 加载预训练蛋白表示。pretrained_emb_dict[name]: (512, )
    ppi_data.get_feature_pretrained(pseq_path=args.pseq_path, pre_emb_path=args.pre_emb_path)
    
    print("+++++++++++++++++++++++use_get_feature_vec+++++++++++++++++++++++++++++++++")
    # 3) 加载原始序列向量特征。pvec_dict[name]: (2000, 13)
    ppi_data.get_feature_origin(pseq_path=args.pseq_path, vec_path=args.vec_path)

    # ppi_data.get_go_onehot(go_onehot_path=args.go_onehot_path)
    # ppi_data.get_go_biobert(pro_go_def_path=args.pro_go_def_path)

    # 4) 生成训练所需的完整图结构与标签，预训练和原始向量都添加进去。
    #self.data=Data(x=self.x, x_origin=self.x_origin, edge_index=self.edge_index.T, edge_attr_1=self.edge_attr,edge_mul=self.mul_type)
    ppi_data.generate_data()

    print("----------------------- start split train and valid index -------------------")
    print("whether to split new train and valid index file, {}".format(args.split_new))
    if args.split_new:
        print("use {} method to split".format(args.split_mode))
    # 5) 按指定策略划分 train/valid 边索引。
    ppi_data.split_dataset(args.train_valid_index_path, random_new=args.split_new, mode=args.split_mode)
    print("----------------------- Done split train and valid index -------------------")

    # graph 是一个 PyG 风格的数据对象，包含节点特征、边和边标签。
    graph = ppi_data.data

    print(graph)

    # 由于后面要补充子图相关字段，这里转成支持属性动态扩展的对象。
    #把data里的参数打包给子图类（继承自Data类）
    """
    {k: v for k, v in graph}:
    {"x": graph.x,
    "edge_index": graph.edge_index,
    "x_origin": graph.x_origin,
    "edge_attr_1": graph.edge_attr_1,
    "edge_mul": graph.edge_mul}"""
    graph = SubgraphsData(**{k: v for k, v in graph})

    # 提取一跳邻域子图，并构造 hop indicator 等辅助结构。
    subgraphs_nodes_mask, subgraphs_edges_mask, hop_indicator_dense = extract_subgraphs(graph.edge_index,
                                                                                        graph.x.shape[0],
                                                                                        num_hops=1,
                                                                                        walk_length=0, p=1,
                                                                                        q=1, repeat=5)
    subgraphs_nodes, subgraphs_edges, hop_indicator = to_sparse(subgraphs_nodes_mask, subgraphs_edges_mask,
                                                                hop_indicator_dense)

    combined_subgraphs = combine_subgraphs(graph.edge_index, subgraphs_nodes, subgraphs_edges,
                                           num_selected=graph.num_nodes, num_nodes=graph.num_nodes)
    # 这些字段供后续 GNN 模型在 message passing / pooling 时使用。
    graph.subgraphs_batch = subgraphs_nodes[0]
    graph.subgraphs_nodes_mapper = subgraphs_nodes[1]
    graph.subgraphs_edges_mapper = subgraphs_edges[1]
    graph.combined_subgraphs = combined_subgraphs
    graph.hop_indicator = hop_indicator
    graph.__num_nodes__ = graph.num_nodes  # set number of nodes of the current graph

    ppi_list = ppi_data.ppi_list

    # train_mask / val_mask 保存边的索引，而不是节点索引。
    graph.train_mask = ppi_data.ppi_split_dict['train_index']
    graph.val_mask = ppi_data.ppi_split_dict['valid_index']

    print("train gnn, train_num: {}, valid_num: {}".format(len(graph.train_mask), len(graph.val_mask)))

    # got 版本会把训练边复制为双向边，便于模型在构图时使用。
    graph.edge_index_got = torch.cat(
        (graph.edge_index[:, graph.train_mask], graph.edge_index[:, graph.train_mask][[1, 0]]), dim=1)
    graph.edge_attr_got = torch.cat((graph.edge_attr_1[graph.train_mask], graph.edge_attr_1[graph.train_mask]), dim=0)
    graph.edge_mul_type_got = torch.cat((graph.edge_mul[graph.train_mask], graph.edge_mul[graph.train_mask]), dim=0)

    # graph.edge_go_got = torch.cat((graph.edge_attr[graph.train_mask], graph.edge_attr[graph.train_mask]), dim=0)

    graph.train_mask_got = [i for i in range(len(graph.train_mask))]

    #  计算Mahalanobis距离
    # print(graph.edge_attr_got.shape)

    # 计算标签的均值
    # label_means = graph.edge_attr_got.float().mean(dim=0)
    #
    # # 计算标签之间的协方差矩阵
    # label_covariance = torch.mm((graph.edge_attr_got - label_means).t(), (graph.edge_attr_got - label_means)) / (
    #         graph.edge_attr_got.size(0) - 1)
    #
    # # 标准化协方差矩阵为相关性矩阵
    # label_correlation = label_covariance / (
    #         torch.sqrt(torch.diag(label_covariance))[:, None] * torch.sqrt(torch.diag(label_covariance))[None, :])
    #
    # # print("标签均值:")
    # # print(label_means)
    # # print("\n标签协方差矩阵:")
    # # print(label_covariance)
    # # print("\n标签相关性矩阵:")
    # # print(label_correlation)
    # # print(label_correlation.shape)
    # print(label_covariance)
    # graph.label_corr=label_covariance.cuda()
    # exit(0)

    # mahalanobis_distances = torch.sqrt(torch.diagonal(
    #     torch.mm(torch.mm(graph.edge_attr_got.float() - label_means, torch.inverse(label_correlation)),
    #              (graph.edge_attr_got.float() - label_means).t())))
    # print("\nMahalanobis距离:")
    # print(mahalanobis_distances)

    # 优先使用 GPU，若不可用则退回 CPU。
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(device)
    graph.to(device)

    # model = GIN_SubGraph_Net(in_len=2000, in_feature=13, gin_in_feature=512, num_layers=1, pool_size=3, cnn_hidden=1).to(
    #     device)  # origin: gin_in_feature = 256
    # model = GIN_Net_MUSE(in_len=2000, in_feature=13, gin_in_feature=512, num_layers=1, pool_size=3, cnn_hidden=1).to(
    #     device)  # origin: gin_in_feature = 256

    # 实际训练使用的主模型。
    model = GNNGL_PPI(graph, gin_in_feature=256, num_layers=1, hidden=512, use_jk=False, train_eps=True,
                      feature_fusion=None, class_num=7).to(device)

    # Adam 是这里的默认优化器。
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)

    scheduler = None
    if args.use_lr_scheduler:
        # 验证指标停滞时自动降低学习率。
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20,
                                                               verbose=True)

    # BCEWithLogitsLoss 保留备用，这里真正使用的是 Asymmetric Loss。
    loss_fn = nn.BCEWithLogitsLoss().to(device)
    loss_asl = AsymmetricLossOptimized(gamma_neg=1, gamma_pos=0, clip=0.05, disable_torch_grad_focal_loss=True).to(
        device)

    # bagging_clf = BaggingClassifier(base_estimator=model,n_estimators=2)

    if not os.path.exists(args.save_path):
        os.mkdir(args.save_path)

    # 本次实验使用时间戳区分不同运行结果，避免覆盖旧结果。
    time_stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    save_path = os.path.join(args.save_path, "gnn_{}_{}".format(args.description, time_stamp))
    result_file_path = os.path.join(save_path, "valid_results.txt")
    config_path = os.path.join(save_path, "config.txt")
    os.mkdir(save_path)

    # 保存当前实验的配置，便于复现实验和定位问题。
    with open(config_path, 'w') as f:
        args_dict = args.__dict__
        for key in args_dict:
            f.write("{} = {}".format(key, args_dict[key]))
            f.write('\n')
        f.write('\n')
        f.write("train gnn, train_num: {}, valid_num: {}".format(len(graph.train_mask), len(graph.val_mask)))

    # 开始正式训练。
    train(model, graph, ppi_list, loss_fn, loss_asl,
          optimizer, device,
          result_file_path, save_path,
          batch_size=args.batch_size, epochs=args.epochs, scheduler=scheduler,
          got=args.graph_only_train)


if __name__ == "__main__":
    main()
