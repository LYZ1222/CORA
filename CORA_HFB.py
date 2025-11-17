import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index
import os
import argparse
from tqdm import tqdm
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
import random
import math
warnings.filterwarnings('ignore')

# 导入自定义模型
from model.CORA_HFB_fusion import HFBSurv

def AUC(pred, ytime_test, ystatus_test):
    """CPU版本的AUC计算，作为备用"""
    N_test = ystatus_test.shape[0]
    ystatus_test = np.squeeze(ystatus_test)
    ytime_test = np.squeeze(ytime_test)
    theta = np.squeeze(pred)
    total = 0
    count = 0

    for i in range(N_test):
        if ystatus_test[i] == 1:
            for j in range(N_test):
                if ytime_test[i] < 365 * 1 < ytime_test[j]:
                    total = total + 1
                    if theta[j] < theta[i]:
                        count = count + 1
                    elif theta[j] == theta[i]:
                        count = count + 0.5

    for i in range(N_test):
        if ystatus_test[i] == 1:
            for j in range(N_test):
                if ytime_test[i] < 365 * 3 < ytime_test[j]:
                    total = total + 1
                    if theta[j] < theta[i]:
                        count = count + 1
                    elif theta[j] == theta[i]:
                        count = count + 0.5

    for i in range(N_test):
        if ystatus_test[i] == 1:
            for j in range(N_test):
                if ytime_test[i] < 365 * 5 < ytime_test[j]:
                    total = total + 1
                    if theta[j] < theta[i]:
                        count = count + 1
                    elif theta[j] == theta[i]:
                        count = count + 0.5

    for i in range(N_test):
        if ystatus_test[i] == 1:
            for j in range(N_test):
                if ytime_test[i] < 365 * 10 < ytime_test[j]:
                    total = total + 1
                    if theta[j] < theta[i]:
                        count = count + 1
                    elif theta[j] == theta[i]:
                        count = count + 0.5

    return count / total if total > 0 else 0


def CIndex(pred, ytime_test, ystatus_test):
    """CPU版本的C-Index计算，作为备用"""
    N_test = ystatus_test.shape[0]
    ystatus_test = np.squeeze(ystatus_test)
    ytime_test = np.squeeze(ytime_test)
    theta = np.squeeze(pred)
    concord = 0.
    total = 0.
    eav_count = 0
    for i in range(N_test):
        if ystatus_test[i] == 1:
            for j in range(N_test):
                if ytime_test[j] > ytime_test[i]:
                    total = total + 1
                    if theta[j] < theta[i]:
                        concord = concord + 1
                    elif theta[j] == theta[i]:
                        concord = concord + 0.5
                        eav_count = eav_count + 1
    return concord / total


def AUC_GPU(pred_tensor, ytime_tensor, ystatus_tensor):
    """GPU版本的AUC计算，使用张量运算加速"""
    device = pred_tensor.device
    N_test = ystatus_tensor.shape[0]
    
    # 确保是1D张量
    pred_tensor = pred_tensor.view(-1)
    ytime_tensor = ytime_tensor.view(-1)
    ystatus_tensor = ystatus_tensor.view(-1)
    
    total = 0
    count = 0
    
    # 事件发生的样本索引
    event_mask = ystatus_tensor == 1
    event_indices = torch.where(event_mask)[0]
    
    # 使用GPU计算所有时间点的比较
    time_thresholds = [365 * 1, 365 * 3, 365 * 5, 365 * 10]
    
    for threshold in time_thresholds:
        for i in event_indices:
            # 找到满足条件的j：ytime_test[i] < threshold < ytime_test[j]
            condition1 = ytime_tensor[i] < threshold
            condition2 = threshold < ytime_tensor
            valid_j = condition1 & condition2
            
            if valid_j.sum() > 0:
                total += valid_j.sum().item()
                # 计算pred比较
                pred_i = pred_tensor[i]
                pred_j = pred_tensor[valid_j]
                count += (pred_j < pred_i).sum().item() + 0.5 * (pred_j == pred_i).sum().item()
    
    return count / total if total > 0 else 0


def CIndex_GPU(pred_tensor, ytime_tensor, ystatus_tensor):
    """GPU版本的C-Index计算，使用张量运算加速"""
    device = pred_tensor.device
    N_test = ystatus_tensor.shape[0]
    
    # 确保是1D张量
    pred_tensor = pred_tensor.view(-1)
    ytime_tensor = ytime_tensor.view(-1)
    ystatus_tensor = ystatus_tensor.view(-1)
    
    concord = 0.
    total = 0.
    
    # 事件发生的样本索引
    event_mask = ystatus_tensor == 1
    event_indices = torch.where(event_mask)[0]
    
    for i in event_indices:
        # 找到满足条件的j：ytime_test[j] > ytime_test[i]
        valid_j = ytime_tensor > ytime_tensor[i]
        
        if valid_j.sum() > 0:
            total += valid_j.sum().item()
            # 计算pred比较
            pred_i = pred_tensor[i]
            pred_j = pred_tensor[valid_j]
            concord += (pred_j < pred_i).sum().item() + 0.5 * (pred_j == pred_i).sum().item()
    
    return concord / total if total > 0 else 0


def load_and_preprocess_data(cancer_type, data_base_path):
    """
    加载和预处理双组学数据，参考参考.py的数据加载方式
    """
    print(f"正在加载{cancer_type}数据...")
    
    # 按照参考.py的方式构建文件路径
    rnaseq_path = f"{data_base_path}/{cancer_type}_exp.csv"
    mirna_path = f"{data_base_path}/{cancer_type}_mirna.csv" 
    clinical_path = f"{data_base_path}/{cancer_type}_survival_data.csv"
    # 添加文本嵌入路径
    text_emb_path = f"{data_base_path}/{cancer_type}__description_embeddings.csv"
    
    print(f"RNAseq文件: {rnaseq_path}")
    print(f"miRNA文件: {mirna_path}")
    print(f"临床文件: {clinical_path}")
    print(f"文本嵌入文件: {text_emb_path}")
    
    # 加载数据，按照参考.py的方式
    rnaseq_df = pd.read_csv(rnaseq_path).iloc[:, 1:]  # 跳过第一列ID
    mirna_df = pd.read_csv(mirna_path).iloc[:, 1:]    # 跳过第一列ID
    clinical_df = pd.read_csv(clinical_path, dtype={'status': float, 'days': float})
    
    # 加载文本嵌入数据
    text_emb_df = pd.read_csv(text_emb_path)  # 跳过第一列ID
    
    print(f"RNAseq数据形状: {rnaseq_df.shape}")
    print(f"miRNA数据形状: {mirna_df.shape}")
    print(f"临床数据形状: {clinical_df.shape}")
    print(f"文本嵌入数据形状: {text_emb_df.shape}")
    
    # 检查临床数据
    print("临床数据信息:")
    print(clinical_df.dtypes)
    print(clinical_df.head())
    print(f"status unique values: {clinical_df['status'].unique()}")
    print(f"status null count: {clinical_df['status'].isnull().sum()}")
    
    # 转换为numpy数组
    rnaseq_data = np.array(rnaseq_df)
    mirna_data = np.array(mirna_df)
    clinical_feature = np.array(clinical_df)
    text_emb_data = np.array(text_emb_df)
    
    # 提取生存数据 - 按照参考.py的列索引
    ystatus = np.squeeze(clinical_feature[:, 1])  # status列
    ytime = np.squeeze(clinical_feature[:, 2])    # days列
    
    # 数据清洗
    valid_idx = (ytime > 0) & (~np.isnan(ytime)) & (~np.isnan(ystatus))
    rnaseq_data = rnaseq_data[valid_idx]
    mirna_data = mirna_data[valid_idx]
    text_emb_data = text_emb_data[valid_idx]
    ytime = ytime[valid_idx]
    ystatus = ystatus[valid_idx]
    
    print(f"清洗后有效样本数量: {len(ytime)}")
    print(f"事件发生率: {ystatus.mean():.3f}")
    print(f"死亡样本数: {np.sum(ystatus == 1)}, 删失样本数: {np.sum(ystatus == 0)}")
    
    return rnaseq_data, mirna_data, text_emb_data, ytime, ystatus


if __name__ == '__main__':
    # GPU设备选择和优化设置
    if torch.cuda.is_available():
        # 设置只使用0号GPU卡
        torch.cuda.set_device(0)
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        
        print(f"总GPU数量: {torch.cuda.device_count()}")
        print(f"设置使用GPU: 0")
        print(f"当前GPU: {torch.cuda.current_device()}")
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # GPU优化设置
        torch.backends.cudnn.benchmark = True  # 优化cudnn性能
        torch.backends.cudnn.deterministic = False  # 允许非确定性操作以提高性能
        torch.backends.cuda.matmul.allow_tf32 = True  # 允许TF32加速矩阵运算
        torch.backends.cudnn.allow_tf32 = True  # 允许cuDNN使用TF32
        # 设置GPU内存预分配策略
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'
    else:
        print("GPU不可用，使用CPU")
    
    # 存储所有癌症类型的结果
    all_cancer_cind_results = {}
    all_cancer_auc_results = {}
    
    
    CANCER_TYPES = ['BRCA'] 
    
    for cancer_type in CANCER_TYPES:
        print(f"===== 开始处理癌症类型: {cancer_type} =====")
        base_result_dir = f'wd5e-5_1e-5-seed1222_5折CV_测试Cox_Result_lr1e-05/{cancer_type}'
        os.makedirs(os.path.join(base_result_dir, 'Cox_Train'), exist_ok=True)
        os.makedirs(os.path.join(base_result_dir, 'Cox_Val'), exist_ok=True)
        data_base_path = f"./dataset/{cancer_type}"
        
        
        RNASeq_dataframe = pd.read_csv(data_base_path + f"/{cancer_type}_exp.csv").iloc[:, 1:]
        clinical_dataframe = pd.read_csv(data_base_path + f"/{cancer_type}_survival_data.csv", dtype={'status': float, 'days': float})
        miRNA_dataframe = pd.read_csv(data_base_path + f"/{cancer_type}_mirna.csv").iloc[:, 1:]
        
      
        text_emb_path = f"/home/liuyaozhang/new_sur/normal_text/{cancer_type}/{cancer_type}_description_embeddings.csv"
        text_emb_dataframe = pd.read_csv(text_emb_path)  
        
        print(f"文本嵌入数据形状: {text_emb_dataframe.shape}")
        print(clinical_dataframe.dtypes)
        print(clinical_dataframe.head())
        print(clinical_dataframe.tail())
        print(clinical_dataframe['status'].unique())
        print(clinical_dataframe['status'].isnull().sum())
        print(clinical_dataframe['status'].apply(type).value_counts())

        random.seed(1222)
        torch.manual_seed(1222)
        np.random.seed(1222)
        train_lr = 1e-5
        RNASeq_feature = np.array(RNASeq_dataframe)
        miRNA_feature = np.array(miRNA_dataframe)
        text_emb_feature = np.array(text_emb_dataframe)

        clinical_feature = np.array(clinical_dataframe)
        ystatus = np.squeeze(clinical_feature[:, 1])
        ytime = np.squeeze(clinical_feature[:, 2])
        max_cind_list = []
        max_auc_list = []
        
        
        kfold = KFold(n_splits=5, shuffle=True, random_state=1222)
        fold_num = 0
        
        for train_idx, val_idx in kfold.split(RNASeq_feature):
            fold_num += 1
            print(f"===== 折数: {fold_num}/5 =====")
            
           
            RNASeq_train = RNASeq_feature[train_idx]
            RNASeq_val = RNASeq_feature[val_idx]
            miRNA_train = miRNA_feature[train_idx]
            miRNA_val = miRNA_feature[val_idx]
            text_emb_train = text_emb_feature[train_idx]
            text_emb_val = text_emb_feature[val_idx]
            ystatus_train = ystatus[train_idx]
            ystatus_val = ystatus[val_idx]
            ytime_train = ytime[train_idx]
            ytime_val = ytime[val_idx]
            
            print(f"训练集样本数: {len(train_idx)}, 验证集样本数: {len(val_idx)}")
            print(f"训练集死亡样本数: {np.sum(ystatus_train == 1)}, 删失样本数: {np.sum(ystatus_train == 0)}")
            print(f"验证集死亡样本数: {np.sum(ystatus_val == 1)}, 删失样本数: {np.sum(ystatus_val == 0)}")

            
            scaler_rnaseq = StandardScaler()
            scaler_mirna = StandardScaler()
            RNASeq_train = scaler_rnaseq.fit_transform(RNASeq_train)
            RNASeq_val = scaler_rnaseq.transform(RNASeq_val)
            miRNA_train = scaler_mirna.fit_transform(miRNA_train)
            miRNA_val = scaler_mirna.transform(miRNA_val)

           
            input_dims = [RNASeq_train.shape[1], miRNA_train.shape[1]]
            hidden_dims = [256, 256, 128]  
            output_dims = [64, 64, 1]
            dropouts = [0.3, 0.3, 0.3]
            
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
            print(f"使用设备: {device}")
            if torch.cuda.is_available():
                print(f"GPU名称: {torch.cuda.get_device_name(0)}")
                print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
            
            model = HFBSurv(
                input_dims=input_dims,
                hidden_dims=hidden_dims,
                output_dims=output_dims,
                dropouts=dropouts,
                rank=4,
                fac_drop=0.1
            )
            model = model.to(device)

            
            RNASeq_val_tensor = torch.tensor(RNASeq_val, dtype=torch.float, device=device)
            miRNA_val_tensor = torch.tensor(miRNA_val, dtype=torch.float, device=device)
            RNASeq_train_tensor = torch.tensor(RNASeq_train, dtype=torch.float, device=device)
            miRNA_train_tensor = torch.tensor(miRNA_train, dtype=torch.float, device=device)
            text_emb_val_tensor = torch.tensor(text_emb_val, dtype=torch.float, device=device)
            text_emb_train_tensor = torch.tensor(text_emb_train, dtype=torch.float, device=device)
            ystatus_train_tensor = torch.tensor(ystatus_train.astype(np.float32), dtype=torch.float, device=device)
            ytime_train_tensor = torch.tensor(ytime_train.astype(np.float32), dtype=torch.float, device=device)
            ystatus_val_tensor = torch.tensor(ystatus_val.astype(np.float32), dtype=torch.float, device=device)
            ytime_val_tensor = torch.tensor(ytime_val.astype(np.float32), dtype=torch.float, device=device)
            
            print(f"数据已移至GPU: {device}")
            if torch.cuda.is_available():
                print(f"初始GPU内存使用: {torch.cuda.memory_allocated(0)/1024**2:.1f}MB")

            
            model.eval()
            with torch.no_grad():
                rnaseq_val_input = RNASeq_val_tensor.unsqueeze(1)
                mirna_val_input = miRNA_val_tensor.unsqueeze(1)
                results = model(rnaseq_val_input, mirna_val_input, text_emb_val_tensor)
                if len(results) == 3:  
                    pred_val_tensor, _, _ = results
                else:  
                    pred_val_tensor, _ = results
                pred_val_tensor = pred_val_tensor.view(-1)
            
            
            cind_val = CIndex_GPU(pred_val_tensor, ytime_val_tensor, ystatus_val_tensor)
            auc_val = AUC_GPU(pred_val_tensor, ytime_val_tensor, ystatus_val_tensor)
            
            
            with open(os.path.join(base_result_dir, 'Cox_Val', f'Regularizer_eval_fold{fold_num}.log'), 'w') as f:
                f.write(f'Iteration:0,cind:{cind_val},auc:{auc_val}\n')
            
            max_cind = 0
            max_auc = 0
            count = 0
            optimizer = torch.optim.Adam(model.parameters(), lr=train_lr, weight_decay=5e-5)
            
            # 添加混合精度训练支持
            scaler = None
            use_amp = torch.cuda.is_available() and hasattr(torch.cuda, 'amp')
            if use_amp:
                scaler = torch.cuda.amp.GradScaler()
                print("启用混合精度训练 (AMP)")
                
            iter = 0
            best_iter = 0

            while True:
                iter = iter + 1
                model.train()
                
                # 创建随机索引，避免重复转换tensor
                index = torch.randperm(RNASeq_train_tensor.shape[0], device=device)
                
                # 直接使用GPU上的数据进行索引
                ystatus_batch_train = ystatus_train_tensor[index]
                ytime_batch_train = ytime_train_tensor[index]
                text_emb_batch_train = text_emb_train_tensor[index]

                real_batch_size = ystatus_batch_train.shape[0]
                
                # 在GPU上直接计算R矩阵，避免CPU-GPU数据传输
                ytime_expanded = ytime_batch_train.unsqueeze(1)  # [N, 1]
                R_matrix_batch_train = (ytime_expanded.T >= ytime_expanded).float()  # [N, N]
                
                # 前向传播 - 使用混合精度
                rnaseq_input = RNASeq_train_tensor[index].unsqueeze(1)
                mirna_input = miRNA_train_tensor[index].unsqueeze(1)
                
                # 初始化损失变量
                cox_loss = 0
                clip_loss = 0
                
                if use_amp:
                    with torch.cuda.amp.autocast():
                        results = model(rnaseq_input, mirna_input, text_emb_batch_train)
                        if len(results) == 3:  
                            theta, _, clip_loss = results
                        else:  
                            theta, _ = results
                            clip_loss = 0
                        theta = theta.view(-1)
                        
                        exp_theta = torch.exp(theta)
                        cox_loss = -torch.mean(torch.mul((theta - torch.log(torch.sum(torch.mul(exp_theta,
                                                                                                 R_matrix_batch_train),
                                                                                       dim=1) + 1e-8)),
                                                          ystatus_batch_train))
                        
                        # 总损失 = Cox损失 + CLIP损失
                        fuse_loss = cox_loss + clip_loss 
                    
                    # 混合精度反向传播
                    optimizer.zero_grad()
                    scaler.scale(fuse_loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    # 标准精度训练
                    results = model(rnaseq_input, mirna_input, text_emb_batch_train)
                    if len(results) == 3:  
                        theta, _, clip_loss = results
                    else:  
                        theta, _ = results
                        clip_loss = 0
                    theta = theta.view(-1)
                    
                    exp_theta = torch.exp(theta)
                    cox_loss = -torch.mean(torch.mul((theta - torch.log(torch.sum(torch.mul(exp_theta,
                                                                                             R_matrix_batch_train),
                                                                                   dim=1) + 1e-8)),
                                                      ystatus_batch_train))
                    
                    # 总损失 = Cox损失 + CLIP损失
                    fuse_loss = cox_loss + clip_loss 

                    optimizer.zero_grad()
                    fuse_loss.backward()
                    optimizer.step()

                model.eval()

                # 训练集评估 - 使用GPU版本提升速度
                with torch.no_grad():
                    rnaseq_train_input = RNASeq_train_tensor.unsqueeze(1)
                    mirna_train_input = miRNA_train_tensor.unsqueeze(1)
                    results = model(rnaseq_train_input, mirna_train_input, text_emb_train_tensor)
                    if len(results) == 3:  
                        theta_tensor, _, _ = results
                    else:  
                        theta_tensor, _ = results
                    theta_tensor = theta_tensor.view(-1)

                print('总损失:' + str(fuse_loss.item()))
                if isinstance(clip_loss, torch.Tensor):
                    print('cox损失:' + str(cox_loss.item()) + ', clip损失:' + str(clip_loss.item()))
                else:
                    print('cox损失:' + str(cox_loss.item()) + ', clip损失: 0')
                print("迭代次数：" + str(iter))
                if torch.cuda.is_available():
                    memory_allocated = torch.cuda.memory_allocated(0)/1024**2
                    memory_reserved = torch.cuda.memory_reserved(0)/1024**2
                    print(f"GPU-0 内存使用: {memory_allocated:.1f}MB / {memory_reserved:.1f}MB")
                    if iter % 10 == 0:  
                        print(f"  - GPU使用率: {memory_allocated/memory_reserved*100:.1f}%")
                        print(f"  - AMP状态: {'启用' if use_amp else '禁用'}")
                        print(f"  - 当前GPU设备: {torch.cuda.current_device()}")

                
                cind_train = CIndex_GPU(theta_tensor, ytime_train_tensor, ystatus_train_tensor)
                auc_train = AUC_GPU(theta_tensor, ytime_train_tensor, ystatus_train_tensor)

                
                with open(os.path.join(base_result_dir, 'Cox_Train', f'Regularizer_eval_fold{fold_num}.log'), 'a') as f:
                    f.writelines(f'Iteration:{iter},cind_train:{cind_train},auc_train:{auc_train}\n')
                
                with torch.no_grad():
                    rnaseq_val_input = RNASeq_val_tensor.unsqueeze(1)
                    mirna_val_input = miRNA_val_tensor.unsqueeze(1)
                    results = model(rnaseq_val_input, mirna_val_input, text_emb_val_tensor)
                    if len(results) == 3:  
                        pred_val_tensor, _, _ = results
                    else:  
                        pred_val_tensor, _ = results
                    pred_val_tensor = pred_val_tensor.view(-1)
                
                # 使用GPU版本计算验证指标
                cind_val = CIndex_GPU(pred_val_tensor, ytime_val_tensor, ystatus_val_tensor)
                auc_val = AUC_GPU(pred_val_tensor, ytime_val_tensor, ystatus_val_tensor)

                # 记录验证结果
                with open(os.path.join(base_result_dir, 'Cox_Val', f'Regularizer_eval_fold{fold_num}.log'), 'a') as f:
                    f.writelines(f'Iteration:{iter},cind:{cind_val},auc:{auc_val}\n')
                
                
                if cind_val >= max_cind:
                        max_cind = cind_val
                        max_auc = auc_val
                        best_iter = iter

                if iter > 200:
                    break

            max_cind_list.append(max_cind)
            max_auc_list.append(max_auc)
            
            # 记录每次折的最佳结果
            with open(os.path.join(base_result_dir, 'Cox_Val', 'Regularizer_eval_AVE_Cind.log'), 'a') as f:
                f.writelines(f'Fold{fold_num},{best_iter},{max_cind},{max_auc}\n')
        
        # 计算并记录该癌症类型的平均值和标准差
        cind_mean = np.mean(np.array(max_cind_list))
        cind_std = np.std(np.array(max_cind_list))
        auc_mean = np.mean(np.array(max_auc_list))
        auc_std = np.std(np.array(max_auc_list))
        
        with open(os.path.join(base_result_dir, 'Cox_Val', 'Regularizer_eval_AVE_Cind.log'), 'a') as f:
            f.writelines(f"max cind ave:{cind_mean}\n")
            f.writelines(f"max cind std:{cind_std}\n")
            f.writelines(f"max auc ave:{auc_mean}\n")
            f.writelines(f"max auc std:{auc_std}\n")
        

    

    

