import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter


class SubNet(nn.Module):
    def __init__(self, in_size, hidden_size):
        super(SubNet, self).__init__()
        encoder1 = nn.Sequential(nn.Linear(in_size, hidden_size),nn.Tanh())
        encoder2 = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.Tanh())
        self.encoder = nn.Sequential(encoder1, encoder2)
    def forward(self, x):
        y = self.encoder(x)
        return y


class HFBSurv(nn.Module):
    def __init__(self, input_dims, hidden_dims, output_dims, dropouts, rank, fac_drop):
        super(HFBSurv, self).__init__()

        self.rnaseq_in = input_dims[0]
        self.mirna_in = input_dims[1]

        self.rnaseq_hidden = hidden_dims[0]
        self.mirna_hidden = hidden_dims[1]
        self.cox_hidden = hidden_dims[2]

        self.output_intra = output_dims[0]
        self.output_inter = output_dims[1]
        self.label_dim = output_dims[2]
        self.rank = rank
        self.factor_drop = fac_drop

        self.rnaseq_prob = dropouts[0]
        self.mirna_prob = dropouts[1]
        self.cox_prob = dropouts[2]

        self.joint_output_intra = self.rank * self.output_intra
        self.joint_output_inter = self.rank * self.output_inter
        # 修复：fusion层的实际输入维度应该是unimodal + bimodal
        # unimodal = (rnaseq_hidden + output_intra) + (mirna_hidden + output_intra)
        # bimodal = output_inter
        self.in_size = (self.rnaseq_hidden + self.output_intra) + (self.mirna_hidden + self.output_intra) + self.output_inter
        self.hid_size = self.rnaseq_hidden

        # 添加CLIP模块相关组件
        self.text_encoding = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, self.in_size),  # 投影到与融合特征相同的维度
            nn.Tanh()
        )
        self.clip_temp = nn.Parameter(torch.tensor(1.0))
        self.clip_loss_weight = 0.3  # 可调节超参数

        self.norm = nn.BatchNorm1d(self.in_size)
        self.factor_drop = nn.Dropout(self.factor_drop)
        self.attention = nn.Sequential(nn.Linear((self.hid_size + self.output_intra), 1), nn.Sigmoid())

        self.encoder_rnaseq = SubNet(self.rnaseq_in, self.rnaseq_hidden)
        self.encoder_mirna = SubNet(self.mirna_in, self.mirna_hidden)

        self.Linear_rnaseq = nn.Linear(self.rnaseq_hidden, self.joint_output_intra)
        self.Linear_mirna = nn.Linear(self.mirna_hidden, self.joint_output_intra)

        self.Linear_rnaseq_a = nn.Linear(self.rnaseq_hidden + self.output_intra, self.joint_output_inter)
        self.Linear_mirna_a = nn.Linear(self.mirna_hidden + self.output_intra, self.joint_output_inter)


        #########################the layers of survival prediction#####################################
        encoder1 = nn.Sequential(nn.Linear(self.in_size, self.cox_hidden), nn.Tanh(), nn.Dropout(p=self.cox_prob))
        encoder2 = nn.Sequential(nn.Linear(self.cox_hidden, 64), nn.Tanh(), nn.Dropout(p=self.cox_prob))
        self.encoder = nn.Sequential(encoder1, encoder2)
        self.classifier = nn.Sequential(nn.Linear(64, self.label_dim), nn.Sigmoid())

        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def compute_clip_loss(self, omics_fusion, text_emb):
        """计算CLIP对比损失"""
        # 特征归一化
        omics_emb = F.normalize(omics_fusion, dim=-1)
        text_emb = F.normalize(self.text_encoding(text_emb), dim=-1)

        # 计算相似度矩阵
        logit_scale = torch.clamp(self.clip_temp.exp(), max=100)
        logits = logit_scale * omics_emb @ text_emb.T

        # 对称损失计算
        labels = torch.arange(omics_emb.size(0), device=omics_emb.device)
        loss_omics = F.cross_entropy(logits, labels)
        loss_text = F.cross_entropy(logits.T, labels)
        return (loss_omics + loss_text) / 2

    def get_text_feature(self, text):
        """获取文本特征"""
        return self.text_encoding(text)

    def mfb(self, x1, x2, output_dim):

        self.output_dim =  output_dim
        fusion = torch.mul(x1, x2)
        fusion = self.factor_drop(fusion)
        fusion = fusion.view(-1, 1, self.output_dim, self.rank)
        fusion = torch.squeeze(torch.sum(fusion, 3))
        fusion = torch.sqrt(F.relu(fusion)) - torch.sqrt(F.relu(-fusion))
        fusion = F.normalize(fusion)
        return fusion

    def forward(self, x1, x2, text_emb=None):
        rnaseq_feature = self.encoder_rnaseq(x1.squeeze(1))
        mirna_feature = self.encoder_mirna(x2.squeeze(1))

        rnaseq_h = self.Linear_rnaseq(rnaseq_feature)
        mirna_h = self.Linear_mirna(mirna_feature)

        ######################### modality-specific###############################
        #intra_interaction#
        intra_rnaseq = self.mfb(rnaseq_h, rnaseq_h, self.output_intra)
        intra_mirna = self.mfb(mirna_h, mirna_h, self.output_intra)

        rnaseq_x = torch.cat((rnaseq_feature, intra_rnaseq), 1)
        mirna_x = torch.cat((mirna_feature, intra_mirna), 1)

        sr = self.attention(rnaseq_x)
        sm = self.attention(mirna_x)

        sr_a = (sr.expand(rnaseq_feature.size(0), (self.rnaseq_hidden + self.output_intra)))
        sm_a = (sm.expand(mirna_feature.size(0), (self.mirna_hidden + self.output_intra)))

        rnaseq_x_a = sr_a * rnaseq_x
        mirna_x_a = sm_a * mirna_x

        unimodal = torch.cat((rnaseq_x_a, mirna_x_a), 1)

        ######################### cross-modality######################################
        r = F.softmax(rnaseq_x_a, 1)
        m = F.softmax(mirna_x_a, 1)

        sr = sr.squeeze()
        sm = sm.squeeze()

        srm = (1 / (torch.matmul(r.unsqueeze(1), m.unsqueeze(2)).squeeze() + 0.5) * (sr + sm))
        srm_a = srm.unsqueeze(1).expand(rnaseq_feature.size(0), self.output_inter)

        # inter_interaction#
        rnaseq_l = self.Linear_rnaseq_a(rnaseq_x_a)
        mirna_l = self.Linear_mirna_a(mirna_x_a)

        inter_rnaseq_mirna = self.mfb(rnaseq_l, mirna_l, self.output_inter)

        bimodal = srm_a * inter_rnaseq_mirna
        ############################################### fusion layer ###################################################

        fusion = torch.cat((unimodal, bimodal), 1)
        
        # 计算CLIP损失（如果提供了文本嵌入）
        clip_loss = None
        if text_emb is not None:
            clip_loss = self.compute_clip_loss(fusion, text_emb)  # 移除模型内部权重
        
        fusion = self.norm(fusion)
        code = self.encoder(fusion)
        out = self.classifier(code)
        out = out * self.output_range + self.output_shift
        
        if clip_loss is not None:
            return out, code, clip_loss
        else:
            return out, code

