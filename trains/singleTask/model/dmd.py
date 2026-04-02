"""
here is the mian backbone for DMD containing feature decoupling and multimodal transformers
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...subNets.transformers_encoder.transformer import TransformerEncoder

class DMD(nn.Module):

    def __init__(self, args):
        super(DMD, self).__init__()
        # 移除BERT文本编码器
        self.use_bert = False
        dst_feature_dims, nheads = args.dst_feature_dim_nheads

        # 更新序列长度设置（移除文本长度）
        if args.dataset_name == 'mosi':
            if args.need_data_aligned:
                self.len_v, self.len_a = 50, 50
            else:
                self.len_v, self.len_a = 500, 375
        elif args.dataset_name == 'mosei':
            if args.need_data_aligned:
                self.len_v, self.len_a = 50, 50
            else:
                self.len_v, self.len_a = 500, 500
        elif args.dataset_name == 'multi-semer':
            if args.need_data_aligned:
                self.len_v, self.len_a = 20, 20
            else:
                self.len_v, self.len_a = 20, 20
        else:
            # Default values for unknown datasets
            if args.need_data_aligned:
                self.len_v, self.len_a = 50, 50
            else:
                self.len_v, self.len_a = 500, 500

        # 更新特征维度（移除文本维度）
        self.orig_d_a, self.orig_d_v = args.feature_dims[0], args.feature_dims[1]
        self.d_a, self.d_v = dst_feature_dims, dst_feature_dims
        self.num_heads = nheads
        self.layers = args.nlevels
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.relu_dropout = args.relu_dropout
        self.embed_dropout = args.embed_dropout
        self.res_dropout = args.res_dropout
        self.output_dropout = args.output_dropout
        self.attn_mask = args.attn_mask
        # 更新组合维度计算（移除文本相关）
        combined_dim_low = self.d_a
        combined_dim_high = 2 * self.d_a
        combined_dim = 2 * (self.d_a + self.d_v) + self.d_a * 2
        output_dim = 3

        # 1. Temporal convolutional layers for initial feature (只保留音频和视觉)
        self.proj_a = nn.Conv1d(self.orig_d_a, self.d_a, kernel_size=args.conv1d_kernel_size_a, padding=0, bias=False)
        self.proj_v = nn.Conv1d(self.orig_d_v, self.d_v, kernel_size=args.conv1d_kernel_size_v, padding=0, bias=False)

        # 2.1 Modality-specific encoder (只保留音频和视觉)
        self.encoder_s_v = nn.Conv1d(self.d_v, self.d_v, kernel_size=1, padding=0, bias=False)
        self.encoder_s_a = nn.Conv1d(self.d_a, self.d_a, kernel_size=1, padding=0, bias=False)

        # 2.2 Modality-invariant encoder (使用音频维度作为基准)
        self.encoder_c = nn.Conv1d(self.d_a, self.d_a, kernel_size=1, padding=0, bias=False)

        # 3. Decoder for reconstruct modalities (只保留音频和视觉)
        self.decoder_v = nn.Conv1d(self.d_v * 2, self.d_v, kernel_size=1, padding=0, bias=False)
        self.decoder_a = nn.Conv1d(self.d_a * 2, self.d_a, kernel_size=1, padding=0, bias=False)

        # 计算卷积后的实际序列长度
        conv_len_v = self.len_v - args.conv1d_kernel_size_v + 1
        conv_len_a = self.len_a - args.conv1d_kernel_size_a + 1

        # for calculate cosine sim between s_x (移除文本相关)
        self.proj_cosine_v = nn.Linear(combined_dim_low * conv_len_v, combined_dim_low)
        self.proj_cosine_a = nn.Linear(combined_dim_low * conv_len_a, combined_dim_low)

        # for align c_v, c_a (移除文本相关)
        self.align_c_v = nn.Linear(combined_dim_low * conv_len_v, combined_dim_low)
        self.align_c_a = nn.Linear(combined_dim_low * conv_len_a, combined_dim_low)

        # 只保留音频和视觉的自注意力
        self.self_attentions_c_v = self.get_network(self_type='v')
        self.self_attentions_c_a = self.get_network(self_type='a')

        # 更新模态不变特征融合（只融合音频和视觉，从3改为2）
        self.proj1_c = nn.Linear(self.d_a * 2, self.d_a * 2)
        self.proj2_c = nn.Linear(self.d_a * 2, self.d_a * 2)
        self.out_layer_c = nn.Linear(self.d_a * 2, output_dim)

        # 4.2 Crossmodal Attentions (只保留音频和视觉之间的交叉注意力)
        self.trans_a_with_v = self.get_network(self_type='av')  # 音频关注视觉
        self.trans_v_with_a = self.get_network(self_type='va')  # 视觉关注音频
        self.trans_a_mem = self.get_network(self_type='a_mem', layers=3)
        self.trans_v_mem = self.get_network(self_type='v_mem', layers=3)

        # 4. fc layers for homogeneous graph distillation (移除文本相关)
        self.proj1_v_low = nn.Linear(combined_dim_low * conv_len_v, combined_dim_low)
        self.proj2_v_low = nn.Linear(combined_dim_low, combined_dim_low * conv_len_v)
        self.out_layer_v_low = nn.Linear(combined_dim_low * conv_len_v, output_dim)
        self.proj1_a_low = nn.Linear(combined_dim_low * conv_len_a, combined_dim_low)
        self.proj2_a_low = nn.Linear(combined_dim_low, combined_dim_low * conv_len_a)
        self.out_layer_a_low = nn.Linear(combined_dim_low * conv_len_a, output_dim)

        # 5. fc layers for heterogeneous graph distillation (移除文本相关)
        self.proj1_v_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_v_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_v_high = nn.Linear(combined_dim_high, output_dim)
        self.proj1_a_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_a_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_a_high = nn.Linear(combined_dim_high, output_dim)

        # 6. Ensemble Projection layers (移除文本权重，更新c权重从3改为2)
        self.weight_v = nn.Linear(2 * self.d_v, 2 * self.d_v)
        self.weight_a = nn.Linear(2 * self.d_a, 2 * self.d_a)
        self.weight_c = nn.Linear(2 * self.d_a, 2 * self.d_a)
        # final project
        self.proj1 = nn.Linear(combined_dim, combined_dim)
        self.proj2 = nn.Linear(combined_dim, combined_dim)
        self.out_layer = nn.Linear(combined_dim, output_dim)

    def get_network(self, self_type='a', layers=-1):
        if self_type in ['a', 'va']:
            embed_dim, attn_dropout = self.d_a, self.attn_dropout_a
        elif self_type in ['v', 'av']:
            embed_dim, attn_dropout = self.d_v, self.attn_dropout_v
        elif self_type == 'a_mem':
            embed_dim, attn_dropout = 2 * self.d_a, self.attn_dropout_a
        elif self_type == 'v_mem':
            embed_dim, attn_dropout = 2 * self.d_v, self.attn_dropout_v
        else:
            raise ValueError(f"Unknown network type: {self_type}")

        return TransformerEncoder(embed_dim=embed_dim,
                                  num_heads=self.num_heads,
                                  layers=max(self.layers, layers),
                                  attn_dropout=attn_dropout,
                                  relu_dropout=self.relu_dropout,
                                  res_dropout=self.res_dropout,
                                  embed_dropout=self.embed_dropout,
                                  attn_mask=self.attn_mask)

    def forward(self, audio, video, text=None, is_distill=False):
        # text参数保留但不再使用，为了兼容性

        x_a = audio.transpose(1, 2)
        x_v = video.transpose(1, 2)

        proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a)
        proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)

        s_v = self.encoder_s_v(proj_x_v)
        s_a = self.encoder_s_a(proj_x_a)

        c_v = self.encoder_c(proj_x_v)
        c_a = self.encoder_c(proj_x_a)
        c_list = [c_v, c_a]

        c_v_sim = self.align_c_v(c_v.contiguous().view(x_v.size(0), -1))
        c_a_sim = self.align_c_a(c_a.contiguous().view(x_a.size(0), -1))

        recon_v = self.decoder_v(torch.cat([s_v, c_list[0]], dim=1))
        recon_a = self.decoder_a(torch.cat([s_a, c_list[1]], dim=1))

        s_v_r = self.encoder_s_v(recon_v)
        s_a_r = self.encoder_s_a(recon_a)

        s_v = s_v.permute(2, 0, 1)
        s_a = s_a.permute(2, 0, 1)

        c_v = c_v.permute(2, 0, 1)
        c_a = c_a.permute(2, 0, 1)

        # 同质图蒸馏计算（移除文本相关）
        hs_v_low = c_v.transpose(0, 1).contiguous().view(x_v.size(0), -1)
        repr_v_low = self.proj1_v_low(hs_v_low)
        hs_proj_v_low = self.proj2_v_low(
            F.dropout(F.relu(repr_v_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_v_low += hs_v_low
        logits_v_low = self.out_layer_v_low(hs_proj_v_low)

        hs_a_low = c_a.transpose(0, 1).contiguous().view(x_a.size(0), -1)
        repr_a_low = self.proj1_a_low(hs_a_low)
        hs_proj_a_low = self.proj2_a_low(
            F.dropout(F.relu(repr_a_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_a_low += hs_a_low
        logits_a_low = self.out_layer_a_low(hs_proj_a_low)

        # 余弦相似度计算（移除文本相关）
        proj_s_v = self.proj_cosine_v(s_v.transpose(0, 1).contiguous().view(x_v.size(0), -1))
        proj_s_a = self.proj_cosine_a(s_a.transpose(0, 1).contiguous().view(x_a.size(0), -1))

        # 模态不变特征自注意力（移除文本相关）
        c_v_att = self.self_attentions_c_v(c_v)
        if type(c_v_att) == tuple:
            c_v_att = c_v_att[0]
        c_v_att = c_v_att[-1]
        c_a_att = self.self_attentions_c_a(c_a)
        if type(c_a_att) == tuple:
            c_a_att = c_a_att[0]
        c_a_att = c_a_att[-1]

        # 更新模态不变特征融合（只融合音频和视觉）
        c_fusion = torch.cat([c_v_att, c_a_att], dim=1)

        c_proj = self.proj2_c(
            F.dropout(F.relu(self.proj1_c(c_fusion), inplace=True), p=self.output_dropout,
                      training=self.training))
        c_proj += c_fusion
        logits_c = self.out_layer_c(c_proj)

        # cross-modal attention
        # 交叉注意力计算（只保留音频和视觉之间的）
        # 确保序列长度匹配
        seq_len_a = s_a.size(0)
        seq_len_v = s_v.size(0)

        # 如果序列长度不同，需要截断或填充
        if seq_len_a != seq_len_v:
            min_seq_len = min(seq_len_a, seq_len_v)
            s_a = s_a[:min_seq_len]
            s_v = s_v[:min_seq_len]

        # (V) --> A
        h_a_with_vs = self.trans_a_with_v(s_a, s_v, s_v)
        # 在双模态中，我们需要复制一份来模拟原来的concat操作
        h_as = torch.cat([h_a_with_vs, h_a_with_vs], dim=2)  # concat两次以匹配期望的维度
        h_as = self.trans_a_mem(h_as)
        if type(h_as) == tuple:
            h_as = h_as[0]
        last_h_a = h_as[-1]

        # (A) --> V
        h_v_with_as = self.trans_v_with_a(s_v, s_a, s_a)
        # 同样处理视觉
        h_vs = torch.cat([h_v_with_as, h_v_with_as], dim=2)  # concat两次以匹配期望的维度
        h_vs = self.trans_v_mem(h_vs)
        if type(h_vs) == tuple:
            h_vs = h_vs[0]
        last_h_v = h_vs[-1]

        # 异质图蒸馏计算（移除文本相关）
        hs_proj_v_high = self.proj2_v_high(
            F.dropout(F.relu(self.proj1_v_high(last_h_v), inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_v_high += last_h_v
        logits_v_high = self.out_layer_v_high(hs_proj_v_high)

        hs_proj_a_high = self.proj2_a_high(
            F.dropout(F.relu(self.proj1_a_high(last_h_a), inplace=True), p=self.output_dropout,
                      training=self.training))
        hs_proj_a_high += last_h_a
        logits_a_high = self.out_layer_a_high(hs_proj_a_high)

        # 更新权重计算（移除文本相关）
        last_h_v = torch.sigmoid(self.weight_v(last_h_v))
        last_h_a = torch.sigmoid(self.weight_a(last_h_a))
        c_fusion = torch.sigmoid(self.weight_c(c_fusion))

        # 更新最终融合（移除文本相关）
        last_hs = torch.cat([last_h_v, last_h_a, c_fusion], dim=1)
        last_hs_proj = self.proj2(
            F.dropout(F.relu(self.proj1(last_hs), inplace=True), p=self.output_dropout, training=self.training))
        last_hs_proj += last_hs

        output = self.out_layer(last_hs_proj)

        res = {
            # 移除所有文本相关的输出
            'logits_v_homo': logits_v_low,
            'logits_a_homo': logits_a_low,
            'repr_v_homo': repr_v_low,
            'repr_a_homo': repr_a_low,
            'origin_v': proj_x_v,
            'origin_a': proj_x_a,
            's_v': s_v,
            's_a': s_a,
            'proj_s_v': proj_s_v,
            'proj_s_a': proj_s_a,
            'c_v': c_v,
            'c_a': c_a,
            's_v_r': s_v_r,
            's_a_r': s_a_r,
            'recon_v': recon_v,
            'recon_a': recon_a,
            'c_v_sim': c_v_sim,
            'c_a_sim': c_a_sim,
            'logits_v_hetero': logits_v_high,
            'logits_a_hetero': logits_a_high,
            'repr_v_hetero': hs_proj_v_high,
            'repr_a_hetero': hs_proj_a_high,
            'last_h_v': h_vs[-1],
            'last_h_a': h_as[-1],
            'logits_c': logits_c,
            'output_logit': output
        }
        return res
