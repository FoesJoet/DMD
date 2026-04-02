import logging
import os
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from ..utils import MetricsTop, dict_to_str
from .HingeLoss import HingeLoss

logger = logging.getLogger('MMSA')

class MSE(nn.Module):
    def __init__(self):
        super(MSE, self).__init__()

    def forward(self, pred, real):
        diffs = torch.add(real, -pred)
        n = torch.numel(diffs.data)
        mse = torch.sum(diffs.pow(2)) / n
        return mse

class DMD():
    def __init__(self, args):
        self.args = args
        # 调整类别权重以解决类别不平衡问题
        self.criterion = nn.CrossEntropyLoss(weight=torch.tensor((0.6007,2,1.24)).cuda())  # 增加中间类别的权重
        self.cosine = nn.CosineEmbeddingLoss()
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)
        self.MSE = MSE()
        self.sim_loss = HingeLoss()

    def do_train(self, model, dataloader, return_epoch_results=False):

        # 0: DMD model, 1: Homo GD, 2: Hetero GD
        params = list(model[0].parameters()) + \
                 list(model[1].parameters()) + \
                 list(model[2].parameters())

        optimizer = optim.Adam(params, lr=self.args.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, verbose=True, patience=self.args.patience)

        epochs, best_epoch = 0, 0

        # 加载预训练模型（如果存在）
        checkpoint_path = getattr(self.args, 'resume_from_checkpoint', None)
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.args.device)
            model[0].load_state_dict(checkpoint)
            print("Checkpoint loaded successfully!")

            # 可以设置从哪个epoch开始继续训练
            # 这里简单地设置best_epoch，让早停机制重新计算
            best_epoch = 0
        if return_epoch_results:
            epoch_results = {
                'train': [],
                'valid': [],
                'test': []
            }
        min_or_max = 'min' if self.args.KeyEval in ['Loss'] else 'max'
        best_valid_loss = 1e8 if min_or_max == 'min' else 0
        # min_or_max = 'max'
        # best_valid_F1 = 1e8 if min_or_max == 'min' else 0

        net = []
        net_dmd = model[0]
        net_distill_homo = model[1]
        net_distill_hetero = model[2]
        net.append(net_dmd)
        net.append(net_distill_homo)
        net.append(net_distill_hetero)
        model = net

        while True:
            epochs += 1
            y_pred, y_true = [], []
            for mod in model:
                mod.train()

            train_loss = 0.0
            left_epochs = self.args.update_epochs
            with tqdm(dataloader['train']) as td:
                for batch_data in td:

                    if left_epochs == self.args.update_epochs:
                        optimizer.zero_grad()
                    left_epochs -= 1
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    # text = batch_data['text'].to(self.args.device)  # 移除文本输入
                    labels = batch_data['labels']['M'].to(self.args.device)
                    # Labels are already classification labels (0, 1, 2)
                    labels = labels.long().view(-1)  # Convert to long tensor and remove extra dimension for CrossEntropyLoss

                    logits_homo, reprs_homo, logits_hetero, reprs_hetero = [], [], [], []

                    # 修改模型调用，移除text参数，audio和vision作为主要参数
                    output = model[0](audio, vision, text=None, is_distill=True)

                    # logits for homo GD (移除文本相关)
                    logits_homo.append(output['logits_v_homo'])
                    logits_homo.append(output['logits_a_homo'])

                    # reprs for homo GD (移除文本相关)
                    reprs_homo.append(output['repr_v_homo'])
                    reprs_homo.append(output['repr_a_homo'])

                    # logits for hetero GD (移除文本相关)
                    logits_hetero.append(output['logits_v_hetero'])
                    logits_hetero.append(output['logits_a_hetero'])

                    # reprs for hetero GD (移除文本相关)
                    reprs_hetero.append(output['repr_v_hetero'])
                    reprs_hetero.append(output['repr_a_hetero'])

                    logits_homo = torch.stack(logits_homo)
                    reprs_homo = torch.stack(reprs_homo)

                    logits_hetero = torch.stack(logits_hetero)
                    reprs_hetero = torch.stack(reprs_hetero)

                    # edges for homo distill
                    edges_homo, edges_origin_homo = model[1](logits_homo, reprs_homo)

                    # edges for hetero distill
                    edges_hetero, edges_origin_hetero = model[2](logits_hetero, reprs_hetero)

                    # task loss (移除文本相关损失)
                    loss_task_all = self.criterion(output['output_logit'], labels)
                    loss_task_v_homo = self.criterion(output['logits_v_homo'], labels)
                    loss_task_a_homo = self.criterion(output['logits_a_homo'], labels)
                    loss_task_v_hetero = self.criterion(output['logits_v_hetero'], labels)
                    loss_task_a_hetero = self.criterion(output['logits_a_hetero'], labels)
                    loss_task_c = self.criterion(output['logits_c'], labels)

                    # 更新总任务损失（移除文本相关）
                    loss_task = loss_task_all + loss_task_v_homo + loss_task_a_homo + loss_task_v_hetero + loss_task_a_hetero + loss_task_c

                    # reconstruction loss (移除文本相关)
                    loss_recon_v = self.MSE(output['recon_v'], output['origin_v'])
                    loss_recon_a = self.MSE(output['recon_a'], output['origin_a'])
                    loss_recon = loss_recon_v + loss_recon_a

                    # cycle consistency loss between s_x and s_x_r (移除文本相关)
                    loss_sv_slv = self.MSE(output['s_v'].permute(1, 2, 0), output['s_v_r'])
                    loss_sa_sla = self.MSE(output['s_a'].permute(1, 2, 0), output['s_a_r'])
                    loss_s_sr = loss_sv_slv + loss_sa_sla

                    # ort loss - debug shapes first (移除文本相关)

                    # Check if tensors are 3D
                    if len(output['s_v'].shape) == 3:
                        batch_size, seq_len, feature_dim = output['s_v'].shape
                        # Reshape from [B, T, F] to [B*T, F] for cosine similarity
                        s_v_flat = output['s_v'].reshape(-1, feature_dim)
                        c_v_flat = output['c_v'].reshape(-1, feature_dim)
                        s_a_flat = output['s_a'].reshape(-1, feature_dim)
                        c_a_flat = output['c_a'].reshape(-1, feature_dim)

                        # Create target tensor with same batch size
                        target = -1 * torch.ones(s_v_flat.size(0)).cuda()

                        cosine_similarity_s_c_v = self.cosine(s_v_flat, c_v_flat, target)
                        cosine_similarity_s_c_a = self.cosine(s_a_flat, c_a_flat, target)
                    else:
                        # If already 2D, use directly
                        target = -1 * torch.ones(output['s_v'].size(0)).cuda()
                        cosine_similarity_s_c_v = self.cosine(output['s_v'], output['c_v'], target)
                        cosine_similarity_s_c_a = self.cosine(output['s_a'], output['c_a'], target)

                    loss_ort = cosine_similarity_s_c_v + cosine_similarity_s_c_a

                    # margin loss (移除文本相关)
                    c_v, c_a = output['c_v_sim'], output['c_a_sim']
                    ids, feats = [], []
                    for i in range(labels.size(0)):
                        feats.append(c_v[i].view(1, -1))
                        feats.append(c_a[i].view(1, -1))
                        ids.append(labels[i].view(1, -1))
                        ids.append(labels[i].view(1, -1))
                    feats = torch.cat(feats, dim=0)
                    ids = torch.cat(ids, dim=0)
                    loss_sim = self.sim_loss(ids, feats)

                    # homo GD loss
                    loss_reg_homo, loss_logit_homo, loss_repr_homo = \
                        model[1].distillation_loss(logits_homo, reprs_homo, edges_homo)
                    graph_distill_loss_homo = 0.05 * (loss_logit_homo + loss_reg_homo)

                    # hetero GD loss
                    loss_reg_hetero, loss_logit_hetero, loss_repr_hetero = \
                        model[2].distillation_loss(logits_hetero, reprs_hetero, edges_hetero)
                    graph_distill_loss_hetero = 0.05 * (loss_logit_hetero + loss_repr_hetero + loss_reg_hetero)

                    combined_loss = loss_task + \
                                    graph_distill_loss_homo + graph_distill_loss_hetero + \
                                    (loss_s_sr + loss_recon + (loss_sim+loss_ort) * 0.1) * 0.1

                    combined_loss.backward()


                    if self.args.grad_clip != -1.0:
                        params = list(model[0].parameters()) + \
                                 list(model[1].parameters()) + \
                                 list(model[2].parameters())
                        nn.utils.clip_grad_value_(params, self.args.grad_clip)

                    train_loss += combined_loss.item()

                    y_pred.append(output['output_logit'].cpu())
                    y_true.append(labels.cpu())
                    if not left_epochs:
                        optimizer.step()
                        left_epochs = self.args.update_epochs
                if not left_epochs:
                    # update
                    optimizer.step()

            train_loss = train_loss / len(dataloader['train'])
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)
            logger.info(
                f">> Epoch: {epochs} "
                f"TRAIN-({self.args.model_name}) [{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] "
                f">> total_loss: {round(train_loss, 4)} "
                f"{dict_to_str(train_results)}"
            )
            # validation
            val_results = self.do_test(model[0], dataloader['valid'], mode="VAL")
            test_results = self.do_test(model[0], dataloader['test'], mode="TEST")
            cur_valid_loss = val_results[self.args.KeyEval]
            cur_valid_F1 =val_results["F1_score_Macro"]
            scheduler.step(val_results['Loss'])
            # save each epoch model
            if(epochs%10==0):
                torch.save(model[0].state_dict(), './pt/' + str(epochs) + '.pth')
            # save best model
            isBetter = cur_valid_loss <= (best_valid_loss - 1e-6) if min_or_max == 'min' else cur_valid_loss >= (best_valid_loss + 1e-6)
            # isBetter = cur_valid_F1 <= (best_valid_F1- 1e-6) if min_or_max == 'min' else cur_valid_F1 >= (best_valid_F1 + 1e-6)
            if isBetter:
                best_valid_loss, best_epoch = cur_valid_loss, epochs
                # save model
                model_save_path = './pt/dmd.pth'
                torch.save(model[0].state_dict(), model_save_path)

            if return_epoch_results:
                train_results["Loss"] = train_loss
                epoch_results['train'].append(train_results)
                epoch_results['valid'].append(val_results)
               #  test_results = self.do_test(model[0], dataloader['test'], mode="TEST")
                epoch_results['test'].append(test_results)
            # early stop
            if epochs - best_epoch >= self.args.early_stop:
                return epoch_results if return_epoch_results else None

    def do_test(self, model, dataloader, mode="VAL", return_sample_results=False):

        model.eval()
        y_pred, y_true = [], []

        eval_loss = 0.0
        if return_sample_results:
            ids, sample_results = [], []
            all_labels = []
            features = {
                "Feature_t": [],
                "Feature_a": [],
                "Feature_v": [],
                "Feature_f": [],
            }

        with torch.no_grad():
            with tqdm(dataloader) as td:
                for batch_data in td:
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    # text = batch_data['text'].to(self.args.device)  # 移除文本输入
                    labels = batch_data['labels']['M'].to(self.args.device)
                    # Labels are already classification labels (0, 1, 2)
                    labels = labels.long().view(-1)  # Convert to long tensor and remove extra dimension for CrossEntropyLoss
                    # 修改模型调用，移除text参数
                    output = model(audio, vision, text=None, is_distill=True)
                    loss = self.criterion(output['output_logit'], labels)
                    eval_loss += loss.item()
                    y_pred.append(output['output_logit'].cpu())
                    y_true.append(labels.cpu())

        eval_loss = eval_loss / len(dataloader)
        pred, true = torch.cat(y_pred), torch.cat(y_true)

        eval_results = self.metrics(pred, true)
        eval_results["Loss"] = round(eval_loss, 4)
        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels

        return eval_results