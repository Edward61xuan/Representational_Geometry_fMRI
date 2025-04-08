# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import math
import random
import pickle

from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fairscale.nn import checkpoint_wrapper, wrap

from torchscale.architecture.utils import init_bert_params
from torchscale.component.droppath import DropPath
from torchscale.component.feedforward_network import FeedForwardNetwork, make_experts
from torchscale.component.multiscale_retention import MultiScaleRetention, theta_shift
from torchscale.component.xmoe.moe_layer import MOELayer
from torchscale.component.xmoe.routing import Top1Gate, Top2Gate
from torchscale.component.multiway_network import MultiwayWrapper

try:
    from apex.normalization import FusedLayerNorm as LayerNorm
except ModuleNotFoundError:
    from torch.nn import LayerNorm

import numpy as np
NUM_BRAIN_REGIONS = 62
CONNECTOM_FILES = ['DTI_CM_processed', 'SC_dbs80_dilatecortex_processed', 'DTI_CM', 'SC_dbs80_dilatecortex']
connectom_mat = np.load('/home/gpt/lyx/drive_suppress_brains/src/run_analyses/DTI_CM.npy')

decay_hierarchy = {
    8: 1250, 29: 1250, 27: 1250, 19: 1250, 39: 1250, 60: 1250, 58: 1250, 50: 1250,
    5: 5000, 12: 5000, 21: 5000, 22: 5000, 18: 5000, 10: 5000, 36: 5000, 43: 5000, 52: 5000, 53: 5000, 49: 5000, 41: 5000,
    6: 20000, 28: 20000, 30: 20000, 2: 20000, 14: 20000, 4: 20000, 37: 20000, 59: 20000, 61: 20000, 33: 20000, 45: 20000, 35: 20000,
    17: 60000, 15: 60000, 0: 60000, 1: 60000, 26: 60000, 20: 60000, 7: 60000, 13: 60000, 3: 60000, 48: 60000, 46: 60000,
                      31: 60000, 32: 60000, 57: 60000, 51: 60000, 38: 60000, 44: 60000, 34: 60000,
    24: 80000, 23: 80000, 16: 80000, 55: 80000, 54: 80000, 47: 80000,
    25: 100000, 9: 100000, 11: 100000, 56: 100000, 40: 100000, 42: 100000
}

# =========================================================
# d2 = 384 + 384
# real_d = 384  # todo: magic number
# input_factor = np.ones((NUM_BRAIN_REGIONS, d2))
# input_region_idx_lst = [13 - 1, 13 - 1 + 31]
# for br in range(NUM_BRAIN_REGIONS):
#     if br in input_region_idx_lst:
#         input_factor[br, :] = np.array([5 for _ in range(real_d)] + [0.2 for _ in range(d2 - real_d)])
#     else:
#         input_factor[br, :] = np.array([0.2 for _ in range(real_d)] + [5 for _ in range(d2 - real_d)])
# todo: reconstruct input_factor shape ------------------------------------------------------
input_factor = np.ones((NUM_BRAIN_REGIONS, 2))
input_region_idx_lst = [13 - 1, 13 - 1 + 31]
for br in range(NUM_BRAIN_REGIONS):
    if br in input_region_idx_lst:
        input_factor[br, :] = np.array([5, 0.2])
    else:
        input_factor[br, :] = np.array([0.2, 5])
# =====================================================================================================



class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine=True):
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter('weight', None)

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        if self.weight is not None:
            output = output * self.weight
        return output


class RetNetRelPos(nn.Module):
    def __init__(self, args, decay=None):
        super().__init__()
        angle = 1.0 / (10000 ** torch.linspace(0, 1, args.decoder_embed_dim // args.decoder_retention_heads // 2))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        if decay is None:
            decay = torch.log(1 - 2 ** (-5 - torch.arange(args.decoder_retention_heads, dtype=torch.float)))
        else:
            decay = decay
        self.register_buffer("angle", angle)
        self.register_buffer("decay", decay)
        self.recurrent_chunk_size = args.recurrent_chunk_size

    def forward(self, slen, activate_recurrent=False, chunkwise_recurrent=False):
        if activate_recurrent:
            sin = torch.sin(self.angle * (slen - 1))
            cos = torch.cos(self.angle * (slen - 1))
            retention_rel_pos = ((sin, cos), self.decay.exp())
        elif chunkwise_recurrent:
            index = torch.arange(slen).to(self.decay)
            sin = torch.sin(index[:, None] * self.angle[None, :])
            cos = torch.cos(index[:, None] * self.angle[None, :])

            block_index = torch.arange(self.recurrent_chunk_size).to(self.decay)
            mask = torch.tril(torch.ones(self.recurrent_chunk_size, self.recurrent_chunk_size).to(self.decay))
            mask = torch.masked_fill(block_index[:, None] - block_index[None, :], ~mask.bool(), float("inf"))
            mask = torch.exp(mask * self.decay[:, None, None])
            mask = torch.nan_to_num(mask)
            scale = mask.sum(dim=-1, keepdim=True).sqrt() + 1e-9
            mask = mask / scale

            cross_decay = torch.exp(self.decay * self.recurrent_chunk_size)
            inner_decay = torch.exp(self.decay[:, None] * (block_index + 1))
            cross_decay = cross_decay[:, None, None]
            inner_decay = inner_decay[:, :, None] / (scale / scale[:, -1, None])
            retention_rel_pos = ((sin, cos), (mask, cross_decay, inner_decay))
        else:
            index = torch.arange(slen).to(self.decay)
            sin = torch.sin(index[:, None] * self.angle[None, :])
            cos = torch.cos(index[:, None] * self.angle[None, :])
            mask = torch.tril(torch.ones(slen, slen).to(self.decay))
            mask = torch.masked_fill(index[:, None] - index[None, :], ~mask.bool(), float("inf"))
            mask = torch.exp(mask * self.decay[:, None, None])
            mask = torch.nan_to_num(mask)
            mask = mask / (mask.sum(dim=-1, keepdim=True).sqrt() + 1e-9)
            retention_rel_pos = ((sin, cos), mask)

        return retention_rel_pos


class DecoderLayer(nn.Module):
    def __init__(
            self,
            args,
            depth,
            is_moe_layer=False,
    ):
        super().__init__()
        self.args = args
        self.embed_dim = args.decoder_embed_dim ### FIXME:1536 but not 1280
        self.dropout_module = torch.nn.Dropout(args.dropout)

        if args.drop_path_rate > 0:
            drop_path_prob = np.linspace(0, args.drop_path_rate, args.decoder_layers)[
                depth
            ]
            self.drop_path = DropPath(drop_path_prob)
        else:
            self.drop_path = None

        self.retention = self.build_retention(self.embed_dim, args)
        n_params = sum({p.data_ptr(): p.numel() for p in self.retention.parameters()}.values())
        print('ret params', n_params)

        self.normalize_before = args.decoder_normalize_before

        self.retention_layer_norm = LayerNorm(self.embed_dim, eps=args.layernorm_eps)

        self.is_moe_layer = is_moe_layer
        self.ffn_dim = args.decoder_ffn_embed_dim

        if not self.is_moe_layer:
            self.ffn = self.build_ffn(
                self.embed_dim,
                self.args,
            )
            n_params = sum({p.data_ptr(): p.numel() for p in self.ffn.parameters()}.values())
            print('ffn params', args.ffn, n_params)
        else:
            if args.moe_top1_expert:
                gate = Top1Gate(
                    self.embed_dim,
                    args.moe_expert_count,
                    use_fp32=args.moe_gating_use_fp32,
                    moe_eval_capacity_token_fraction=args.moe_eval_capacity_token_fraction,
                    use_xmoe=args.use_xmoe,
                )
            else:
                gate = Top2Gate(
                    self.embed_dim,
                    args.moe_expert_count,
                    args.moe_gating_use_fp32,
                    args.moe_second_expert_policy,
                    args.moe_normalize_gate_prob_before_dropping,
                    args.moe_eval_capacity_token_fraction,
                    use_xmoe=args.use_xmoe,
                )
            experts = make_experts(args, self.embed_dim, self.ffn_dim)
            self.moe_layer = MOELayer(gate, experts, args)

        self.final_layer_norm = LayerNorm(self.embed_dim, eps=args.layernorm_eps)

        if args.deepnorm:
            self.alpha = math.pow(2.0 * args.decoder_layers, 0.25)
        else:
            self.alpha = 1.0

    def build_ffn(self, embed_dim, args):
        return eval(args.ffn)(
            embed_dim,
            self.ffn_dim,
            args.activation_fn,
            args.dropout,
            args.activation_dropout,
            args.layernorm_eps,
            args.subln,
        )

    def build_retention(self, embed_dim, args):
        if args.retention == 'MultiScaleRetention':
            if args.retnet_use_proj_bias:
                return BiasedMultiScaleRetention(
                    args,
                    embed_dim,
                    embed_dim * 2,
                    args.decoder_retention_heads,
                )
            else:
                return MultiScaleRetention(  # MultiScaleRetention
                    args,
                    embed_dim,  # value factor is set default to 2
                    embed_dim * 2,
                    args.decoder_retention_heads,
                )
        else:
            assert args.retention == 'CustomMultiScaleRetention'
            return CustomMultiScaleRetention(  # MultiScaleRetention
                args,
                embed_dim,
                # args.decoder_ffn_embed_dim,
                embed_dim * 2,
                args.decoder_retention_heads,
            )

    def residual_connection(self, x, residual):
        return residual * self.alpha + x

    def forward(
            self,
            x,
            incremental_state=None,
            chunkwise_recurrent=False,
            retention_rel_pos=None,
    ):
        residual = x
        if self.normalize_before:
            x = self.retention_layer_norm(x)

        x = self.retention(
            x,
            incremental_state=incremental_state,
            rel_pos=retention_rel_pos,
            chunkwise_recurrent=chunkwise_recurrent,
        )
        x = self.dropout_module(x)

        if self.drop_path is not None:
            x = self.drop_path(x)

        x = self.residual_connection(x, residual)
        if not self.normalize_before:
            x = self.retention_layer_norm(x)

        residual = x
        if self.normalize_before:
            x = self.final_layer_norm(x)
        if not self.is_moe_layer:
            x = self.ffn(x)
            l_aux = None
        else:
            x, l_aux = self.moe_layer(x)

        if self.drop_path is not None:
            x = self.drop_path(x)

        x = self.residual_connection(x, residual)
        if not self.normalize_before:
            x = self.final_layer_norm(x)

        return x, l_aux


def connetome_fc(w_data, connectom_factor):
    d1, d2 = w_data.shape
    w_data = w_data.view(NUM_BRAIN_REGIONS, d1 // NUM_BRAIN_REGIONS,
                         NUM_BRAIN_REGIONS, d2 // NUM_BRAIN_REGIONS)
    # print('connetome_fc mean/std', w_data.mean().item(), w_data.std().item())
    # w_data = (w_data - w_data.mean(dim=[1, 3], keepdims=True)) / w_data.std(dim=[1, 3], keepdims=True) * 0.05  # todo: normalize: all
    # w_data = torch.abs((w_data - w_data.mean(dim=[1, 3], keepdims=True)) / w_data.std(dim=[1, 3], keepdims=True)) * 0.05  # abs
    w_data = (w_data - w_data.mean(dim=[1, 3], keepdims=True)) / w_data.std(dim=[1, 3], keepdims=True) * w_data.std()  # std_scale

    w_data = w_data * connectom_factor.view(NUM_BRAIN_REGIONS, 1, NUM_BRAIN_REGIONS, 1) / connectom_factor.max()  # todo: scale by max
    if random.random() < 0.0002:
        print('connetome_fc mean/std after', w_data.mean().item(), w_data.std().item())
        fig = plt.figure()
        plt.hist(w_data.std(dim=[1, 3]).reshape(-1,).float().detach().cpu().numpy(), bins=60)
        plt.savefig('/home/gpt/lyx/drive_suppress_brains/connect_pngs/connectome_std.png')
        plt.close(fig)
    return w_data.view(d1, d2)


def connectome_input(w_data, input_region_idx_lst, real_d):
    # fixme: transpose?
    # w_data: [d'(real)+d'(pad), Rd].transpose()
    d1, d2 = w_data.shape
    w_data = w_data.view(NUM_BRAIN_REGIONS, d1 // NUM_BRAIN_REGIONS, 2, d2 // 2)
    # print('connetome_input mean/std', w_data.mean().item(), w_data.std().item(), w_data.shape)
    # w_data = (w_data - w_data.mean(dim=[1, 3], keepdims=True)) / w_data.std(dim=[1, 3], keepdims=True) * 0.05  # todo: normalize: all
    # w_data = torch.abs((w_data - w_data.mean(dim=[1, 3], keepdims=True)) / w_data.std(dim=[1, 3], keepdims=True)) * 0.05  # abs
    w_data = (w_data - w_data.mean(dim=[1, 3], keepdims=True)) / w_data.std(dim=[1, 3], keepdims=True) * w_data.std()  # std_scale

    input_factor_tensor = torch.as_tensor(input_factor, device=w_data.device, dtype=w_data.dtype)
    w_data = w_data * input_factor_tensor.view(NUM_BRAIN_REGIONS, 1, 2, 1) / input_factor_tensor.max()  # todo: scale by max
    if random.random() < 0.001:
        print('connetome_input mean/std after', w_data.mean().item(), w_data.std().item())
        fig = plt.figure()
        plt.hist(w_data.std(dim=[1, 3]).reshape(-1, ).float().detach().cpu().numpy(), bins=10)
        plt.savefig('/home/gpt/lyx/drive_suppress_brains/connect_pngs/input_std.png')
        plt.close(fig)
    return w_data.view(d1, d2)


class CustomFeedForwardNetwork(nn.Module):
    def __init__(
        self,
        embed_dim,
        ffn_dim,
        activation_fn,
        dropout,
        activation_dropout,
        layernorm_eps,
        subln=False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.ffn_dim = ffn_dim
        assert str(activation_fn) == 'gelu'
        self.activation_fn = F.gelu
        self.activation_dropout_module = torch.nn.Dropout(activation_dropout)
        self.dropout_module = torch.nn.Dropout(dropout)

        self.fc1 = nn.Conv1d(embed_dim, ffn_dim, 1, 1, groups=NUM_BRAIN_REGIONS)  # In block
        self.fc2 = nn.Linear(ffn_dim, self.embed_dim)  # Block-wise

        self.ffn_layernorm = LayerNorm(ffn_dim, eps=layernorm_eps) if subln else None  # Across whole brain
        self.connectom_factor = nn.Parameter(torch.as_tensor(connectom_mat, dtype=torch.float), requires_grad=False)
        # self.connectom_factor = nn.Parameter(torch.ones_like(torch.as_tensor(connectom_mat, dtype=torch.float)), requires_grad=False)  # todo: no connectome

    def reset_parameters(self):
        self.fc1.reset_parameters()
        self.fc2.reset_parameters()
        if self.ffn_layernorm is not None:
            self.ffn_layernorm.reset_parameters()

    def forward(self, x):
        # x[b, l, d]
        x_shape = x.shape
        # fc1 in-block + fc2 block-wise -------------
        x = x.permute((0, 2, 1))  # [B, RD, L]
        x = self.fc1(x)  # [B, R*(FFD), L]
        x = x.permute((0, 2, 1))

        x = self.activation_fn(x.float()).type_as(x)
        x = self.activation_dropout_module(x)
        if self.ffn_layernorm is not None:
            x = self.ffn_layernorm(x)
        # -fc1 in-block + fc2 block-wise---------------------------
        x = torch.matmul(x, connetome_fc(self.fc2.weight, self.connectom_factor).transpose(1, 0))

        x = x.view(x_shape)
        x = self.dropout_module(x)
        return x


class RetNetDecoder(nn.Module):
    def __init__(
            self,
            args,
            embed_tokens=None,
            output_projection=None,
            **kwargs
    ):
        super().__init__(**kwargs)
        self.args = args
        args.ffn = 'FeedForwardNetwork'
        args.retention = 'MultiScaleRetention'

        self.dropout_module = torch.nn.Dropout(args.dropout)

        embed_dim = args.decoder_embed_dim
        self.embed_dim = embed_dim
        self.embed_scale = 1.0 if args.no_scale_embedding else math.sqrt(embed_dim)

        # self.embed_tokens = embed_tokens
        self.embed_tokens = nn.Embedding(args.vocab_size, embed_dim)

        if (
                output_projection is None
                and not args.no_output_layer
                and args.vocab_size > 0
        ):
            self.output_projection = self.build_output_projection(args)
        else:
            self.output_projection = output_projection

        if args.layernorm_embedding:
            self.layernorm_embedding = RMSNorm(embed_dim, eps=args.layernorm_eps)
        else:
            self.layernorm_embedding = None

        self.layers = nn.ModuleList([])

        moe_freq = args.moe_freq
        for i in range(args.decoder_layers):
            is_moe_layer = moe_freq != 0 and (i + 1) % moe_freq == 0
            self.layers.append(
                self.build_decoder_layer(
                    args,
                    depth=i,
                    is_moe_layer=is_moe_layer,
                )
            )

        self.num_layers = len(self.layers)

        if args.decoder_normalize_before:
            self.layer_norm = RMSNorm(embed_dim, eps=args.layernorm_eps)
        else:
            self.layer_norm = None

        self.retnet_rel_pos = RetNetRelPos(args)
        self.chunkwise_recurrent = args.chunkwise_recurrent
        self.recurrent_chunk_size = args.recurrent_chunk_size

        if args.deepnorm:
            init_scale = math.pow(8.0 * args.decoder_layers, 0.25)
            for name, p in self.named_parameters():
                if (
                        "fc1" in name
                        or "fc2" in name
                        or "out_proj" in name
                        or "v_proj" in name
                ):
                    p.data.div_(init_scale)

    def build_output_projection(
            self,
            args,
    ):
        if args.share_decoder_input_output_embed:
            output_projection = torch.nn.Linear(
                self.embed_tokens.weight.shape[1],
                self.embed_tokens.weight.shape[0],
                bias=False,
            )
            output_projection.weight = self.embed_tokens.weight
        else:
            output_projection = torch.nn.Linear(
                args.decoder_embed_dim, args.vocab_size, bias=False
            )
            torch.nn.init.normal_(
                output_projection.weight, mean=0, std=args.decoder_embed_dim ** -0.5
            )
        return output_projection

    def build_decoder_layer(
            self, args, depth, is_moe_layer=False
    ):
        layer = DecoderLayer(
            args,
            depth,
            is_moe_layer=is_moe_layer,
        )
        if args.checkpoint_activations:
            layer = checkpoint_wrapper(layer)
        if args.fsdp:
            layer = wrap(layer)
        return layer

    def forward_embedding(
            self,
            tokens,
            token_embedding=None,
            incremental_state=None,
    ):
        if incremental_state is not None and not self.is_first_step(incremental_state):
            tokens = tokens[:, -1:]

        if token_embedding is None:
            token_embedding = self.embed_tokens(tokens)

        x = embed = self.embed_scale * token_embedding

        if self.layernorm_embedding is not None:
            x = self.layernorm_embedding(x)

        x = self.dropout_module(x)

        return x, embed

    def is_first_step(self, incremental_state):
        if incremental_state is None:
            return False
        return incremental_state.get("is_first_step", False)

    def forward(
            self,
            # prev_output_tokens,
            input_ids,
            labels,
            attention_mask=None,
            incremental_state=None,
            features_only=False,
            return_all_hiddens=False,
            token_embeddings=None,
            **kwargs
    ):
        # embed tokens
        x, _ = self.forward_embedding(
            input_ids, token_embeddings, incremental_state
        )
        is_first_step = self.is_first_step(incremental_state)

        if self.chunkwise_recurrent and input_ids.size(1) % self.recurrent_chunk_size != 0:
            paddisng_len = self.recurrent_chunk_size - input_ids.size(1) % self.recurrent_chunk_size
            slen = input_ids.size(1) + padding_len
            x = F.pad(x, (0, 0, 0, padding_len))
        else:
            slen = input_ids.size(1)
        # relative position
        retention_rel_pos = self.retnet_rel_pos(slen, incremental_state is not None and not is_first_step,
                                                chunkwise_recurrent=self.chunkwise_recurrent)
        # decoder layers
        inner_states = [x]

        l_aux = []

        for idx, layer in enumerate(self.layers):
            if incremental_state is None or is_first_step:
                if is_first_step and incremental_state is not None:
                    if idx not in incremental_state:
                        incremental_state[idx] = {}
            else:
                if idx not in incremental_state:
                    incremental_state[idx] = {}

            x, l_aux_i = layer(
                x,
                incremental_state[idx] if incremental_state is not None else None,
                retention_rel_pos=retention_rel_pos,
                chunkwise_recurrent=self.chunkwise_recurrent,
            )
            l_aux.append(l_aux_i)
            inner_states.append(x)

        if self.chunkwise_recurrent and input_ids.size(1) % self.recurrent_chunk_size != 0:
            x = x[:, :input_ids.size(1), :]

        if self.layer_norm is not None:
            x = self.layer_norm(x)

        if not features_only:
            x = self.output_layer(x)

        if labels is not None:
            # move labels to correct device to enable model parallelism
            labels = labels.to(x.device)
            # Shift so that tokens < n predict n
            shift_logits = x[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            # print(loss)
            return {'loss': loss, 'logits': x,'activation': inner_states}
        else : return {'logits': x,'activation':inner_states}

    def output_layer(self, features):
        return self.output_projection(features)


class CustomMultiScaleRetention(nn.Module):
    def __init__(
            self,
            args,
            embed_dim,
            value_dim,
            num_heads,
            gate_fn="swish",
    ):
        super().__init__()
        self.args = args
        self.embed_dim = embed_dim
        self.value_dim = value_dim
        self.num_heads = num_heads
        self.head_dim = self.value_dim // num_heads
        self.key_dim = self.embed_dim // num_heads
        self.scaling = self.key_dim ** -0.5

        assert str(gate_fn) == 'swish'
        self.gate_fn = F.silu

        # GroupConv ------------------------------------------
        self.neck_ratio = 4
        self.q_proj = nn.Conv1d(embed_dim, embed_dim, 1, 1, groups=NUM_BRAIN_REGIONS, bias=False)
        self.k_proj = nn.Conv1d(embed_dim, embed_dim, 1, 1, groups=NUM_BRAIN_REGIONS, bias=False)
        self.v_proj = nn.Conv1d(embed_dim, value_dim, 1, 1, groups=NUM_BRAIN_REGIONS, bias=False)
        self.g_proj = nn.Conv1d(embed_dim, value_dim, 1, 1, groups=NUM_BRAIN_REGIONS, bias=False)
        self.out_proj = nn.Conv1d(value_dim, embed_dim, 1, 1, groups=NUM_BRAIN_REGIONS, bias=False)
        self.out_proj1 = nn.Conv1d(value_dim, embed_dim // self.neck_ratio,
                                   1, 1, groups=NUM_BRAIN_REGIONS, bias=False)
        self.out_proj2 = nn.Linear(embed_dim // self.neck_ratio, embed_dim // self.neck_ratio, bias=False)
        self.out_proj3 = nn.Conv1d(embed_dim // self.neck_ratio, embed_dim,
                                   1, 1, groups=NUM_BRAIN_REGIONS, bias=False)

        self.group_norm = RMSNorm(self.head_dim, eps=args.layernorm_eps, elementwise_affine=False)
        self.reset_parameters()
        self.connectom_factor = nn.Parameter(torch.as_tensor(connectom_mat, dtype=torch.float), requires_grad=False)

    def reset_parameters(self):
        for name, p in self.named_parameters():
            if ("q_proj" in name) or ("k_proj" in name) or ("v_proj" in name) or ("g_proj" in name):
                nn.init.xavier_uniform_(p, gain=2 ** -2.5)
            elif ("out_proj" in name):
                nn.init.xavier_uniform_(p)

    def parallel_forward(self, qr, kr, v, mask):
        bsz, tgt_len, embed_dim = v.size()

        vr = v.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)

        qk_mat = qr @ kr.transpose(-1, -2)  # bsz * m * tgt_len * tgt_len
        qk_mat = qk_mat * mask
        # invariant after normalization
        qk_mat = qk_mat / qk_mat.detach().sum(dim=-1, keepdim=True).abs().clamp(min=1)
        output = torch.matmul(qk_mat, vr)
        output = output.transpose(1, 2)
        return output

    def forward(
            self,
            x,
            rel_pos,
            chunkwise_recurrent=False,
            incremental_state=None
    ):
        bsz, tgt_len, _ = x.size()
        (sin, cos), inner_mask = rel_pos

        q = self.q_proj(x.permute((0, 2, 1))).permute((0, 2, 1))
        k = self.k_proj(x.permute((0, 2, 1))).permute((0, 2, 1))
        v = self.v_proj(x.permute((0, 2, 1))).permute((0, 2, 1))
        g = self.g_proj(x.permute((0, 2, 1))).permute((0, 2, 1))

        k *= self.scaling
        q = q.view(bsz, tgt_len, self.num_heads, self.key_dim).transpose(1, 2)
        k = k.view(bsz, tgt_len, self.num_heads, self.key_dim).transpose(1, 2)

        qr = theta_shift(q, sin, cos)
        kr = theta_shift(k, sin, cos)

        if incremental_state is not None:
            output = self.recurrent_forward(qr, kr, v, inner_mask, incremental_state)
        elif chunkwise_recurrent:
            output = self.chunk_recurrent_forward(qr, kr, v, inner_mask)
        else:
            output = self.parallel_forward(qr, kr, v, inner_mask)

        output = self.group_norm(output).reshape(bsz, tgt_len, self.head_dim * self.num_heads)

        output = self.gate_fn(g) * output

        # double GroupConv-----------------------------------------------
        output_i = self.out_proj(output.permute((0, 2, 1))).permute((0, 2, 1))
        output_c = self.out_proj3(
            torch.matmul(self.out_proj1(output.permute((0, 2, 1))).permute((0, 2, 1)),
                         connetome_fc(self.out_proj2.weight, self.connectom_factor).transpose(1, 0)).permute((0, 2, 1))).permute((0, 2, 1))
        output = output_i + output_c

        return output


class RetNetBrain_v3(nn.Module):
    """Custom FFN"""
    def __init__(
            self,
            args,
            embed_tokens=None,
            output_projection=None,
            **kwargs
    ):
        super().__init__(**kwargs)

        self._NUM_BRAIN_REGIONS = NUM_BRAIN_REGIONS
        # tunable: block_per_region; iteration_time
        self._BLOCK_PER_REGION = 6
        self.iteration_time = 1
        self.args = args
        # self.config = args
        self.input_region_idx_lst = [13 - 1, 13 - 1 + 31]

        self.dropout_module = torch.nn.Dropout(args.dropout)  # Dropout Embedding

        embed_dim = args.decoder_embed_dim
        input_embed_dim = 384
        self.input_embed_dim = input_embed_dim
        assert input_embed_dim >= embed_dim // NUM_BRAIN_REGIONS
        self.embed_dim = embed_dim
        self.embed_scale = 1.0 if args.no_scale_embedding else math.sqrt(input_embed_dim)  # No scale

        self.embed_tokens = nn.Embedding(args.vocab_size, input_embed_dim)

        if args.layernorm_embedding:  # Default False
            self.layernorm_embedding = LayerNorm(input_embed_dim, eps=args.layernorm_eps)
        else:
            self.layernorm_embedding = None

        # Build Brain Regions, each region is a head
        args.decoder_retention_heads = NUM_BRAIN_REGIONS
        args.ffn = 'CustomFeedForwardNetwork'
        args.retention = 'CustomMultiScaleRetention'
        self.regions = nn.ModuleList([self.build_decoder_layer(args, depth=i)
                                      for i in range(self._BLOCK_PER_REGION)])
        # lamda = torch.as_tensor([200 / decay_hierarchy[i] for i in range(self._NUM_BRAIN_REGIONS)], dtype=torch.float)
        # lamda = 2 ** (-5 - torch.arange(self._NUM_BRAIN_REGIONS, dtype=torch.float) / 20)  # no time constant
        lamda = 2 ** (-5 - torch.zeros(self._NUM_BRAIN_REGIONS, dtype=torch.float) / 20)  # no time constant  # todo
        self.retnet_rel_pos = RetNetRelPos(args, torch.log(1 - lamda))
        self.input_fc = nn.Linear(input_embed_dim * 2, embed_dim, bias=False)
        self.initial_all_x = nn.Parameter(torch.randn(1, 1, input_embed_dim) * 0.01)

        # Build output project of size 16 * NUM_BRAIN_REGIONS
        args.decoder_retention_heads = 1
        args.ffn = 'FeedForwardNetwork'
        args.retention = 'MultiScaleRetention'
        # args.decoder_embed_dim = input_embed_dim
        args.decoder_embed_dim = 16 * NUM_BRAIN_REGIONS
        args.decoder_ffn_embed_dim = input_embed_dim


        if (
                output_projection is None
                and not args.no_output_layer
                and args.vocab_size > 0
        ):
            self.output_projection = self.build_output_projection(args)
        else:
            self.output_projection = output_projection

        if args.decoder_normalize_before:
            self.layer_norm = LayerNorm(embed_dim, eps=args.layernorm_eps)
            # Normalize before output layer
        else:
            self.layer_norm = None

        self.chunkwise_recurrent = args.chunkwise_recurrent
        self.recurrent_chunk_size = args.recurrent_chunk_size

        if args.deepnorm:  # False
            init_scale = math.pow(8.0 * args.decoder_layers, 0.25)
            for name, p in self.named_parameters():
                if (
                        "fc1" in name
                        or "fc2" in name
                        or "out_proj" in name
                        or "v_proj" in name
                ):
                    p.data.div_(init_scale)

        if args.subln:  # True
            init_scale = math.sqrt(math.log(args.decoder_layers * 2))
            for name, p in self.named_parameters():
                if (
                        "fc1" in name
                        or "fc2" in name
                        or "out_proj" in name
                        or "v_proj" in name
                ):
                    p.data.mul_(init_scale)

    def build_output_projection(
            self,
            args,
    ):
        if args.share_decoder_input_output_embed:
            output_projection = torch.nn.Linear(
                self.embed_tokens.weight.shape[1],
                self.embed_tokens.weight.shape[0],
                bias=False,
            )
            output_projection.weight = self.embed_tokens.weight
        else:
            output_projection = torch.nn.Linear(
                args.decoder_embed_dim, args.vocab_size, bias=False
            )
            torch.nn.init.normal_(
                output_projection.weight, mean=0, std=args.decoder_embed_dim ** -0.5
            )
        return output_projection

    def build_decoder_layer(
            self, args, depth, is_moe_layer=False
    ):
        layer = DecoderLayer(
            args,
            depth,
            is_moe_layer=is_moe_layer,
        )
        if args.checkpoint_activations:
            layer = checkpoint_wrapper(layer)
        if args.fsdp:
            layer = wrap(layer)
        return layer

    def forward_embedding(
            self,
            tokens,
            token_embedding=None,
            incremental_state=None,
    ):
        if incremental_state is not None and not self.is_first_step(incremental_state):
            tokens = tokens[:, -1:]

        if token_embedding is None:
            token_embedding = self.embed_tokens(tokens)

        x = embed = self.embed_scale * token_embedding

        if self.layernorm_embedding is not None:
            x = self.layernorm_embedding(x)

        x = self.dropout_module(x)

        return x, embed

    def is_first_step(self, incremental_state):
        if incremental_state is None:
            return False
        return incremental_state.get("is_first_step", False)

    def forward(
            self,
            # prev_output_tokens,
            input_ids,
            labels,
            attention_mask=None,
            incremental_state=None,
            features_only=False,
            return_all_hiddens=False,
            token_embeddings=None,
            **kwargs
    ):
        assert incremental_state is None
        # embed tokens
        prev_output_tokens = input_ids
        x, _ = self.forward_embedding(
            prev_output_tokens, token_embeddings, incremental_state
        )
        is_first_step = self.is_first_step(incremental_state)

        if self.chunkwise_recurrent and prev_output_tokens.size(1) % self.recurrent_chunk_size != 0:
            padding_len = self.recurrent_chunk_size - prev_output_tokens.size(1) % self.recurrent_chunk_size
            slen = prev_output_tokens.size(1) + padding_len
            x = F.pad(x, (0, 0, 0, padding_len))
        else:
            slen = prev_output_tokens.size(1)

        retention_rel_pos = self.retnet_rel_pos(slen, incremental_state is not None and not is_first_step,
                                                chunkwise_recurrent=self.chunkwise_recurrent)

        padded_x = [x]
        assert len(padded_x) == self.iteration_time
        # =================================================
        pseudo_x = self.initial_all_x.repeat(*x.shape[:2], 1)
        all_x = None
        act_to_save = []
        for iter in range(self.iteration_time):
            # ==============================================
            incremental_state = None

            input_x = torch.matmul(torch.cat((padded_x[iter], pseudo_x), dim=-1),
                                   connectome_input(self.input_fc.weight, self.input_region_idx_lst, self.input_embed_dim).transpose(1, 0))

            if all_x is not None:
                raise NotImplementedError

            else:
                all_x = input_x
            all_x = all_x.view(*all_x.shape[:2], -1)  # [B, L, RD]
            act_to_save.append(all_x)
            for bl in range(self._BLOCK_PER_REGION):
                all_x, l_aux_i = self.regions[bl](
                    all_x,
                    incremental_state if incremental_state is not None else None,
                    retention_rel_pos=retention_rel_pos,
                    chunkwise_recurrent=self.chunkwise_recurrent
                )
                act_to_save.append(all_x)

            all_x = all_x.view(*all_x.shape[:2], self._NUM_BRAIN_REGIONS, self.embed_dim // NUM_BRAIN_REGIONS)  # [B, L, R, D]
            if random.random() < 0.0005:
                print('mean std', iter, 'mean', all_x.mean(dim=[0, 1, 3]), '\n std', all_x.std(dim=[0, 1, 3]))
            all_x = all_x.view(*all_x.shape[:2], -1)  # redundant

        all_x = all_x.view(*all_x.shape[:2], -1)

        x = all_x.view(*all_x.shape[:2], NUM_BRAIN_REGIONS, -1)[:, :, :, :16].contiguous().view(*all_x.shape[:2], -1)

        if self.chunkwise_recurrent and prev_output_tokens.size(1) % self.recurrent_chunk_size != 0:
            x = x[:, :prev_output_tokens.size(1), :]

        if self.layer_norm is not None:
            x = self.layer_norm(x)

        if not features_only:
            x = self.output_layer(x)

        if labels is not None:
            # move labels to correct device to enable model parallelism
            labels = labels.to(x.device)
            # Shift so that tokens < n predict n
            shift_logits = x[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            # print(loss)
            return {'loss': loss, 'logits': x, 'activation': act_to_save}
        else : return {'logits': x, 'activation': act_to_save}

    def output_layer(self, features):
        return self.output_projection(features)


if __name__ == '__main__':
    import torch
    from torchscale.architecture.config import RetNetConfig

    # ===========================================================================
    config = RetNetConfig(vocab_size=50257)
    'decoder_embed_dim=5952,decoder_ffn_embed_dim=11904,decoder_retention_heads=62,vocab_size=50257,decoder_layers=6'
    config.decoder_embed_dim = 5952
    config.decoder_ffn_embed_dim = 3968
    config.decoder_retention_heads = 62
    config.vocab_size = 50257
    config.decoder_layers = 6
    config.decoder_normalize_before = False

    print(config)
    for attr in config.__dict__.keys():
        print(attr, getattr(config, attr, None))

    retnet = RetNetBrain_v3(config)
    print(retnet)
    # ---------------------------------------------------------------------
    # config = RetNetConfig(vocab_size=50257)
    # config.ffn = 'FeedForwardNetwork'
    # config.retention = 'MultiScaleRetention'
    # # config.decoder_embed_dim = 768 * 2
    # # config.decoder_ffn_embed_dim = 1536 * 2
    # # config.decoder_retention_heads = 3 * 2
    # config.decoder_layers = 6
    # retnet = RetNetDecoder(config)
    n_params = sum({p.data_ptr(): p.numel() for p in retnet.parameters()}.values())
    print(n_params)
    # =======================================================================

    B, L = 8, 384,
    input_ids = torch.ones(B, L, dtype=torch.long)
    labels = input_ids
    output = retnet(input_ids, labels)
    print(output['loss'], output['logits'].shape)

    def train():
        retnet.train()
        retnet.cuda()
        optimizer = torch.optim.AdamW(retnet.parameters(), lr=1e-2)
        for _ in range(10000):
            input_ids = torch.randint(0, 100, (B, L), dtype=torch.long).cuda()
            labels = input_ids
            output = retnet(input_ids, labels)
            loss = output['loss']
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            print(loss)

    train()

class RetNetBrain_v4(nn.Module):
    """
        Custom FFN
        <br>层数与参数量和gpt2对齐
    """
    
    def __init__(
            self,
            args,
            embed_tokens=None,
            output_projection=None,
            **kwargs
    ):
        super().__init__(**kwargs)

        
        # tunable: iteration_time 
        self.iteration_time = 1 
        self.args = args
        self._NUM_BRAIN_REGIONS = args.decoder_retention_heads
        self._BLOCK_PER_REGION = args.decoder_layers ### Modification1：_BLOCK_PER_REGION consist with 'decoder_layers' from args(config)
        
        self.input_region_idx_lst = [13 - 1, 13 - 1 + 31]

        self.dropout_module = torch.nn.Dropout(args.dropout)  # Dropout Embedding

        embed_dim = args.decoder_embed_dim
        input_embed_dim = 384
        self.input_embed_dim = input_embed_dim
        assert input_embed_dim >= embed_dim // NUM_BRAIN_REGIONS
        self.embed_dim = embed_dim
        self.embed_scale = 1.0 if args.no_scale_embedding else math.sqrt(input_embed_dim)  # No scale 
        #???这个scale是干嘛的
        self.embed_tokens = nn.Embedding(args.vocab_size, input_embed_dim)

        if args.layernorm_embedding:  # Default False
            self.layernorm_embedding = LayerNorm(input_embed_dim, eps=args.layernorm_eps)
        else:
            self.layernorm_embedding = None

        # Build Brain Regions, each region is a head
        args.decoder_retention_heads = NUM_BRAIN_REGIONS
        args.ffn = 'CustomFeedForwardNetwork'
        args.retention = 'CustomMultiScaleRetention'
        self.regions = nn.ModuleList([self.build_decoder_layer(args, depth=i)
                                      for i in range(self._BLOCK_PER_REGION)])
        # lamda = torch.as_tensor([200 / decay_hierarchy[i] for i in range(self._NUM_BRAIN_REGIONS)], dtype=torch.float)
        # lamda = 2 ** (-5 - torch.arange(self._NUM_BRAIN_REGIONS, dtype=torch.float) / 20)  # no time constant
        lamda = 2 ** (-5 - torch.zeros(self._NUM_BRAIN_REGIONS, dtype=torch.float) / 20)  # no time constant  # todo
        self.retnet_rel_pos = RetNetRelPos(args, torch.log(1 - lamda))
        self.input_fc = nn.Linear(input_embed_dim * 2, embed_dim, bias=False)
        self.initial_all_x = nn.Parameter(torch.randn(1, 1, input_embed_dim) * 0.01)

        # Build output project of size 16 * NUM_BRAIN_REGIONS
        args.decoder_retention_heads = 1
        args.ffn = 'FeedForwardNetwork'
        args.retention = 'MultiScaleRetention'
        ### 问题：为什么要再定义一遍args.ffn/retention
        # args.decoder_embed_dim = input_embed_dim
        args.decoder_embed_dim = 16 * NUM_BRAIN_REGIONS 
        args.decoder_ffn_embed_dim = input_embed_dim


        if (
                output_projection is None
                and not args.no_output_layer
                and args.vocab_size > 0
        ):
            self.output_projection = self.build_output_projection(args)
        else:
            self.output_projection = output_projection
        # output projection:(decoder_embed_dim, vocab_size)
        if args.decoder_normalize_before:
            self.layer_norm = LayerNorm(embed_dim, eps=args.layernorm_eps)
            # Normalize before output layer
        else:
            self.layer_norm = None

        self.chunkwise_recurrent = args.chunkwise_recurrent
        self.recurrent_chunk_size = args.recurrent_chunk_size

        if args.deepnorm:  # False
            init_scale = math.pow(8.0 * args.decoder_layers, 0.25)
            for name, p in self.named_parameters():
                if (
                        "fc1" in name
                        or "fc2" in name
                        or "out_proj" in name
                        or "v_proj" in name
                ):
                    p.data.div_(init_scale)

        if args.subln:  # True
            init_scale = math.sqrt(math.log(args.decoder_layers * 2))
            for name, p in self.named_parameters():
                if (
                        "fc1" in name
                        or "fc2" in name
                        or "out_proj" in name
                        or "v_proj" in name
                ):
                    p.data.mul_(init_scale)

    def build_output_projection(
            self,
            args,
    ):
        if args.share_decoder_input_output_embed:
            output_projection = torch.nn.Linear(
                self.embed_tokens.weight.shape[1],
                self.embed_tokens.weight.shape[0],
                bias=False,
            )
            output_projection.weight = self.embed_tokens.weight
        else:
            output_projection = torch.nn.Linear(
                args.decoder_embed_dim, args.vocab_size, bias=False
            )
            torch.nn.init.normal_(
                output_projection.weight, mean=0, std=args.decoder_embed_dim ** -0.5
            )
        return output_projection

    def build_decoder_layer(
            self, args, depth, is_moe_layer=False
    ):
        layer = DecoderLayer(
            args,
            depth,
            is_moe_layer=is_moe_layer,
        )
        if args.checkpoint_activations:
            layer = checkpoint_wrapper(layer)
        if args.fsdp:
            layer = wrap(layer)
        return layer

    def forward_embedding(
            self,
            tokens,
            token_embedding=None,
            incremental_state=None,
    ):
        if incremental_state is not None and not self.is_first_step(incremental_state):
            tokens = tokens[:, -1:]

        if token_embedding is None:
            token_embedding = self.embed_tokens(tokens)

        x = embed = self.embed_scale * token_embedding

        if self.layernorm_embedding is not None:
            x = self.layernorm_embedding(x)

        x = self.dropout_module(x)

        return x, embed

    def is_first_step(self, incremental_state):
        if incremental_state is None:
            return False
        return incremental_state.get("is_first_step", False)

    def forward(
            self,
            # prev_output_tokens,
            input_ids,
            labels,
            attention_mask=None,
            incremental_state=None,
            features_only=False,
            return_all_hiddens=False,
            token_embeddings=None,
            **kwargs
    ):
        assert incremental_state is None
        # embed tokens
        prev_output_tokens = input_ids
        x, _ = self.forward_embedding(
            prev_output_tokens, token_embeddings, incremental_state
        )
        is_first_step = self.is_first_step(incremental_state)

        if self.chunkwise_recurrent and prev_output_tokens.size(1) % self.recurrent_chunk_size != 0:
            padding_len = self.recurrent_chunk_size - prev_output_tokens.size(1) % self.recurrent_chunk_size
            slen = prev_output_tokens.size(1) + padding_len
            x = F.pad(x, (0, 0, 0, padding_len))
        else:
            slen = prev_output_tokens.size(1)

        retention_rel_pos = self.retnet_rel_pos(slen, incremental_state is not None and not is_first_step,
                                                chunkwise_recurrent=self.chunkwise_recurrent)

        padded_x = [x]
        assert len(padded_x) == self.iteration_time
        # =================================================
        pseudo_x = self.initial_all_x.repeat(*x.shape[:2], 1)
        all_x = None
        act_to_save = []
        for iter in range(self.iteration_time):
            # ==============================================
            incremental_state = None

            input_x = torch.matmul(torch.cat((padded_x[iter], pseudo_x), dim=-1),
                                   connectome_input(self.input_fc.weight, self.input_region_idx_lst, self.input_embed_dim).transpose(1, 0))

            if all_x is not None:
                raise NotImplementedError

            else:
                all_x = input_x
            all_x = all_x.view(*all_x.shape[:2], -1)  # [B, L, RD]
            act_to_save.append(all_x)
            for bl in range(self._BLOCK_PER_REGION):
                all_x, l_aux_i = self.regions[bl](
                    all_x,
                    incremental_state if incremental_state is not None else None,
                    retention_rel_pos=retention_rel_pos,
                    chunkwise_recurrent=self.chunkwise_recurrent
                )
                act_to_save.append(all_x)

            all_x = all_x.view(*all_x.shape[:2], self._NUM_BRAIN_REGIONS, self.embed_dim // NUM_BRAIN_REGIONS)  # [B, L, R, D]
            if random.random() < 0.0005:
                print('mean std', iter, 'mean', all_x.mean(dim=[0, 1, 3]), '\n std', all_x.std(dim=[0, 1, 3]))
            all_x = all_x.view(*all_x.shape[:2], -1)  # redundant

        all_x = all_x.view(*all_x.shape[:2], -1)

        x = all_x.view(*all_x.shape[:2], NUM_BRAIN_REGIONS, -1)[:, :, :, :16].contiguous().view(*all_x.shape[:2], -1)

        if self.chunkwise_recurrent and prev_output_tokens.size(1) % self.recurrent_chunk_size != 0:
            x = x[:, :prev_output_tokens.size(1), :]

        if self.layer_norm is not None:
            x = self.layer_norm(x)

        if not features_only:
            x = self.output_layer(x)

        if labels is not None:
            # move labels to correct device to enable model parallelism
            labels = labels.to(x.device)
            # Shift so that tokens < n predict n
            shift_logits = x[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            # print(loss)
            return {'loss': loss, 'logits': x, 'activation': act_to_save}
        else : return {'logits': x, 'activation': act_to_save}

    def output_layer(self, features):
        return self.output_projection(features)
    
class RetNetDecoderBiased(RetNetDecoder):
    def __init__(
            self,
            args,
            embed_tokens=None,
            output_projection=None,
            **kwargs
    ):
        super().__init__(args, embed_tokens, output_projection, **kwargs)
    
    def build_retention(self, embed_dim, args):
        if args.retention == "BiasedMultiScaleRetention":
            return BiasedMultiScaleRetention(args, embed_dim, embed_dim*2, args.decoder_retention_heads)

class BiasedMultiScaleRetention(MultiScaleRetention):
    def __init__(self, args, embed_dim, value_dim, num_heads, gate_fn="swish"):
        super().__init__(args, embed_dim, value_dim, num_heads, gate_fn)
      
        # 覆盖投影层定义，强制启用bias
        self.q_proj = MultiwayWrapper(args, nn.Linear(embed_dim, embed_dim, bias=True))
        self.k_proj = MultiwayWrapper(args, nn.Linear(embed_dim, embed_dim, bias=True))
        self.v_proj = MultiwayWrapper(args, nn.Linear(embed_dim, value_dim, bias=True))
        self.g_proj = MultiwayWrapper(args, nn.Linear(embed_dim, value_dim, bias=True))
        self.out_proj = MultiwayWrapper(args, nn.Linear(value_dim, embed_dim, bias=True))
      
        # 重新初始化参数
        self.reset_parameters() 