import math

import torch

from torch import nn
import torch.nn.functional as F

class MultiAttentionLayer(nn.Module):
    def __init__(self, d_model, head_num, dropout: float=0.1):
        super().__init__()
        assert d_model % head_num == 0, "d_model必须能被num_heads整除"
        self.d_model = d_model
        self.head_num = head_num
        self.d_head = d_model // head_num
        self.Q = nn.Linear(d_model, d_model)
        self.K = nn.Linear(d_model, d_model)
        self.V = nn.Linear(d_model, d_model)
        self.O = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def multi_attention_calculate(self, qx, kx, vx, mask):
        scores = torch.matmul(qx, kx.transpose(-2,-1)) / math.sqrt(self.d_head) #  batch_size, head_num ，vocab_size, vocab_size
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attention_weight = F.softmax(scores, dim=-1)   #  batch_size, head_num ，vocab_size, vocab_size
        attention_weight = self.dropout(attention_weight)
        output = torch.matmul(attention_weight, vx) #  batch_size, head_num ，vocab_size, d_head
        return output, attention_weight

    def forward(self, x, mask=None):  # x: batch_size, vocab_size, d_model
        batch_size = x.shape[0]
        qx = self.Q(x).view(batch_size, -1, self.head_num, self.d_head).transpose(1,2)
        kx = self.K(x).view(batch_size, -1, self.head_num, self.d_head).transpose(1,2)
        vx = self.V(x).view(batch_size, -1, self.head_num, self.d_head).transpose(1,2)
        attention_output, attention_weight = self.multi_attention_calculate(qx, kx, vx, mask)
        attention_output = attention_output.transpose(1,2).contiguous().view(batch_size,-1,self.d_model)
        output = self.O(attention_output)
        return output, attention_weight

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000): # batch_size, seq_len, d_model
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        t = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) # [max_len, 1]
        w_k = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0)) / d_model) #[d_model/2]
        pe[:, 0::2] = torch.sin(w_k * t)
        pe[:, 1::2] = torch.cos(w_k * t)
        pe.unsqueeze_(0) # 1, max_len, d_model
        self.register_buffer('pe', pe)

    def forward(self, x):

        return x + self.pe[:, x.size(1), :]



