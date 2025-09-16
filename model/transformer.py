import torch
from torch import nn
from .attention import MultiAttentionLayer, PositionalEncoding
class TransformerBlock(nn.Module):
    def __init__(self, d_model:int, head_num:int, d_ff:int, dropout:float=0.1):
        super(TransformerBlock, self).__init__()
        self.multi_attention_layer = MultiAttentionLayer(d_model, head_num)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.dropout_layer = nn.Dropout(dropout)
    def forward(self, x, mask):
        f_x, attention_weights = self.multi_attention_layer(x, mask)
        x = self.norm1(x + self.dropout_layer(f_x))
        x = self.norm2(x + self.dropout_layer(self.feedforward(x)))

        return x, attention_weights





class Transformer(nn.Module):
    def __init__(
            self,
            vocab_size: int,
            d_model: int = 128,
            num_heads: int = 8,
            num_layers: int = 6,
            d_ff: int = 512,
            max_len: int = 512,
            num_classes:int = 2,
            dropout: float = 0.1
    ):
        super(Transformer, self).__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.transformer_layers = nn.ModuleList([
            TransformerBlock(d_model,num_heads,d_ff,dropout)
            for _ in range(num_layers)
        ])
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model//2, num_classes)
        )
        self.dropout = nn.Dropout(dropout)
        self._init_weights()
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.1)

    def create_padding_mask(self, x, pad_token_id=0):
        return (x != pad_token_id).unsqueeze(1).unsqueeze(2)#对pad token进行掩码
        # 注意这里是   bs , 1 , 1 , vocab_size   而不是   bs,1 ,v_size,1

    def forward(self, x, return_attention=False):  #bs, vocab_size
        mask = self.create_padding_mask(x)
        x = self.embedding(x) * self.d_model ** 0.5
        x = self.pos_encoding(x)
        x = self.dropout(x)
        attention_weight_list = []
        for layer in self.transformer_layers:
            x, attention_weights = layer(x, mask) # 把信息掩码矩阵传入
            if return_attention:
                attention_weight_list.append(attention_weights)
        mask_expand = mask.squeeze(1).squeeze(1).unsqueeze(-1).float()#bs,seq,1
        x_masked = x * mask_expand # bs , seq ,d_model
        x_pooled = x_masked.sum(dim=1) / mask_expand.sum(dim=1)

        output = self.classifier(x_pooled)
        if return_attention:
            return output, attention_weight_list
        return output




