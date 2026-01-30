import torch
import torch.nn as nn
import math

class InputEmbedding(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)
        
    def forward(self, x):
        #returns (batch_size, vocab_size, d_model)
        x = self.embedding(x)
        x = x * math.sqrt(self.d_model)
        return x
    
    
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, seq_len, dropout):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)
        # Create a matrix of shape (seq_len, d_model)
        pe = torch.zeros(seq_len, d_model)
        # Create a vector of shape (seq_len)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1) # (seq_len, 1)
        # Create a vector of shape (d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)) # (d_model / 2)
        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(position * div_term) # sin(position * (10000 ** (2i / d_model))
        # Apply cosine to odd indices
        pe[:, 1::2] = torch.cos(position * div_term) # cos(position * (10000 ** (2i / d_model))
        # Add a batch dimension to the positional encoding
        pe = pe.unsqueeze(0) # (batch, seq_len, d_model)

        self.register_buffer('pe', pe)   
        
    def forward(self, x):
        #x is the input encodings
        #(batch, vocab_size, d_model) + (batch, seq_len, d_model)
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False)
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_k = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_v = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_o = nn.Linear(self.d_model, self.d_model, bias=False)
        
        self.softmax = nn.Softmax(dim=-1)
        
    def attention(self, Q, K, V, mask):
        d_k = Q.shape[-1]
        
        #(batch, num_heads, seq_len, d_k) @ (batch, num_heads, d_k, seq_len) --> (batch, num_heads, seq_len, seq_len)
        attention_weights = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)
        
        #applies masking
        if mask is not None:
            attention_weights = attention_weights.masked_fill(mask == 0, -1e9)
        
        x = self.softmax(attention_weights)
        
        #(batch, num_heads, seq_len, seq_len) @ (batch, num_heads, seq_len, d_k) --> (batch, num_heads, seq_len, d_k)
        x = x @ V
        
        return x, attention_weights
        
    def forward(self, q, k, v, mask):
        #(batch, seq_len, d_model) x (batch, d_model, d_model) --> (batch, seq_len, d_model)
        Q = self.w_q(q)
        K = self.w_k(k)
        V = self.w_v(v)
        
        #split into num_heads number of parallel attention layers (heads)
        # (batch, seq_len, d_model) --> (batch, seq_len, num_heads, d_k) --> (batch, num_heads, seq_len, d_k)
        Q = Q.view(Q.shape[0], Q.shape[1], self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(K.shape[0], K.shape[1], self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(V.shape[0], V.shape[1], self.num_heads, self.d_k).transpose(1, 2)

        x, attention_weights = self.attention(Q, K, V, mask)
        
        #(batch, num_heads, seq_len, d_k) --> (batch, seq_len, num_heads, d_k) --> (batch, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.num_heads * self.d_k)

        x = self.w_o(x)
        
        return x
    
class FeedForward(nn.Module):
    def __init__(self, d_model, dff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, dff, bias=False)
        self.fc2 = nn.Linear(dff, d_model, bias=False)
        
    def forward(self, x):
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.fc2(x)
        return x
    
class ResidualConnection(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.layerNorm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, sublayer):
        x = self.layerNorm(x + self.dropout(sublayer(x)))
        return x
    
class EncoderBlock(nn.Module):
    def __init__(self, MultiHeadAttention: MultiHeadAttention, FeedForward: FeedForward, d_model, dropout):
        super().__init__()
        self.multiheadattention = MultiHeadAttention
        self.feedforward = FeedForward
        self.residualconnections = nn.ModuleList([ResidualConnection(d_model, dropout) for _ in range(2)])
        
    def forward(self, x, mask):
        x = self.residualconnections[0](x, lambda x: self.multiheadattention(x, x, x, mask))
        x = self.residualconnections[1](x, self.feedforward)
        return x
    
class Encoder(nn.Module):
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        
    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return x
    
class DecoderBlock(nn.Module):
    def __init__(self, self_attention: MultiHeadAttention, cross_attention: MultiHeadAttention, feedforward: FeedForward, d_model, dropout):
        super().__init__()
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.feedforward = feedforward
        self.residualconnections = nn.ModuleList([ResidualConnection(d_model, dropout) for _ in range(3)])
        
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        x = self.residualconnections[0](x, lambda x: self.self_attention(x, x, x, tgt_mask))
        x = self.residualconnections[1](x, lambda x: self.cross_attention(x, encoder_output, encoder_output, src_mask))
        x = self.residualconnections[2](x, self.feedforward)
        return x
    
class Decoder(nn.Module):
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return x
    
class LinearLayer(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.linear = nn.Linear(d_model, vocab_size, bias=False)
        
    def forward(self, x):
        return self.linear(x)
    
class Transformer(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, src_embeddings: InputEmbedding, tgt_embeddings: InputEmbedding, src_pos_embed: PositionalEncoding, tgt_pos_embed: PositionalEncoding, linearlayer = LinearLayer):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embeddings = src_embeddings
        self.tgt_embeddings = tgt_embeddings
        self.src_pos_embed = src_pos_embed
        self.tgt_pos_embed = tgt_pos_embed
        self.linearlayer = linearlayer
        
        #weight sharing (section 3.4)
        self.linearlayer.linear.weight = self.tgt_embeddings.embedding.weight
        
    def encode(self, src, src_mask):
        src = self.src_embeddings(src)
        src = self.src_pos_embed(src)
        return self.encoder(src, src_mask)
    
    def decode(self, encoder_output, src_mask, tgt, tgt_mask):
        tgt = self.tgt_embeddings(tgt)
        tgt = self.tgt_pos_embed(tgt)
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)
    
    def linear(self, x):
        return self.linearlayer(x)
    
def build_transformer(src_vocab_size, tgt_vocab_size, src_seq_len, tgt_seq_len, d_model=256, layers=6, num_heads=8, dropout=0.1, dff=2048):
    #smallest model proposed in the paper implemented due to hardware limitations
    src_embed = InputEmbedding(d_model, src_vocab_size)
    tgt_embed = InputEmbedding(d_model, tgt_vocab_size)
    
    src_pos_encoding = PositionalEncoding(d_model, src_seq_len, dropout)
    tgt_pos_encoding = PositionalEncoding(d_model, tgt_seq_len, dropout)
    
    encoder_blocks = []
    for _ in range(layers):
        self_attention = MultiHeadAttention(d_model, num_heads)
        feedforward = FeedForward(d_model, dff)
        encoder_block = EncoderBlock(self_attention, feedforward, d_model, dropout)
        encoder_blocks.append(encoder_block)
        
    decoder_blocks = []
    for _ in range(layers):
        self_attention = MultiHeadAttention(d_model, num_heads)
        cross_attention = MultiHeadAttention(d_model, num_heads)
        feedforward = FeedForward(d_model, dff)
        decoder_block = DecoderBlock(self_attention, cross_attention, feedforward, d_model, dropout)
        decoder_blocks.append(decoder_block)
        
    encoder = Encoder(nn.ModuleList(encoder_blocks))
    decoder = Decoder(nn.ModuleList(decoder_blocks))
    linearlayer = LinearLayer(d_model, tgt_vocab_size)
    
    transformer = Transformer(encoder, decoder, src_embed, tgt_embed, src_pos_encoding, tgt_pos_encoding, linearlayer)
    
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
            
    return transformer

if __name__ == '__main__':
    model = build_transformer(src_vocab_size=32000, tgt_vocab_size=32000, src_seq_len=350, tgt_seq_len=350)
    
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f'Model contains {params} parameters')
    
    print(f"Encoder parameters: {sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)}")
    print(f"Decoder parameters: {sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)}")
    print(f"Source embedding parameters: {sum(p.numel() for p in model.src_embeddings.parameters() if p.requires_grad)}")
    print(f"Target embedding parameters: {sum(p.numel() for p in model.tgt_embeddings.parameters() if p.requires_grad)}")
    print(f"Linear layer parameters: {sum(p.numel() for p in model.linearlayer.parameters() if p.requires_grad)}")

