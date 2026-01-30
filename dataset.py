import torch
import torch.nn as nn
from torch.utils.data import Dataset

class BilingualDataset(Dataset):
    def __init__(self, ds, src_tokenizer, tgt_tokenizer, src_lang, tgt_lang, seq_len):
        super().__init__()
        self.seq_len = seq_len
        
        self.ds = ds
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        
        self.sos_token = torch.tensor([tgt_tokenizer.token_to_id('[SOS]')], dtype=torch.int64)
        self.eos_token = torch.tensor([tgt_tokenizer.token_to_id('[EOS]')], dtype=torch.int64)
        self.pad_token = torch.tensor([tgt_tokenizer.token_to_id('[PAD]')], dtype=torch.int64)
        
    def __len__(self):
        return len(self.ds)
    
    def __getitem__(self, idx):
        src_target_pair = self.ds[idx]
        src_text = src_target_pair['translation'][self.src_lang]
        tgt_text = src_target_pair['translation'][self.tgt_lang]
        
        encoder_tokens = self.src_tokenizer.encode(src_text).ids
        decoder_tokens = self.tgt_tokenizer.encode(tgt_text).ids

         # We leave space for the [SOS] and [EOS] tokens
        if len(encoder_tokens) > self.seq_len - 2:
            encoder_tokens = encoder_tokens[:self.seq_len - 2]
            
        # We leave space for the [SOS] token. The [EOS] will be part of the label.
        if len(decoder_tokens) > self.seq_len - 1:
            decoder_tokens = decoder_tokens[:self.seq_len - 1]
        
        num_encoder_tokens = self.seq_len - len(encoder_tokens) - 2
        num_decoder_tokens = self.seq_len - len(decoder_tokens) - 1
        
        encoder_input = torch.cat(
            [self.sos_token, 
             torch.tensor(encoder_tokens, dtype=torch.int64), 
             self.eos_token, 
             torch.tensor([self.pad_token] * num_encoder_tokens, dtype=torch.int64)
             ], 
            dim=0,
            )
        
        decoder_input = torch.cat([
            self.sos_token, 
            torch.tensor(decoder_tokens, dtype=torch.int64),
            torch.tensor([self.pad_token] * num_decoder_tokens, dtype=torch.int64),
            ],
            dim=0,
            )
        
        label = torch.cat([
            torch.tensor(decoder_tokens, dtype=torch.int64),
            self.eos_token,
            torch.tensor([self.pad_token] * num_decoder_tokens, dtype=torch.int64),
            ],
            dim=0
            )
        
        return {
            'encoder_input': encoder_input,
            'decoder_input': decoder_input,
            'encoder_mask': (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int(),
            'decoder_mask': (decoder_input != self.pad_token).unsqueeze(0).unsqueeze(2).int() & causal_mask(decoder_input.size(0)),
            'label': label,
            'src_text': src_text,
            'tgt_text': tgt_text,
        }
        
def causal_mask(size):
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0
        