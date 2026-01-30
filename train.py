import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import LambdaLR

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

from model import build_transformer

from dataset import BilingualDataset, causal_mask

from config import get_config, get_weights_file_path

from tqdm import tqdm

import os

from pathlib import Path

def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    # Precompute the encoder output and reuse it for every step
    encoder_output = model.encode(source, source_mask)
    # Initialize the decoder input with the sos token
    decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(device)
    while True:
        if decoder_input.size(1) == max_len:
            break

        # build mask for target
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)

        # calculate output
        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

        # get next token
        prob = model.linear(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        decoder_input = torch.cat(
            [decoder_input, torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(device)], dim=1
        )

        if next_word == eos_idx:
            break

    return decoder_input.squeeze(0)

def validation(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, print_msg,  num_examples=1):
    model.eval()
    count = 0

    source_texts = []
    expected = []
    predicted = []

    try:
        # get the console window width
        with os.popen('stty size', 'r') as console:
            _, console_width = console.read().split()
            console_width = int(console_width)
    except:
        # If we can't get the console width, use 80 as default
        console_width = 80

    with torch.no_grad():
        for batch in validation_ds:
            count += 1
            encoder_input = batch["encoder_input"].to(device) # (b, seq_len)
            encoder_mask = batch["encoder_mask"].to(device) # (b, 1, 1, seq_len)

            # check that the batch size is 1
            assert encoder_input.size(
                0) == 1, "Batch size must be 1 for validation"

            model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device)

            source_text = batch["src_text"][0]
            target_text = batch["tgt_text"][0]
            model_out_text = tokenizer_tgt.decode(model_out.detach().cpu().numpy())

            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)
            
            # Print the source, target and model output
            print_msg('-'*console_width)
            print_msg(f"{f'SOURCE: ':>12}{source_text}")
            print_msg(f"{f'TARGET: ':>12}{target_text}")
            print_msg(f"{f'PREDICTED: ':>12}{model_out_text}")

            if count == num_examples:
                print_msg('-'*console_width)
                break
            
def get_all_sentences(ds, lang):
    for item in ds:
        yield item['translation'][lang]

def build_tokenizer(ds, lang):
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
    tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
    return tokenizer

def get_dataset(config):
    dataset = load_dataset(f"{config['datasource']}",f"{config['src_lang']}-{config['tgt_lang']}", split='train')
    
    src_tokenizer = build_tokenizer(dataset, config['src_lang'])
    tgt_tokenizer = build_tokenizer(dataset, config['tgt_lang'])
    
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset_raw, val_dataset_raw = random_split(dataset, [train_size, val_size])
    
    train_dataset = BilingualDataset(train_dataset_raw, src_tokenizer, tgt_tokenizer, config['src_lang'], config['tgt_lang'], config['seq_len'])
    val_dataset = BilingualDataset(val_dataset_raw, src_tokenizer, tgt_tokenizer, config['src_lang'], config['tgt_lang'], config['seq_len'])
    
    train_dataloader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_dataloader =  DataLoader(val_dataset, batch_size=1, shuffle=True)
    
    return train_dataloader, val_dataloader, src_tokenizer, tgt_tokenizer

def get_lr_scheduler(optimizer, d_model, warmup_steps):
    def lr_lambda(step):
        if step == 0:  # Avoid division by zero for the first step
            step = 1
        return (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))
    return LambdaLR(optimizer, lr_lambda=lr_lambda)

def get_transformer(config, src_vocab_size, tgt_vocab_size):
    return build_transformer(src_vocab_size, tgt_vocab_size, config['seq_len'], config['seq_len'])

def train_model(config):
    train_loss = []
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Currently using {device}')
    device = torch.device(device)
    
    Path(f"{config['datasource']}_{config['model_folder']}").mkdir(parents=True, exist_ok=True)
    
    train_dataloader, val_dataloader, src_tokenizer, tgt_tokenizer = get_dataset(config)
    
    model = get_transformer(config, src_tokenizer.get_vocab_size(), tgt_tokenizer.get_vocab_size()).to(device)
        
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], betas=(0.9, 0.98), eps=1e-9)
    
    scheduler = get_lr_scheduler(optimizer, config['d_model'], config['warmup_steps'])
    
    loss_fn = nn.CrossEntropyLoss(ignore_index=src_tokenizer.token_to_id('[PAD]'), label_smoothing=0.1).to(device)
    
    for epoch in range(config['num_epochs']):
        torch.cuda.empty_cache()
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f"Processing Epoch {epoch:02d}")
        for batch in batch_iterator:
            encoder_input = batch['encoder_input'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)
            
            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
            linear_output = model.linear(decoder_output)

            label = batch['label'].to(device)
            loss = loss_fn(linear_output.view(-1, tgt_tokenizer.get_vocab_size()), label.view(-1))
            train_loss.append(loss.item())
            batch_iterator.set_postfix({"loss": f"{loss.item():6.3f}"})
            
            optimizer.zero_grad()
            
            loss.backward()
            
            optimizer.step()
            scheduler.step()
            
        validation(model, val_dataloader, src_tokenizer, tgt_tokenizer, config['seq_len'], device, lambda msg: batch_iterator.write(msg))
        model_filename = get_weights_file_path(config, f"{epoch:02d}")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, model_filename)
        
    return train_loss
        
if __name__ == '__main__':
    config = get_config()
    train_loss = train_model(config)
    f = open('train_loss.txt', 'w')
    f.write(str(train_loss))
    f.close()
