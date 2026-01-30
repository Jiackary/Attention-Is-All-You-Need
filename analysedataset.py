import torch
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# This config is just for the analysis script
config = {
    "datasource": 'opus_books',
    "src_lang": "en",
    "tgt_lang": "fr",
}

def get_all_sentences(ds, lang):
    for item in ds:
        yield item['translation'][lang]

def build_tokenizer(ds, lang):
    print(f"Building tokenizer for '{lang}'...")
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
    tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
    return tokenizer

def analyze_lengths():
    print("Loading dataset...")
    # Load the full training dataset
    dataset = load_dataset(f"{config['datasource']}", f"{config['src_lang']}-{config['tgt_lang']}", split='train')

    # Build tokenizers from the dataset
    src_tokenizer = build_tokenizer(dataset, config['src_lang'])
    tgt_tokenizer = build_tokenizer(dataset, config['tgt_lang'])

    src_lengths = []
    tgt_lengths = []

    print("Tokenizing sentences and calculating lengths...")
    for item in tqdm(dataset):
        src_text = item['translation'][config['src_lang']]
        tgt_text = item['translation'][config['tgt_lang']]
        
        src_tokens = src_tokenizer.encode(src_text).ids
        tgt_tokens = tgt_tokenizer.encode(tgt_text).ids

        src_lengths.append(len(src_tokens))
        tgt_lengths.append(len(tgt_tokens))

    print("\n--- Analysis Results ---")
    all_lengths = src_lengths + tgt_lengths
    
    # Calculate statistics
    p90 = np.percentile(all_lengths, 90)
    p95 = np.percentile(all_lengths, 95)
    p99 = np.percentile(all_lengths, 99)
    max_len = np.max(all_lengths)
    
    print(f"90th Percentile Length: {p90:.0f} tokens")
    print(f"95th Percentile Length: {p95:.0f} tokens")
    print(f"99th Percentile Length: {p99:.0f} tokens")
    print(f"Maximum Sentence Length: {max_len:.0f} tokens")

    # Plot the distribution
    plt.figure(figsize=(12, 6))
    plt.hist(all_lengths, bins=100, range=(0, p99 + 50), color='skyblue', edgecolor='black')
    plt.axvline(p90, color='orange', linestyle='--', label=f'90th Percentile ({p90:.0f})')
    plt.axvline(p95, color='red', linestyle='--', label=f'95th Percentile ({p95:.0f})')
    plt.title('Distribution of Tokenized Sentence Lengths')
    plt.xlabel('Number of Tokens')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.5)
    plt.show()

if __name__ == '__main__':
    analyze_lengths()