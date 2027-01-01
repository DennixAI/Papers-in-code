"""TinyStories as one long token stream: each story ends with an end-of-text token, and the
stream is cut into fixed-length chunks, so no compute is spent on padding."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

EOS_TOKEN_ID = 50256  # GPT-2 <|endoftext|>


def prepare_tinystories(data_dir, num_proc=None):
    """Tokenize TinyStories once into train.bin and val.bin (uint16). Safe to call again."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.model_max_length = 10**9  # stories are tokenized whole, never truncated

    def encode(batch):
        texts = [text.strip() for text in batch["text"]]
        ids = tokenizer([text for text in texts if text])["input_ids"]
        return {"ids": [row + [EOS_TOKEN_ID] for row in ids], "length": [len(row) + 1 for row in ids]}

    for split, filename in (("train", "train.bin"), ("validation", "val.bin")):
        out_path = data_dir / filename
        info_path = data_dir / f"{filename}.json"
        if out_path.exists() and info_path.exists():
            print(f"Using existing {out_path}: {json.loads(info_path.read_text())}", flush=True)
            continue
        dataset = load_dataset("roneneldan/TinyStories", split=split)
        tokenized = dataset.map(encode, batched=True, remove_columns=dataset.column_names,
                                num_proc=num_proc, desc=f"Tokenizing {split}")
        total = int(np.sum(tokenized["length"], dtype=np.int64))
        tokens = np.memmap(out_path, dtype=np.uint16, mode="w+", shape=(total,))
        position = 0
        shards = 64
        for shard_index in range(shards):
            shard = tokenized.shard(shards, shard_index, contiguous=True).with_format("numpy")
            if len(shard) == 0:
                continue
            values = np.concatenate(shard["ids"])
            tokens[position:position + len(values)] = values
            position += len(values)
        tokens.flush()
        if position != total:
            raise RuntimeError(f"wrote {position} tokens, expected {total}")
        info = {"split": split, "stories": len(tokenized), "tokens": total}
        info_path.write_text(json.dumps(info))
        print(f"Wrote {out_path}: {info}", flush=True)


class PackedTokens:
    """Fixed-length chunks of a token file; chunk i holds inputs and next-token targets."""

    def __init__(self, path, seq_len):
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.num_chunks = (len(self.tokens) - 1) // seq_len

    def batch(self, chunk_ids):
        rows = [torch.from_numpy(self.tokens[i * self.seq_len:i * self.seq_len + self.seq_len + 1].astype(np.int64))
                for i in chunk_ids]
        stacked = torch.stack(rows)
        return stacked[:, :-1], stacked[:, 1:]


class ShuffledOrder:
    """Maps a global sequence number to a chunk: a fresh seeded permutation for each pass over the
    data. The order depends only on the seed, so a resumed run continues exactly where it stopped."""

    def __init__(self, num_chunks, seed):
        self.num_chunks = num_chunks
        self.seed = seed

    @lru_cache(maxsize=2)
    def _permutation(self, epoch):
        return np.random.default_rng(self.seed + epoch).permutation(self.num_chunks)

    def __getitem__(self, sequence_number):
        epoch, position = divmod(int(sequence_number), self.num_chunks)
        return int(self._permutation(epoch)[position])
