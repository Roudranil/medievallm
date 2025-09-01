import datetime
import json
import logging
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import regex as re
from tqdm import tqdm
from unidecode import unidecode


class MedievalLMTokenizer:
    """
    Minimal refactor of the provided BPE training snippet into a class.
    Preserves the original algorithm/logic exactly while exposing configuration.

    Usage:
        trainer = MedievalLMTokenizer(text)
        vocab, vocab_to_str, merged_pairs = trainer.train()
    """

    def __init__(
        self,
        min_merge_threshold: int = 400,
        max_token_threshold: int = 512,
        splitting_pattern: Optional[re.Pattern] = None,
        special_tokens: Optional[List[str]] = None,
        text: str = None,
        base_path: str = None,
        verbose: int = 1,
        logger: logging.Logger = None,
    ):
        """
        Parameters mirror the original snippet, defaults set to your example.
        - text: input text to train BPE on
        - min_merge_threshold: minimum pair frequency to continue merging
        - max_token_threshold: target vocab size (stop when vocab reaches this)
        - splitting_pattern: compiled regex pattern to split text into subwords
        - special_tokens: optional list of special tokens to append at the end
        - base_path: optional path to load the tokenizer from
        - verbose: if True prints the same status lines as the original snippet
        """
        self.min_merge_threshold = min_merge_threshold
        self.max_token_threshold = max_token_threshold
        self.verbose = verbose
        self.base_path = base_path
        if verbose:
            if logger:
                self.print_func = logger.info
            else:
                self.print_func = print

        # Default splitting pattern is exactly as in the snippet
        if splitting_pattern is None:
            # NOTE: kept exactly the same raw pattern string as provided
            self.splitting_pattern = re.compile(
                r"""'[a-zA-Z]+| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)"""
            )
        else:
            self.splitting_pattern = splitting_pattern

        if special_tokens is None:
            self.unk_token = "<UNK>"  # Unknown token
            self.pad_token = "<PAD>"  # Padding token
            self.bos_token = "<BOS>"  # Beginning of sequence
            self.eos_token = "<EOS>"  # End of sequence
            self.modern_token = "<USER>"  # Modern English input
            self.shakespeare_token = "<SHAKESPEARE>"  # Shakespearean output
            self.speaker_start_token = "<SPEAKER>"  # Character speaking
            self.speaker_end_token = "</SPEAKER>"  # Character speaking
            self.dialog_start_token = "<DIALOG>"  # Stage directions
            self.dialog_end_token = "</DIALOG>"  # Stage directions

            self.special_tokens = [
                self.unk_token,
                self.pad_token,
                self.bos_token,
                self.eos_token,
                self.modern_token,
                self.shakespeare_token,
                self.speaker_start_token,
                self.speaker_end_token,
                self.dialog_start_token,
                self.dialog_end_token,
            ]
        else:
            self.special_tokens = special_tokens

        # Internal state that training will populate
        self.vocab: List[int] = []
        self.vocab_to_str: Dict[int, str] = {}
        self.merged_pairs: Dict[Tuple[int, int], int] = {}

        if text is not None:
            _ = self.train(text, base_path=self.base_path)
        if base_path is not None:
            _ = self.load(base_path=self.base_path)

    def _merge(
        self,
        subwords_tokens: List[List[int]],
        most_frequent_pair: Tuple[int, int],
        new_token: int,
        pair_counts: Optional[Dict[Tuple[int, int], int]] = None,
    ) -> Tuple[List[List[int]], Dict[Tuple[int, int], int]]:
        """
        Merge occurrences of `most_frequent_pair` in subwords_tokens into `new_token`.

        If pair_counts is not provided, a defaultdict(int) is created and initialized
        with counts of all adjacent pairs in `subwords_tokens`.

        The function updates pair_counts in-place to reflect the removals/additions
        of adjacent pairs caused by each merge and returns (merged_subwords_tokens, pair_counts).

        Args:
            subwords_tokens: list of tokenized subword sequences (lists of ints)
            most_frequent_pair: the pair (a, b) to merge
            new_token: integer id to use for the merged token
            pair_counts: optional dict mapping (token_i, token_j) -> count

        Returns:
            (merged_subwords_tokens, pair_counts)
        """
        if pair_counts is None:
            pair_counts = defaultdict(int)
        a, b = most_frequent_pair
        merged_subwords_tokens: List[List[int]] = []
        for subsequence in subwords_tokens:
            # short-circuit for very short sequences
            if len(subsequence) < 2:
                # copy to avoid mutating input lists
                merged_subwords_tokens.append(list(subsequence))
                continue

            merged_subsequence: List[int] = []
            i = 0
            L = len(subsequence)

            while i < L:
                # If we can merge at this position
                if (i <= L - 2) and ((subsequence[i], subsequence[i + 1]) == (a, b)):
                    # neighbors in the original subsequence (before this merge)
                    prev_token = merged_subsequence[-1] if i - 1 >= 0 else None
                    next_token = subsequence[i + 2] if i + 2 < L else None

                    # decrement counts for pairs that will disappear:
                    # (prev, a), (a, b), (b, next)
                    if prev_token is not None:
                        pair_counts[(prev_token, subsequence[i])] -= 1
                    pair_counts[(subsequence[i], subsequence[i + 1])] -= 1
                    if next_token is not None:
                        pair_counts[(subsequence[i + 1], next_token)] -= 1

                    # increment counts for newly created pairs: (prev, new_token), (new_token, next)
                    if prev_token is not None:
                        pair_counts[(prev_token, new_token)] += 1
                    if next_token is not None:
                        pair_counts[(new_token, next_token)] += 1

                    # append the merged token
                    merged_subsequence.append(new_token)
                    i += 2  # skip the merged pair
                else:
                    # no merge here; append the current token
                    # but we should be careful to keep counts consistent:
                    # when we move past a single token not merged, nothing changes to pair counts
                    merged_subsequence.append(subsequence[i])
                    i += 1

            merged_subwords_tokens.append(merged_subsequence)

        return merged_subwords_tokens, pair_counts

    def _token_id_mapping(self):
        self.id_to_token = self.vocab_to_str
        self.token_to_id = {v: k for k, v in self.id_to_token.items()}

    def _split_data(self, text):
        subwords = re.findall(self.splitting_pattern, text)
        subwords_tokens = [list(word.encode("utf-8")) for word in subwords]
        if self.verbose >= 2:
            self.print_func(f"After splitting:")
            self.print_func(f"{len(subwords_tokens) = }")
            for i in range(min(len(subwords), 5)):
                self.print_func(f"{subwords[i]} -> {subwords_tokens[i]}")
        return subwords_tokens

    def train(self, text: str, base_path: str = "."):
        """
        Run the BPE training loop and return (vocab, vocab_to_str, merged_pairs)
        Preserves printing and logic of the original snippet.
        """
        # split the text into subwords
        subwords_tokens = self._split_data(text)

        # get the tokens and the vocab
        all_tokens = [token for subword in subwords_tokens for token in subword]
        self.vocab = list(range(256))
        self.vocab_to_str = {v: chr(v) for i, v in enumerate(self.vocab)}

        merged_pairs = {}

        if self.verbose:
            all_tokens = [token for subword in subwords_tokens for token in subword]
            self.print_func(f"Initial vocab stats:")
            self.print_func(f"  Unique bytes in text: {len(self.vocab)}")
            self.print_func(f"  Total tokens: {len(all_tokens)}")
            self.print_func(f"  Subwords: {len(subwords_tokens)}")
            self.print_func(f"  Target vocab size: {self.max_token_threshold}")
            self.print_func(f"  Min merge threshold: {self.min_merge_threshold}")
            self.print_func("Starting BPE merging...")
            self.print_func("Pair\t\t\tFreq\tNew Token\tToken String\t\tVocab Size")
            self.print_func("-" * 80)

        next_token = max(self.vocab) + 1 if self.vocab else 0
        self.verbose and self.print_func(f"{next_token = }")
        pair_counts = Counter()
        for tokens in subwords_tokens:
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                pair_counts[pair] += 1
        while len(self.vocab) < self.max_token_threshold:
            if not pair_counts:
                break
            most_frequent_pair, actual_count = pair_counts.most_common(1)[0]
            if actual_count <= self.min_merge_threshold:
                break
            subwords_tokens, pair_counts = self._merge(
                subwords_tokens, most_frequent_pair, next_token, pair_counts
            )
            new_token_string = (
                self.vocab_to_str[most_frequent_pair[0]]
                + self.vocab_to_str[most_frequent_pair[1]]
            )
            self.vocab.append(next_token)
            self.vocab_to_str[next_token] = new_token_string
            merged_pairs[most_frequent_pair] = next_token
            if self.verbose:
                self.print_func(
                    f"{most_frequent_pair}\t\t{actual_count}\t{next_token}\t\t'{new_token_string}'\t\t\t{len(self.vocab)}"
                )
            next_token += 1
        special_token_to_str = {
            i + max(self.vocab) + 1: v for i, v in enumerate(self.special_tokens)
        }
        self.vocab_to_str.update(special_token_to_str)
        self.vocab.extend(list(special_token_to_str.keys()))

        if self.verbose:
            self.print_func("-" * 80)
            self.print_func(
                f"BPE training completed. Final vocab size: {len(self.vocab)}"
            )

        # Persist state back to object
        self.merged_pairs = merged_pairs

        if self.base_path is not None:
            self.save(self.base_path, self.vocab, self.vocab_to_str, self.merged_pairs)

        return self.vocab, self.vocab_to_str, merged_pairs

    def _get_byte_encoder(self):
        """GPT-2 style byte-to-unicode mapping for safely representing bytes as strings"""
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(2**8):
            if b not in bs:
                bs.append(b)
                cs.append(2**8 + n)
                n += 1
        cs = [chr(n) for n in cs]
        return dict(zip(bs, cs))

    def _get_byte_decoder(self):
        byte_encoder = self._get_byte_encoder()
        return {v: k for k, v in byte_encoder.items()}

    def save(
        self,
        base_path: str,
        vocab: list | set = None,
        vocab_to_str: dict = None,
        merged_pairs: dict | list = None,
        version: str = None,
    ):
        if vocab is None:
            vocab = self.vocab
        if vocab_to_str is None:
            vocab_to_str = self.vocab_to_str
        if merged_pairs is None:
            merged_pairs = self.merged_pairs
        if version is None:
            version = datetime.datetime.now().strftime("%Y%m%d")

        if self.verbose:
            self.print_func(f"[save] Starting save() -> base_path: {base_path}")
            self.print_func(
                f"[save] Vocab entries: {len(vocab)}; Merged pairs: {len(merged_pairs)}"
            )

        byte_encoder = self._get_byte_encoder()

        if self.verbose:
            self.print_func("[save] Converting vocab_to_str using byte encoder...")

        # Convert vocab_to_str using byte encoding
        encoded_vocab_to_str = {}
        for idx, (token_id, token_str) in enumerate(vocab_to_str.items()):
            # Convert string to bytes then to encoded representation
            token_bytes = token_str.encode("utf-8")
            encoded_str = "".join([byte_encoder[b] for b in token_bytes])
            encoded_vocab_to_str[token_id] = encoded_str

            # Print a few examples as progress (first 5) and then occasional progress
            if self.verbose:
                if idx < 5:
                    self.print_func(
                        f"[save] Encoded example {idx + 1}: token_id={token_id} -> {encoded_str!r}"
                    )
                elif (idx + 1) % 1000 == 0:
                    self.print_func(f"[save] Encoded {idx + 1} vocab entries...")

        if self.verbose:
            self.print_func(
                f"[save] Finished encoding {len(encoded_vocab_to_str)} vocab entries."
            )

        # Save vocab.json (encoded_string -> token_id)
        encoder = {encoded_vocab_to_str[token_id]: token_id for token_id in vocab}
        vocab_path = f"{base_path}_vocab.json"
        if self.verbose:
            self.print_func(
                f"[save] Writing vocab to {vocab_path} (encoded_string -> token_id)..."
            )
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(encoder, f, ensure_ascii=False, indent=2)
        if self.verbose:
            self.print_func(
                f"[save] Wrote vocab to {vocab_path} (entries: {len(encoder)})."
            )

        # Save merges.txt using encoded strings
        merges_path = f"{base_path}_merges.txt"
        if self.verbose:
            self.print_func(
                f"[save] Writing merges to {merges_path} (human-readable encoded pairs)..."
            )
        with open(merges_path, "w", encoding="utf-8") as f:
            f.write(f"#version: {version}\n")
            for i, (pair, token_id) in enumerate(merged_pairs.items()):
                token1_encoded = encoded_vocab_to_str[pair[0]]
                token2_encoded = encoded_vocab_to_str[pair[1]]
                f.write(f"{token1_encoded} {token2_encoded}\n")

                # small progress prints for merges
                if self.verbose and i < 5:
                    self.print_func(
                        f"[save] Merge example {i + 1}: {token1_encoded} + {token2_encoded} -> token_id={token_id}"
                    )

        if self.verbose:
            self.print_func(
                f"[save] Wrote merges to {merges_path} (entries: {len(merged_pairs)})."
            )
            self.print_func("[save] Completed save().")

    def load(self, base_path: str):
        if self.verbose:
            self.print_func(f"[load] Starting load() -> base_path: {base_path}")

        byte_decoder = self._get_byte_decoder()

        # Load vocab.json
        vocab_path = f"{base_path}_vocab.json"
        if self.verbose:
            self.print_func(f"[load] Reading vocab file: {vocab_path}")
        with open(vocab_path, "r", encoding="utf-8") as f:
            encoder = json.load(f)
        if self.verbose:
            self.print_func(f"[load] Loaded encoder with {len(encoder)} entries.")

        # Decode back to original strings
        vocab_to_str = {}
        for idx, (encoded_str, token_id) in enumerate(encoder.items()):
            # Decode from encoded representation back to original string
            decoded_bytes = bytes([byte_decoder[c] for c in encoded_str])
            original_str = decoded_bytes.decode("utf-8")
            vocab_to_str[token_id] = original_str

            if self.verbose:
                if idx < 5:
                    self.print_func(
                        f"[load] Decoded example {idx+1}: token_id={token_id} -> {original_str!r}"
                    )
                elif (idx + 1) % 1000 == 0:
                    self.print_func(f"[load] Decoded {idx+1} vocab entries...")

        vocab = sorted(vocab_to_str.keys())
        if self.verbose:
            self.print_func(f"[load] Finished decoding vocab (size={len(vocab)}).")

        # Load merges.txt
        merges_path = f"{base_path}_merges.txt"
        if self.verbose:
            self.print_func(f"[load] Reading merges file: {merges_path}")
        merged_pairs = {}
        next_token = max(vocab) + 1

        with open(merges_path, "r", encoding="utf-8") as f:
            lines = f.readlines()[1:]  # Skip header
            for i, line in enumerate(lines):
                if line.strip():
                    token1_str, token2_str = line.strip().split(" ", 1)
                    # Find token IDs for the encoded strings
                    token1_id = encoder[token1_str]
                    token2_id = encoder[token2_str]
                    merged_pairs[(token1_id, token2_id)] = encoder[
                        token1_str + token2_str
                    ]
                    next_token += 1

                    if self.verbose and i < 5:
                        self.print_func(
                            f"[load] Merge example {i+1}: {token1_str}+{token2_str} "
                            f"-> token_id={merged_pairs[(token1_id, token2_id)]}"
                        )

        if self.verbose:
            self.print_func(f"[load] Loaded {len(merged_pairs)} merge rules.")
            self.print_func("[load] Completed load().")

        self.vocab = vocab
        self.vocab_to_str = vocab_to_str
        self.merged_pairs = merged_pairs
        self._token_id_mapping()

        return vocab, vocab_to_str, merged_pairs

    def encode(
        self,
        text: str,
        normalise: bool = False,
    ) -> List[int]:
        """
        Encode text to BPE tokens using learned merged pairs.
        Args:
            text: Input string
            merged_pairs: Dict mapping pairs to new tokens
            splitting_pattern: Compiled regex splitting pattern
            vocab_to_str: Dict mapping token id to string representation
        Returns:
            List of int tokens
        """

        # Create reverse mapping for special tokens (only tokens starting with < and ending with >)
        special_token_to_id = {
            token_str: token_id
            for token_id, token_str in self.vocab_to_str.items()
            if token_str in self.special_tokens
        }
        sorted_pairs = self.merged_pairs.items()

        # handle special tokens by making a regex pattern to escape them
        special_patterns = [re.escape(token) for token in special_token_to_id.keys()]
        special_regex = "(" + "|".join(special_patterns) + ")"
        segments = re.split(special_regex, text)
        self.verbose and self.print_func(f"{len(segments) = }")
        all_tokens = []
        for segment in tqdm(segments, position=0):
            if segment in special_token_to_id:
                # This segment is a special token - add its ID directly
                all_tokens.append(special_token_to_id[segment])
            elif segment:  # Non-empty regular text segment
                subwords_tokens = self._split_data(segment)
                for pair, new_token in tqdm(sorted_pairs, position=1, leave=False):
                    subwords_tokens, _ = self._merge(subwords_tokens, pair, new_token)
                segment_tokens = [
                    token for subword in subwords_tokens for token in subword
                ]
                all_tokens.extend(segment_tokens)
        return all_tokens

    def decode(self, tokens: List[int]) -> str:
        """
        Decode list of BPE tokens back to string
        Args:
            tokens: List of token ids
            vocab_to_str: Dict mapping token id to string
        Returns:
            Decoded string
        """
        # Map each token to its string representation and concatenate
        return "".join(self.vocab_to_str[token] for token in tokens)

    def tokenize(
        self, texts: list[str], padding_direction: str = "left", max_length: int = 128
    ):
        # since we dont have the vocab number for the special tokens
        # this is a hacky way to get that
        # then we can use it in token_to_id
        special_token_to_id = {
            token_str: token_id
            for token_id, token_str in self.vocab_to_str.items()
            if token_str.startswith("<") and token_str.endswith(">")
        }
        pad_id = self.token_to_id[special_token_to_id[self.pad_token]]
        encoded = [self.encode(t)[:max_length] for t in texts]
        # pre allocate numpy arrays
        batch_size = len(encoded)
        input_ids = np.full((batch_size, max_length), pad_id, dtype=np.int32)
        attention_mask = np.zeros((batch_size, max_length), dtype=np.int32)
        # fill in the input_ids and attention_mask
        for i, seq in enumerate(encoded):
            length = len(seq)
            if padding_direction == "right":
                input_ids[i, :length] = seq
                attention_mask[i, :length] = 1
            elif padding_direction == "left":
                input_ids[i, -length:] = seq
                attention_mask[i, -length:] = 1
            else:
                raise ValueError("padding_direction must be 'left' or 'right'")

        return input_ids, attention_mask
