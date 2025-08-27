import datetime
import json
import logging
import string
from collections import Counter
from typing import Dict, List, Optional, Tuple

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
        verbose: bool = True,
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

        # Default special tokens exactly as provided
        if special_tokens is None:
            self.special_tokens = [
                "<|UNK|>",  # Unknown token - for out-of-vocabulary words
                "<|PAD|>",  # Padding token - for batching sequences of different lengths
                "<|BOS|>",  # Beginning of sequence - marks start of text
                "<|EOS|>",  # End of sequence - marks end of text
                # for chat models
                "<|SYSTEM|>",  # System message/instructions
                "<|END_TURN|>",  # End of conversational turn
                # shakespearean dialog spefic
                "<|MODERN|>",  # Modern English input
                "<|SHAKESPEARE|>",  # Shakespearean output
                "<|CHARACTER|>",  # Character speaking
                "<|DIALOG|>",  # Stage directions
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
        self, subwords_tokens: list[list], most_frequent_pair: tuple, new_token: int
    ) -> list[list]:
        """
        Returns: merged_subwords_tokens
        """
        merged_subwords_tokens = []
        for subsequence in subwords_tokens:
            if len(subsequence) >= 2:
                merged_subsequence = []
                i = 0
                while i < len(subsequence):
                    if (i <= (len(subsequence) - 2)) and (
                        (subsequence[i], subsequence[i + 1]) == most_frequent_pair
                    ):
                        merged_subsequence.append(new_token)
                        i += 2
                    else:
                        merged_subsequence.append(subsequence[i])
                        i += 1
            else:
                merged_subsequence = subsequence
            merged_subwords_tokens.append(merged_subsequence)

        return merged_subwords_tokens

    def train(self, text: str, base_path: str = "."):
        """
        Run the BPE training loop and return (vocab, vocab_to_str, merged_pairs)
        Preserves printing and logic of the original snippet.
        """
        # split the text into subwords
        subwords = re.findall(self.splitting_pattern, text)
        subwords_tokens = [list(word.encode("utf-8")) for word in subwords]

        # get the tokens and the vocab
        all_tokens = [token for subword in subwords_tokens for token in subword]
        extra_chars = (
            set(string.punctuation) | set(string.digits) | set(string.ascii_lowercase)
        )
        extra_ids = {ord(c) for c in extra_chars}
        vocab = sorted(set(all_tokens) | extra_ids)
        vocab_to_str = {v: chr(v) for v in vocab}

        merged_pairs = {}

        if self.verbose:
            all_tokens = [token for subword in subwords_tokens for token in subword]
            self.print_func(f"Initial vocab stats:")
            self.print_func(f"  Unique bytes in text: {len(vocab)}")
            self.print_func(f"  Total tokens: {len(all_tokens)}")
            self.print_func(f"  Subwords: {len(subwords_tokens)}")
            self.print_func(f"  Target vocab size: {self.max_token_threshold}")
            self.print_func(f"  Min merge threshold: {self.min_merge_threshold}")
            self.print_func()
            self.print_func("Starting BPE merging...")
            self.print_func("Pair\t\t\tFreq\tNew Token\tToken String\t\tVocab Size")
            self.print_func("-" * 80)

        next_token = max(vocab) + 1 if vocab else 0

        while len(vocab) < self.max_token_threshold:
            pair_counts = Counter()
            for tokens in subwords_tokens:
                for i in range(len(tokens) - 1):
                    pair = (tokens[i], tokens[i + 1])
                    pair_counts[pair] += 1
            if not pair_counts:
                break
            most_frequent_pair, actual_count = pair_counts.most_common(1)[0]
            if actual_count <= self.min_merge_threshold:
                break
            subwords_tokens = self._merge(
                subwords_tokens, most_frequent_pair, next_token
            )
            new_token_string = (
                vocab_to_str[most_frequent_pair[0]]
                + vocab_to_str[most_frequent_pair[1]]
            )
            vocab.append(next_token)
            vocab_to_str[next_token] = new_token_string
            merged_pairs[most_frequent_pair] = next_token
            if self.verbose:
                self.print_func(
                    f"{most_frequent_pair}\t\t{actual_count}\t{next_token}\t\t'{new_token_string}'\t\t\t{len(vocab)}"
                )
            next_token += 1
        special_token_to_str = {
            i + max(vocab) + 1: v for i, v in enumerate(self.special_tokens)
        }
        vocab_to_str.update(special_token_to_str)
        vocab.extend(list(special_token_to_str.keys()))

        if self.verbose:
            self.print_func("-" * 80)
            self.print_func(f"BPE training completed. Final vocab size: {len(vocab)}")

        # Persist state back to object
        self.vocab = vocab
        self.vocab_to_str = vocab_to_str
        self.merged_pairs = merged_pairs

        if self.base_path is not None:
            self.save(self.base_path, self.vocab, self.vocab_to_str, self.merged_pairs)

        return vocab, vocab_to_str, merged_pairs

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

        return vocab, vocab_to_str, merged_pairs

    def _encode_segment(
        self,
        splitting_pattern: str,
        segment: str,
        sorted_pairs: list | dict,
        normalise: bool = True,
    ):
        """smol convience function to encode a contiguous block of text."""
        # normalise the segmen
        if normalise:
            segment = unidecode(segment.lower())

        subwords = re.findall(splitting_pattern, segment)
        subwords_tokens = [list(word.encode("utf-8")) for word in subwords]
        for pair, new_token in tqdm(sorted_pairs, position=1, leave=False):
            subwords_tokens = self._merge(subwords_tokens, pair, new_token)
        segment_tokens = [token for subword in subwords_tokens for token in subword]
        return segment_tokens

    def encode(
        self,
        text: str,
        normalise: bool = True,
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

        # Create reverse mapping for special tokens (only tokens starting with <| and ending with |>)
        special_token_to_id = {
            token_str: token_id
            for token_id, token_str in self.vocab_to_str.items()
            if token_str.startswith("<|") and token_str.endswith("|>")
        }
        sorted_pairs = self.merged_pairs.items()

        # handle special tokens by making a regex pattern to escape them
        special_patterns = [re.escape(token) for token in special_token_to_id.keys()]
        special_regex = "(" + "|".join(special_patterns) + ")"
        segments = re.split(special_regex, text)
        all_tokens = []
        for segment in tqdm(segments, position=0):
            if segment in special_token_to_id:
                # This segment is a special token - add its ID directly
                all_tokens.append(special_token_to_id[segment])
            elif segment:  # Non-empty regular text segment
                all_tokens.extend(
                    self._encode_segment(
                        self.splitting_pattern, segment, sorted_pairs, normalise
                    )
                )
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
