class Tokenizer:
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.word_to_id = {"<PAD>": 0, "<UNK>": 1}
        self.id_to_word = {0: "<PAD>", 1: "<UNK>"}
        self.pad_token_id = 0
        self.unk_token_id = 1

    def build_vocab(self, texts):

        word_freq = {}
        for text in texts:
            words = text.lower().split()
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1

        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        for i, (word, _) in enumerate(sorted_words[:self.vocab_size-2]):
            self.word_to_id[word] = i+2
            self.id_to_word[i+2] = word

    def encode(self, text, max_len=None):
        words = text.lower().split()
        token_ids =[]
        for word in words:
            token_ids.append(self.word_to_id.get(word, self.unk_token_id))
        if max_len:
            if len(token_ids) > max_len:
                token_ids = token_ids[:max_len]
            else:
                token_ids.extend([self.pad_token_id] * (max_len - len(token_ids)))
        return token_ids
    def decode(self, token_ids):
        words = [self.id_to_word.get(token_id, "<UNK>") for token_id in token_ids]
        # 移除填充token
        words = [word for word in words if word != "<PAD>"]
        return " ".join(words)

