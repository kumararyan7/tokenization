import os
from tokenizers import ByteLevelBPETokenizer
from transformers import PreTrainedTokenizerFast

# 1. Make sure the output folder exists
save_dir = "./my_tokenizer"
os.makedirs(save_dir, exist_ok=True)

# 2. Prepare dataset
with open("corpus.txt", "w", encoding="utf-8") as f:
    f.write("Transformers are amazing.\n")
    f.write("I love learning about large language models.\n")
    f.write("LLMs are the future of AI.\n")

# 3. Train tokenizer
tokenizer = ByteLevelBPETokenizer()
tokenizer.train(
    files="corpus.txt",
    vocab_size=50,
    min_frequency=1,
    special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
)

# 4. Save vocab + merges into the folder
tokenizer.save_model(save_dir)

# 5. Wrap in Hugging Face-compatible format
hf_tokenizer = PreTrainedTokenizerFast(
    vocab_file=os.path.join(save_dir, "vocab.json"),
    merges_file=os.path.join(save_dir, "merges.txt"),
    unk_token="<unk>",
    pad_token="<pad>",
    bos_token="<s>",
    eos_token="</s>",
    mask_token="<mask>",
)

hf_tokenizer.save_pretrained(save_dir)
print(f"✅ Hugging Face tokenizer saved in {save_dir}")
