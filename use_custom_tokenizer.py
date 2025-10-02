from transformers import RobertaTokenizerFast

if __name__ == "__main__":
    custom_tokenizer = RobertaTokenizerFast.from_pretrained("./my_tokenizer")

    text = "LLMs are transforming AI!"
    tokens = custom_tokenizer.tokenize(text)
    ids = custom_tokenizer.encode(text)

    print("📌 Text:", text)
    print("📌 Tokens:", tokens)
    print("📌 IDs:", ids)
