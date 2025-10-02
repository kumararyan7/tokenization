from transformers import RobertaTokenizerFast, AutoTokenizer

if __name__ == "__main__":
    custom_tokenizer = RobertaTokenizerFast.from_pretrained("./my_tokenizer")
    pretrained_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    text = "LLMs are transforming AI!"

    print("=== Custom Tokenizer ===")
    print("Tokens:", custom_tokenizer.tokenize(text))
    print("IDs:", custom_tokenizer.encode(text))

    print("\n=== Pretrained BERT Tokenizer ===")
    print("Tokens:", pretrained_tokenizer.tokenize(text))
    print("IDs:", pretrained_tokenizer.encode(text))
