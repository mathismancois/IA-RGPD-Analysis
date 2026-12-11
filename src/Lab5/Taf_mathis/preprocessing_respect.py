from transformers import AutoTokenizer

checkpoint = "FacebookAI/roberta-base"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

print("Vocabulary size :", tokenizer.vocab_size)
print("Max sequence length :", tokenizer.model_max_length)

# Test sur un paragraphe type de politique de confidentialité
sample_paragraph = "We may share your personal information with third-party vendors who perform services on our behalf."
inputs = tokenizer(sample_paragraph, padding=True, truncation=True, max_length=128, return_tensors="pt")

print("Tokenized input shape:", inputs["input_ids"].shape)