
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Load pre-trained model and tokenizer
model_name = "gpt2"

model = GPT2LMHeadModel.from_pretrained(model_name)
tokenizer = GPT2Tokenizer.from_pretrained(model_name)

# Encode the input text
input_text = "Once upon a time"

input_ids = tokenizer.encode(
    input_text,
    return_tensors="pt"
)

# Generate text
output = model.generate(
    input_ids,
    max_length=100,
    num_return_sequences=1,
    do_sample=True,
    temperature=0.7,
    pad_token_id=tokenizer.eos_token_id
)

# Decode generated text
generated_text = tokenizer.decode(
    output[0],
    skip_special_tokens=True
)

# Display output
print("Input Text:", input_text)
print("\nGenerated Text:")
print(generated_text)
