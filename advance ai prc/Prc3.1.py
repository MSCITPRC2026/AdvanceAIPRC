
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Load pre-trained GPT-2 model and tokenizer
model_name = "gpt2"

tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

# Set padding token
tokenizer.pad_token = tokenizer.eos_token

# Set model to evaluation mode
model.eval()

def generate_response(prompt, max_new_tokens=50):

    input_ids = tokenizer.encode(prompt, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            num_return_sequences=1,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            temperature=0.7,
            top_k=50
        )

    response = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    return response

# Chatbot interface
print("Chatbot: Hi there! How can I help you?")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    if not user_input.strip():
        print("Chatbot: Please enter something.")
        continue

    response = generate_response(user_input)
    print("Chatbot:", response)
