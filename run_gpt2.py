#!/usr/bin/env python3
"""
Simple GPT-2 runner that downloads the model and generates text.
"""

from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch


def main():
    print("Loading GPT-2 model...")
    print("This will download the model on first run (~500MB)")

    # Load pre-trained model and tokenizer
    model_name = "gpt2"  # Options: gpt2, gpt2-medium, gpt2-large, gpt2-xl
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)

    # Set device
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    model = model.to(device)

    print("\n" + "="*50)
    print("GPT-2 is ready!")
    print("="*50 + "\n")

    # Interactive loop
    while True:
        prompt = input("\nEnter a prompt (or 'quit' to exit): ")

        if prompt.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not prompt.strip():
            continue

        # Encode input
        input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)

        # Generate text
        print("\nGenerating...")
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_length=150,
                num_return_sequences=1,
                no_repeat_ngram_size=2,
                temperature=0.8,
                top_k=50,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )

        # Decode and print
        generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
        print("\n" + "-"*50)
        print(generated_text)
        print("-"*50)


if __name__ == "__main__":
    main()
