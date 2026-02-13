# GPT-2 Revived

A simple setup to run GPT-2 on your MacBook using the Hugging Face transformers library.

## Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Run

```bash
python run_gpt2.py
```

The model will be downloaded automatically on first run (~500MB).

## Model Sizes

You can modify `model_name` in `run_gpt2.py` to use different sizes:
- `gpt2` - 124M parameters (default)
- `gpt2-medium` - 355M parameters
- `gpt2-large` - 774M parameters
- `gpt2-xl` - 1.5B parameters

## Example Usage

```
Enter a prompt: Once upon a time
```

The model will generate a continuation of your prompt.
