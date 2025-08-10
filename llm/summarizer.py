"""
# summarizer.py

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# Load model once
tokenizer = AutoTokenizer.from_pretrained("Falconsai/medical_summarization")
model = AutoModelForSeq2SeqLM.from_pretrained("Falconsai/medical_summarization")
summarizer = pipeline("text2text-generation", model=model, tokenizer=tokenizer)


# Load model directly
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
summarizer = pipeline("text2text-generation", model=model, tokenizer=tokenizer)

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

summarizer = pipeline("text2text-generation", model="google/flan-t5-large")

def get_medical_summary(prompt_text: str):
    result = summarizer(
        prompt_text,
        max_length=512,
        min_length=150,
        do_sample=True,                # Enable sampling for more varied output
        temperature=0.7,               # Introduce controlled randomness
        top_k=50,                      # Use top-k sampling to restrict to best tokens
        top_p=0.95,                    # Nucleus sampling
        repetition_penalty=1.5         # Penalize repeated phrases
    )
    return result[0]['generated_text']
"""
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Load BioGPT model
model_id = "microsoft/biogpt-large"  # or "microsoft/biogpt-large" for better results

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

# Create pipeline for text generation
summarizer = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device=0  # 0 = first CUDA GPU; -1 = CPU (default)
)

def get_medical_summary(prompt_text: str):
    result = summarizer(
        prompt_text,
        max_new_tokens=200,           # since causal LM, use max_new_tokens instead of max_length
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        repetition_penalty=1.5
    )
    return result[0]['generated_text']