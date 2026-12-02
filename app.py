import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_ID = "Soho77/technical-ai-assistant-gpt2"


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Technical AI Assistant",
    page_icon="🤖",
    layout="centered"
)


# --------------------------------------------------
# Application title
# --------------------------------------------------

st.title("🤖 Technical AI Assistant")

st.write(
    "Ask a technical or educational question "
    "and get a response from a fine-tuned GPT-2 model."
)


# --------------------------------------------------
# Load model
# --------------------------------------------------

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID
    )

    return tokenizer, model


with st.spinner("Loading AI model..."):

    tokenizer, model = load_model()


# --------------------------------------------------
# User input
# --------------------------------------------------

question = st.text_area(
    "Enter your question:",
    placeholder="Example: What is phishing?",
    height=120
)


# --------------------------------------------------
# Generate response
# --------------------------------------------------

if st.button("Generate Response"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        prompt = f"""### Instruction:
{question}

### Response:
"""

        inputs = tokenizer(
            prompt,
            return_tensors="pt"
        )

        # Move input to the same device as model
        inputs = {
            key: value.to(model.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id
            )

        generated_text = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        if "### Response:" in generated_text:

            response = generated_text.split(
                "### Response:"
            )[-1].strip()

        else:

            response = generated_text

        st.subheader("AI Response")

        st.write(response)