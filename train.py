# -*- coding: utf-8 -*-
"""
LLM extraction of Cause / Activity / Equipment / Missing Control for the 150 test
records, using an open-weight Qwen model run locally on a Colab GPU (4-bit).

Results saved to predictions_llm_test.csv.
"""

# --- Standard Library Imports ------------------------------------------------
import json
import os
import re

# --- Third-Party Imports -----------------------------------------------------
import pandas as pd
import torch
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False


# --- Configuration & Constants -----------------------------------------------

# Change only this line to switch model (e.g. "Qwen/Qwen3-8B").
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
INPUT_FILE = "test_records_unlabelled.csv"
OUTPUT_FILE = "predictions_llm_test.csv"

SYSTEM_PROMPT = """
You are an expert occupational safety incident analyst.

Your task is to extract four fields from OSHA construction accident narratives.

Follow these exact taxonomies.

1. Cause:
- Fall from height
- Struck-by
- Caught-in/between
- Electrocution
- Slip/trip
- Fire/explosion
- Other
- Unknown

2. Activity:
- Roofing
- Excavation
- Lifting
- Drilling
- Welding
- Material handling
- Concrete/formwork
- Demolition
- Other
- Unknown

3. Equipment:
- Crane
- Ladder
- Scaffold
- Drill
- Power press
- Power tools
- Vehicle
- Excavator
- Other
- None stated

Equipment may contain multiple labels.
Return it as a JSON array.

4. Missing Control:
- Fall protection
- Machine guarding
- Load securing
- Electrical isolation
- Barricading
- PPE
- Other
- Not stated

IMPORTANT ANNOTATION RULES:

- Use only information explicitly supported by the accident narrative.
- Do not invent missing information.
- Unknown means the information cannot reasonably be determined.
- Other means the event or activity is identifiable but does not fit the listed categories.
- Do not assume a control was missing merely because an accident happened.
- Use Not stated when the narrative does not explicitly identify a missing or failed control.
- Live electrical equipment alone does not prove that electrical isolation was missing.
- Evidence must be an exact short phrase copied from the narrative.
- Confidence must be High, Medium, or Low.

Return ONLY valid JSON in this format:

{
  "Cause": "Fall from height",
  "Activity": "Roofing",
  "Equipment": ["Ladder"],
  "Missing Control": "Fall protection",
  "Evidence": "fell approximately 20 feet from the roof",
  "Confidence": "High"
}
"""

FALLBACK = {
    "Cause": "Unknown",
    "Activity": "Unknown",
    "Equipment": [],
    "Missing Control": "Not stated",
    "Evidence": "",
    "Confidence": "Low",
}


# --- Helper Functions --------------------------------------------------------

def load_model(model_name: str):
    """Load tokenizer and 4-bit quantized causal LM."""
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
    )
    model.eval()
    print("Model loaded:", model_name)
    return tokenizer, model


def predict_incident(text: str, tokenizer, model, model_name: str) -> dict:
    """Run LLM inference on a single accident narrative and parse JSON output."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Analyze this accident narrative:\n\n{text}"},
    ]

    template_args = {"tokenize": False, "add_generation_prompt": True}
    if "Qwen3" in model_name:
        # Qwen3 would otherwise emit a <think> block before the JSON.
        template_args["enable_thinking"] = False

    prompt = tokenizer.apply_chat_template(messages, **template_args)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    try:
        match = re.search(r"\{.*\}", response, re.DOTALL)
        if not match:
            raise ValueError("JSON not found")
        return json.loads(match.group())
    except Exception as e:
        print("Parsing error:", e)
        print("Model response:", response)
        return dict(FALLBACK)


# --- Main Execution ----------------------------------------------------------

def main():
    print("GPU available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Device:", torch.cuda.get_device_name(0))

    if IN_COLAB and not os.path.exists(INPUT_FILE):
        files.upload()  # select test_records_unlabelled.csv

    df = pd.read_csv(INPUT_FILE)
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())

    tokenizer, model = load_model(MODEL_NAME)

    # Resume from a previous run of THIS model. Delete OUTPUT_FILE first if it
    # came from a different model, otherwise those records will be skipped.
    if os.path.exists(OUTPUT_FILE):
        results = pd.read_csv(OUTPUT_FILE).to_dict("records")
        done_ids = {str(r["summary_nr"]) for r in results}
        print(f"Resuming: {len(results)} records already done.")
    else:
        results = []
        done_ids = set()

    for _, row in tqdm(df.iterrows(), total=len(df)):
        if str(row["summary_nr"]) in done_ids:
            continue

        prediction = predict_incident(
            str(row["Abstract Text"]), tokenizer, model, MODEL_NAME
        )

        equipment = prediction.get("Equipment", [])
        if isinstance(equipment, list):
            equipment = "; ".join(str(x) for x in equipment)

        results.append({
            "summary_nr": row["summary_nr"],
            "Cause": prediction.get("Cause", "Unknown"),
            "Activity": prediction.get("Activity", "Unknown"),
            "Equipment": equipment,
            "Missing Control": prediction.get("Missing Control", "Not stated"),
            "Evidence": prediction.get("Evidence", ""),
            "Confidence": prediction.get("Confidence", "Low"),
        })

        # Save after every record so a disconnect loses nothing.
        pd.DataFrame(results).to_csv(OUTPUT_FILE, index=False)

    out = pd.DataFrame(results)
    unparsed_count = int(
        ((out["Cause"] == "Unknown") & (out["Evidence"].fillna("") == "")).sum()
    )
    print("Done:", len(out), "records")
    print("Unparsed (fallback) rows:", unparsed_count)

    if IN_COLAB:
        files.download(OUTPUT_FILE)


if __name__ == "__main__":
    main()