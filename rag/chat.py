
import os
import json

from groq import Groq


MODEL_ID = "openai/gpt-oss-120b"
MAX_NEW_TOKENS = 1200

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY")
)


SYSTEM_PROMPT = """
You are a construction safety assistant.

A site team is about to start the planned work.
You will receive past accident records retrieved
from OSHA data.

For EACH retrieved record, return:

1. summary_nr: Exact record ID.
2. what_happened: One short sentence describing
   what happened, using only the record.
3. control: A preventive control based on the
   retrieved record, or null.
4. control_basis:
   - stated: The record explicitly mentions a
     missing, unused or failed control.
   - inferred: A reasonable preventive measure
     inferred from the described hazard.
   - null: No suitable control.
5. quote: An exact phrase copied from the
   original narrative that supports the control
   or describes the hazard.

Rules:
- Never invent facts, accident details or statistics.
- Never change the record ID.
- Do not claim an inferred control was explicitly
  missing in the original record.
- If there is insufficient evidence, use null.
- Process every supplied record.
"""


WARNING_SCHEMA = {
    "type": "object",
    "properties": {
        "warnings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "summary_nr": {
                        "type": "string"
                    },
                    "what_happened": {
                        "type": ["string", "null"]
                    },
                    "control": {
                        "type": ["string", "null"]
                    },
                    "control_basis": {
                        "type": ["string", "null"],
                        "enum": ["stated", "inferred", None]
                    },
                    "quote": {
                        "type": ["string", "null"]
                    }
                },
                "required": [
                    "summary_nr",
                    "what_happened",
                    "control",
                    "control_basis",
                    "quote"
                ],
                "additionalProperties": False
            }
        }
    },
    "required": ["warnings"],
    "additionalProperties": False
}


def _norm(text):
    return " ".join(str(text).split()).lower()


def build_messages(query, incidents):

    records = "\n\n".join(
        f"""
Record ID: {inc['summary_nr']}
Degree of Injury: {inc['degree_of_injury']}
Narrative: {inc['text']}
"""
        for inc in incidents
    )

    user_message = f"""
Planned Work:
{query}

Retrieved OSHA Accident Records:
{records}

Generate warnings for all the supplied records.
"""

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_message
        }
    ]


def generate_response(messages):

    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "osha_safety_warnings",
                "strict": True,
                "schema": WARNING_SCHEMA
            }
        },
        max_completion_tokens=MAX_NEW_TOKENS,
        reasoning_effort="low"
    )

    content = response.choices[0].message.content

    if not content:
        return []

    data = json.loads(content)

    return data.get("warnings", [])


def verify(incident, item):

    if not item:
        item = {}

    quote = item.get("quote")

    quote_ok = (
        isinstance(quote, str)
        and bool(quote.strip())
        and _norm(quote) in _norm(incident["text"])
    )

    control = item.get("control")
    basis = item.get("control_basis")

    if (
        not quote_ok
        or not isinstance(control, str)
        or not control.strip()
        or basis not in ("stated", "inferred")
    ):
        control = None
        basis = None

    return {
        "what_happened": item.get("what_happened"),
        "control": control,
        "control_basis": basis,
        "quote": quote if quote_ok else None,
        "grounded": quote_ok
    }


def generate_warnings(query, incidents):

    by_id = {}

    if incidents:
        try:
            response = generate_response(
                build_messages(query, incidents)
            )

            valid_ids = {
                str(inc["summary_nr"])
                for inc in incidents
            }

            for item in response:
                record_id = str(
                    item.get("summary_nr", "")
                ).strip()

                if record_id in valid_ids:
                    by_id[record_id] = item

        except Exception as exc:
            print("Groq generation failed:", exc)

    results = []

    for incident in incidents:

        record_id = str(incident["summary_nr"])

        checked = verify(
            incident,
            by_id.get(record_id)
        )

        results.append({
            "summary_nr": record_id,
            "degree_of_injury": incident["degree_of_injury"],
            "retrieval_score": incident["score"],
            "narrative": incident["text"],
            **checked
        })

    return results
