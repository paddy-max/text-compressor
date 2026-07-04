from dotenv import load_dotenv
load_dotenv()

from google import genai
from google.genai import types
from pydantic import BaseModel


class _Verdict(BaseModel):
    score: int  # 1-5
    explanation: str


def _extract_text(obj) -> str:
    if not obj:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        parts = obj.get("parts") or []
        if parts:
            return "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        if "response" in obj:
            return _extract_text(obj["response"])
        if "text" in obj:
            return obj["text"]
    return str(obj)


def evaluate(instance):
    prompt_val = instance.get("prompt")
    prompt_text = _extract_text(prompt_val)
    
    response_val = instance.get("response")
    response_text = _extract_text(response_val)
    
    reference_val = instance.get("reference")
    reference_text = _extract_text(reference_val)

    rubric = (
        "Grade the agent's final response on a 1-5 scale (1 poor, 5 excellent) for text compression quality.\n"
        "Criteria:\n"
        "- Score 5: The response successfully compresses the input text by at least 50%, is clear, coherent, and retains all key facts, main points, and essential details without introducing external info.\n"
        "- Score 4: The response is well-compressed and retains almost all key facts, with minor details omitted or slightly less concise phrasing.\n"
        "- Score 3: The response is moderately compressed, but either omits a significant key fact or is not as concise as it could be.\n"
        "- Score 2: The response fails to compress the text significantly (reduces by less than 30%) or misses several key facts/has inaccuracies.\n"
        "- Score 1: The response fails to compress the text at all, is incoherent, or completely alters the meaning."
    )
    if reference_text:
        rubric += f"\nCompare the response to the Expected Answer (ground truth): '{reference_text}' to verify correctness."

    prompt = (
        f"You are an expert QA evaluator for an enterprise AI text compression assistant. {rubric}\n\n"
        f"Original Prompt: {prompt_text}\n"
        f"Final Compressed Response: {response_text}\n"
    )
    if reference_text:
        prompt += f"Expected Answer (ground truth): {reference_text}\n"
    prompt += f"\nFull Agent Trace: {instance.get('agent_data', '')}\n"

    client = genai.Client()  # AI Studio (GEMINI_API_KEY) or Vertex (ADC)
    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,  # deterministic grading
            response_mime_type="application/json",
            response_schema=_Verdict,  # guaranteed schema-valid JSON
        ),
    )
    verdict = response.parsed
    if verdict is None:  # model returned nothing usable
        return {"score": 0, "explanation": response.text or ""}
    return {"score": max(1, min(5, verdict.score)), "explanation": verdict.explanation}
