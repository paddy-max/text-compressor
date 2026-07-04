import json
import os
import asyncio
from dotenv import load_dotenv

# Load env variables (specifically GEMINI_API_KEY)
load_dotenv()

from google.genai import types
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from app.agent import root_agent
from tests.eval.metrics import evaluate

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

async def main():
    print("="*60)
    print("RUNNING TEXT COMPRESSION AGENT EVALUATIONS")
    print("="*60)

    # 1. Load Dataset
    dataset_path = "tests/eval/datasets/basic-dataset.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
        
    eval_cases = dataset.get("eval_cases", [])
    print(f"Loaded {len(eval_cases)} evaluation cases.")

    session_service = InMemorySessionService()
    runner = Runner(agent=root_agent, session_service=session_service, app_name="text-compressor")

    results = []
    max_attempts = 5

    for idx, case in enumerate(eval_cases):
        case_id = case.get("eval_case_id", "unknown")
        prompt_obj = case.get("prompt")
        prompt_text = _extract_text(prompt_obj)
        reference_obj = case.get("reference")
        reference_text = _extract_text(reference_obj)

        print(f"\nRunning case {idx+1}/{len(eval_cases)}: {case_id}...")
        
        # Prepare message
        message = types.Content(
            role="user", parts=[types.Part.from_text(text=prompt_text)]
        )

        session = session_service.create_session_sync(user_id="eval_user", app_name="text-compressor")

        # Run the agent with rate-limit retry logic
        response_text = ""
        for attempt in range(max_attempts):
            try:
                # Pace requests to avoid rate limits
                if attempt > 0:
                    await asyncio.sleep(5)
                
                events = []
                async for event in runner.run_async(
                    new_message=message,
                    user_id="eval_user",
                    session_id=session.id,
                ):
                    events.append(event)
                
                response_parts = []
                for event in events:
                    if event.content and event.content.parts:
                        for part in event.content.parts:
                            if part.text:
                                response_parts.append(part.text)
                
                response_text = "".join(response_parts)
                if response_text:
                    break
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    print(f"   [Rate Limit] Exceeded quota. Waiting 60s before retry (attempt {attempt+1}/{max_attempts})...")
                    await asyncio.sleep(60)
                else:
                    raise e
        else:
            print(f"   [Error] Failed to get response for {case_id} after {max_attempts} attempts.")
            continue

        print(f"-> Agent Response: {response_text[:150]}...")

        # Build instance for evaluation
        instance = {
            "prompt": prompt_text,
            "response": response_text,
            "reference": reference_text,
            "agent_data": {
                "turns": [
                    {
                        "turn_index": 0,
                        "events": [{"author": "agent", "content": {"role": "model", "parts": [{"text": response_text}]}}]
                    }
                ]
            }
        }

        # Grade quality (LLM-as-judge) with retry logic
        print("-> Grading response quality...")
        quality_score = 0
        quality_explanation = "Failed to grade due to rate limits."
        
        for attempt in range(max_attempts):
            try:
                # Pace requests
                await asyncio.sleep(2)
                
                quality_result = evaluate(instance)
                quality_score = quality_result.get("score", 0)
                quality_explanation = quality_result.get("explanation", "")
                break
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    print(f"   [Rate Limit] Exceeded quota during grading. Waiting 60s before retry (attempt {attempt+1}/{max_attempts})...")
                    await asyncio.sleep(60)
                else:
                    raise e
                    
        print(f"   Quality Score: {quality_score}/5 ({quality_explanation[:80]}...)")

        # Grade compression ratio
        original_text = prompt_text
        if "Please compress the following text: " in prompt_text:
            original_text = prompt_text.split("Please compress the following text: ", 1)[1]

        orig_words = len(original_text.split())
        resp_words = len(response_text.split())
        
        ratio = resp_words / orig_words if orig_words > 0 else 0
        if ratio <= 0.4:
            ratio_score = 5
        elif ratio <= 0.5:
            ratio_score = 4
        elif ratio <= 0.6:
            ratio_score = 3
        elif ratio <= 0.8:
            ratio_score = 2
        else:
            ratio_score = 1
            
        print(f"   Compression Ratio: {ratio:.2f} ({resp_words}/{orig_words} words). Score: {ratio_score}/5")

        results.append({
            "case_id": case_id,
            "original_word_count": orig_words,
            "compressed_word_count": resp_words,
            "ratio": ratio,
            "ratio_score": ratio_score,
            "quality_score": quality_score,
            "quality_explanation": quality_explanation
        })
        
        # Pacing between cases
        await asyncio.sleep(5)

    # Summary report
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    
    os.makedirs("artifacts/traces", exist_ok=True)
    with open("artifacts/traces/eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    total_cases = len(results)
    if total_cases > 0:
        avg_quality = sum(r["quality_score"] for r in results) / total_cases
        avg_ratio = sum(r["ratio"] for r in results) / total_cases
        avg_ratio_score = sum(r["ratio_score"] for r in results) / total_cases
    else:
        avg_quality, avg_ratio, avg_ratio_score = 0, 0, 0

    print(f"Total Cases: {total_cases}")
    print(f"Average Quality Score: {avg_quality:.2f}/5")
    print(f"Average Compression Ratio: {avg_ratio:.2f} (Score: {avg_ratio_score:.2f}/5)")
    print("="*60)

    # Output markdown report to console
    print("\n### Markdown Table of Results:")
    markdown_report = [
        "| Case ID | Orig Words | Comp Words | Ratio | Ratio Score | Quality Score | Explanation |",
        "| --- | --- | --- | --- | --- | --- | --- |"
    ]
    for r in results:
        expl = r['quality_explanation'].replace('\n', ' ').strip()
        if len(expl) > 60:
            expl = expl[:57] + "..."
        markdown_report.append(
            f"| {r['case_id']} | {r['original_word_count']} | {r['compressed_word_count']} | {r['ratio']:.2f} | {r['ratio_score']}/5 | {r['quality_score']}/5 | {expl} |"
        )
    print("\n".join(markdown_report))

if __name__ == "__main__":
    asyncio.run(main())
