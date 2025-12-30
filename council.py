import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

from dotenv import load_dotenv

from groq import Groq
from google import genai
from huggingface_hub import InferenceClient


load_dotenv()


@dataclass
class CouncilConfig:
    groq_model: str
    gemini_analyst_model: str
    gemini_chair_model: str
    hf_model: str


def get_config() -> CouncilConfig:
    return CouncilConfig(
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        gemini_analyst_model=os.getenv("GEMINI_ANALYST_MODEL", "gemini-2.5-flash"),
        gemini_chair_model=os.getenv("GEMINI_CHAIR_MODEL", "gemini-2.5-pro"),
        hf_model=os.getenv("HF_MODEL", "google/gemma-2-2b-it"),
    )


def _require_env(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise RuntimeError(f"Missing environment variable: {name}")
    return val


# --------------------------
# Provider calls
# --------------------------

def call_groq(prompt: str, model: str) -> str:
    _require_env("GROQ_API_KEY")
    client = Groq()  # reads GROQ_API_KEY from env
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are Council Member A (Speedster). Be fast, direct, correct."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_completion_tokens=1200,
    )
    return resp.choices[0].message.content.strip()


import time
from google import genai

def call_gemini(prompt: str, model: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY).")

    client = genai.Client(api_key=api_key)

    # Fallback chain if quota/model not available
    fallback_models = [model]
    if model == "gemini-2.5-pro":
        fallback_models += ["gemini-2.5-flash", "gemini-1.5-pro", "gemini-1.5-flash"]
    elif model == "gemini-1.5-pro":
        fallback_models += ["gemini-1.5-flash"]

    last_err = None

    for m in fallback_models:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=m, contents=prompt)
                text = getattr(resp, "text", None)
                if not text:
                    return str(resp)
                return text.strip()
            except Exception as e:
                last_err = e
                msg = str(e)

                # Retry on rate limit
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    time.sleep(2 + attempt * 2)
                    continue

                # If model not allowed/quota 0, break to next fallback model
                if "Quota exceeded" in msg or "limit: 0" in msg or "not found" in msg:
                    break

                # Other errors: raise immediately
                raise

    raise RuntimeError(f"Gemini failed after fallbacks. Last error: {last_err}")



def call_huggingface(prompt: str, model: str) -> str:
    token = _require_env("HF_TOKEN")
    client = InferenceClient(model=model, token=token)

    # Use chat for conversational models
    resp = client.chat.completions.create(
        messages=[
            {"role": "system", "content": "You are Council Member C (Open Source Expert)."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=800,
        temperature=0.7,
    )

    return resp.choices[0].message.content.strip()



# --------------------------
# Council workflow
# --------------------------

def stage_1_get_opinions(user_prompt: str, cfg: CouncilConfig) -> Dict[str, str]:
    """
    3 different voices answer independently.
    """
    answers = {}
    answers["A_groq_speedster"] = call_groq(user_prompt, cfg.groq_model)
    answers["B_gemini_analyst"] = call_gemini(
        "You are Council Member B (Analyst). Provide a careful, logical answer.\n\n"
        f"QUESTION:\n{user_prompt}",
        cfg.gemini_analyst_model,
    )
    answers["C_hf_open_source"] = call_huggingface(
        "You are Council Member C (Open Source Expert). Provide a strong alternative approach.\n\n"
        f"QUESTION:\n{user_prompt}",
        cfg.hf_model,
    )
    return answers


def stage_2_peer_review(user_prompt: str, answers: Dict[str, str], cfg: CouncilConfig) -> Dict[str, List[str]]:
    """
    Each answer is critiqued by the OTHER members (anonymously).
    For cost control, we do:
      - Gemini critiques Groq + HF
      - Groq critiques Gemini
      - HF critiques Groq (optional extra)
    You can adjust this later.
    """
    critiques: Dict[str, List[str]] = {k: [] for k in answers.keys()}

    def critique_prompt(candidate_text: str) -> str:
        return (
            "You are doing anonymous peer review.\n"
            "Critique the answer for:\n"
            "1) factual/technical correctness\n"
            "2) missing edge cases\n"
            "3) unclear reasoning\n"
            "4) safer/better implementation suggestions\n\n"
            "Return bullet points, then a short improved version (if needed).\n\n"
            f"ORIGINAL QUESTION:\n{user_prompt}\n\n"
            f"CANDIDATE ANSWER:\n{candidate_text}"
        )

    # Gemini critiques Groq + HF
    critiques["A_groq_speedster"].append(
        call_gemini(critique_prompt(answers["A_groq_speedster"]), cfg.gemini_analyst_model)
    )
    critiques["C_hf_open_source"].append(
        call_gemini(critique_prompt(answers["C_hf_open_source"]), cfg.gemini_analyst_model)
    )

    # Groq critiques Gemini
    critiques["B_gemini_analyst"].append(
        call_groq(critique_prompt(answers["B_gemini_analyst"]), cfg.groq_model)
    )

    # HF critiques Groq (optional extra “voice”)
    critiques["A_groq_speedster"].append(
        call_huggingface(critique_prompt(answers["A_groq_speedster"]), cfg.hf_model)
    )

    return critiques


def stage_3_chairman_synthesis(
    user_prompt: str,
    answers: Dict[str, str],
    critiques: Dict[str, List[str]],
    cfg: CouncilConfig
) -> str:
    """
    Chairman reads everything and returns one best answer.
    """
    pack = []
    pack.append("You are the CHAIRMAN of an LLM Council.")
    pack.append("Goal: produce the single best final answer: correct, complete, actionable.")
    pack.append("Do NOT mention internal council process unless asked.")
    pack.append("")
    pack.append(f"QUESTION:\n{user_prompt}\n")

    for k, ans in answers.items():
        pack.append(f"=== Candidate {k} ===\n{ans}\n")
        for i, crit in enumerate(critiques.get(k, []), start=1):
            pack.append(f"--- Critique {k}.{i} ---\n{crit}\n")

    pack.append(
        "INSTRUCTIONS:\n"
        "- Synthesize the best parts.\n"
        "- Fix any mistakes pointed out in critiques.\n"
        "- If code is required, provide clean, runnable code.\n"
        "- If steps are required, provide numbered steps.\n"
    )

    final_prompt = "\n".join(pack)
    return call_gemini(final_prompt, cfg.gemini_chair_model)


def run_council(user_prompt: str) -> Tuple[Dict[str, str], Dict[str, List[str]], str]:
    cfg = get_config()
    answers = stage_1_get_opinions(user_prompt, cfg)
    critiques = stage_2_peer_review(user_prompt, answers, cfg)
    final = stage_3_chairman_synthesis(user_prompt, answers, critiques, cfg)
    return answers, critiques, final
