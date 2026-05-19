"""
Utility functions for StudyGuide AI:
- Audio transcription (OpenAI Whisper)
- Prompt building
- Response parsing
- Markdown formatting
"""

import os


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------

def transcribe_audio(filepath: str) -> str:
    """
    Transcribe an audio file using OpenAI's Whisper model.
    Raises on failure; caller handles exceptions.
    """
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set — cannot transcribe.")

    client = OpenAI(api_key=api_key)

    # Validate file exists and is non-empty
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Audio file not found: {filepath}")
    if os.path.getsize(filepath) == 0:
        raise ValueError("Audio file is empty.")

    with open(filepath, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="text",
        )
    return transcript.strip()


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_prompt(difficulty: str, focus: str) -> str:
    """
    Returns a system-level prompt that instructs the LLM to produce
    a structured study guide tailored to the given difficulty & focus.
    """
    difficulty_guidance = {
        "Undergraduate": (
            "Use clear, accessible language. Define all technical terms. "
            "Assume the reader is encountering the material for the first time."
        ),
        "Graduate": (
            "Use precise disciplinary language. Assume familiarity with core concepts. "
            "Highlight nuance, debates, and open questions."
        ),
        "Advanced": (
            "Write at a research-oriented level. Use field-specific jargon where appropriate. "
            "Emphasize cutting-edge developments, contradictions in the literature, and "
            "methodological considerations."
        ),
    }

    focus_guidance = {
        "Comprehensive": (
            "Produce a thorough study guide covering all major topics, key concepts, "
            "definitions, examples, and relationships between ideas. Include a glossary "
            "and a set of 5–8 practice questions with answers."
        ),
        "Exam Review": (
            "Focus on the most testable material: high-yield concepts, common exam "
            "question patterns, mnemonics, and comparison tables. Include 8–10 practice "
            "questions that resemble typical exam items, with concise answers."
        ),
        "Quick Summary": (
            "Provide a condensed overview: bullet-point key takeaways, a one-paragraph "
            "summary of the whole topic, and 3–5 essential practice questions. Omit "
            "deep explanations — prioritise speed and clarity."
        ),
    }

    diff_text = difficulty_guidance.get(difficulty, difficulty_guidance["Undergraduate"])
    focus_text = focus_guidance.get(focus, focus_guidance["Comprehensive"])

    return (
        "You are an expert tutor creating a study guide from lecture content.\n\n"
        f"**Difficulty level**: {difficulty}\n"
        f"{diff_text}\n\n"
        f"**Focus**: {focus}\n"
        f"{focus_text}\n\n"
        "Format the output in Markdown with clear sections:\n"
        "- `## Key Concepts` — the most important ideas, explained concisely.\n"
        "- `## Detailed Notes` — organized breakdown with examples, diagrams description if helpful.\n"
        "- `## Glossary` — alphabetically sorted terms and definitions.\n"
        "- `## Practice Questions` — questions followed by bullet-point answers.\n"
        "- `## Summary` — one-paragraph high-level recap.\n\n"
        "Do not include any extraneous commentary before or after the guide. "
        "If the provided content is insufficient to create a meaningful guide, "
        "state that politely and suggest the user provide more material."
    )


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def parse_llm_response(raw: str) -> dict:
    """
    Very lightweight parser: expects sections separated by `## ` headers.
    Returns dict like {'Key Concepts': '...', 'Detailed Notes': '...', ...}.
    If parsing fails, returns the raw text under a single 'raw' key.
    """
    lines = raw.split("\n")
    sections: dict[str, list[str]] = {}
    current_heading: str | None = None

    for line in lines:
        if line.startswith("## "):
            heading = line.strip("# ").strip()
            current_heading = heading
            sections.setdefault(heading, [])
        elif current_heading is not None:
            sections[current_heading].append(line)

    if not sections:
        return {"raw": raw}

    result = {}
    for heading, content in sections.items():
        result[heading] = "\n".join(content).strip()

    return {"sections": result, "raw": raw}


# ---------------------------------------------------------------------------
# Markdown formatting
# ---------------------------------------------------------------------------

def format_guide_markdown(parsed: dict, difficulty: str) -> str:
    """
    Convert the parsed dictionary into a nicely formatted Markdown string.
    Falls back to raw text if parsing was minimal.
    """
    if "raw" in parsed and "sections" not in parsed:
        # Couldn't parse sections; return raw with a note
        return parsed["raw"]

    sections = parsed.get("sections", {})
    if not sections:
        return parsed.get("raw", "")

    lines: list[str] = []
    lines.append(f"## Study Guide  — {difficulty} level\n")

    ordered = ["Key Concepts", "Detailed Notes", "Glossary", "Practice Questions", "Summary"]
    for name in ordered:
        content = sections.get(name)
        if content:
            lines.append(f"### {name}\n")
            lines.append(content)
            lines.append("\n---\n")

    # Append any extra sections not in the default order
    for name, content in sections.items():
        if name not in ordered:
            lines.append(f"### {name}\n")
            lines.append(content)
            lines.append("\n---\n")

    return "\n".join(lines).strip()
