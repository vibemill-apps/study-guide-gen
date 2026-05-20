import os
import tempfile
from pathlib import Path

import gradio as gr

from openai import OpenAI

from utils import transcribe_audio, build_prompt, parse_llm_response, format_guide_markdown

# ---------------------------------------------------------------------------
# Core inference function (BYOK — reads key at call time, not import time)
# ---------------------------------------------------------------------------

def generate_guide(input_text: str, input_file: str | None, difficulty: str, focus: str) -> str:
    """
    Accept either raw text notes or a path to an uploaded audio file.
    Returns a markdown-formatted study guide (or an error string).
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            "⚠️ **OpenAI API key not set.**  \n"
            "Please set the `OPENAI_API_KEY` secret in this Space's settings "
            "to enable study guide generation."
        )

    # --- 1. Gather source material ---
    source_text = ""
    if input_file is not None and input_file.strip():
        try:
            source_text = transcribe_audio(input_file)
        except Exception as e:
            return f"❌ Audio transcription failed: {e}"
    elif input_text and input_text.strip():
        source_text = input_text.strip()
    else:
        return "Please provide either lecture notes **or** an audio recording."

    if not source_text:
        return "No content could be extracted. Try pasting longer notes or a clearer recording."

    # --- 2. Build prompt with user preferences ---
    system_msg = build_prompt(difficulty, focus)

    # --- 3. Call LLM ---
    try:
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": source_text},
            ],
            temperature=0.5,
            max_tokens=4096,
        )
        raw = resp.choices[0].message.content
    except Exception as e:
        return f"❌ LLM call failed: {e}"

    # --- 4. Parse & format ---
    try:
        parsed = parse_llm_response(raw)
        return format_guide_markdown(parsed, difficulty)
    except Exception as e:
        # fallback: return raw markdown-ish output
        return raw or "⚠️ The model returned an empty response."


# ---------------------------------------------------------------------------
# Example inputs – sourced from lecture-like content (see web search results)
# ---------------------------------------------------------------------------

example_notes_1 = """
Chapter 3 – Cell Structure
Prokaryotic vs Eukaryotic
- Prokaryotes: no nucleus, no membrane-bound organelles. Bacteria, archaea.
- Eukaryotes: have nucleus & organelles. Animals, plants, fungi, protists.

Cell membrane: phospholipid bilayer, selective permeability, fluid mosaic model.
Nucleus: contains DNA, nucleolus makes ribosomes.
Mitochondria: powerhouse, ATP via cellular respiration.
Ribosomes: protein synthesis (free in cytoplasm or bound to ER).
Endomembrane system: ER (smooth – lipid synthesis, rough – protein folding), Golgi (packaging).

Key processes: diffusion, osmosis, active transport, endocytosis.
"""

example_notes_2 = """
Lecture 7 – The Cold War: 1945–1963
Containment policy (George Kennan, Long Telegram)
Truman Doctrine (1947): aid to Greece & Turkey to stop communism
Marshall Plan (1948): economic recovery for Western Europe
Berlin Blockade (1948–49) → Berlin Airlift
NATO formed 1949; Warsaw Pact formed 1955
Korean War 1950–53: Chinese intervention, stalemate at 38th parallel
Cuban Missile Crisis (1962): closest to nuclear war; hotline established
"""


# ---------------------------------------------------------------------------
# Build the Blocks UI
# ---------------------------------------------------------------------------

with gr.Blocks(
    title="StudyGuide AI",
    theme=gr.themes.Soft(),
    analytics_enabled=False,
) as demo:

    gr.Markdown(
        """
        # 📚 StudyGuide AI
        Upload a lecture recording **or** paste your notes and get a structured study guide — 
        key concepts, practice questions, and glossary — in seconds.
        """
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=2):
            input_text = gr.Textbox(
                label="Paste your notes",
                placeholder="Paste lecture notes, slides text, or a textbook excerpt…",
                lines=8,
                max_lines=20,
            )
            input_audio = gr.Audio(
                label="Or upload a lecture recording (mp3, wav, m4a)",
                type="filepath",
            )

            with gr.Row():
                difficulty = gr.Radio(
                    choices=["Undergraduate", "Graduate", "Advanced"],
                    value="Undergraduate",
                    label="Difficulty level",
                    interactive=True,
                )
                focus = gr.Radio(
                    choices=["Comprehensive", "Exam Review", "Quick Summary"],
                    value="Comprehensive",
                    label="Focus area",
                    interactive=True,
                )

            generate_btn = gr.Button("Generate Study Guide 🚀", variant="primary", size="lg")

        with gr.Column(scale=3):
            output = gr.Markdown(
                label="Your Study Guide",
                value="Click **Generate** to see your study guide here.",
            )

    gr.Examples(
        examples=[
            [example_notes_1, None, "Undergraduate", "Comprehensive"],
            [example_notes_2, None, "Undergraduate", "Exam Review"],
        ],
        inputs=[input_text, input_audio, difficulty, focus],
        outputs=output,
        fn=generate_guide,
        cache_examples=False,
        label="Try these examples",
    )

    generate_btn.click(
        fn=generate_guide,
        inputs=[input_text, input_audio, difficulty, focus],
        outputs=output,
        api_name="generate",
    )

    # Clear inputs & output
    gr.Markdown("---")
    with gr.Row():
        clear_btn = gr.Button("Clear inputs", size="sm", variant="secondary")
        clear_btn.click(
            fn=lambda: ("", None, "Undergraduate", "Comprehensive", "Click **Generate** to see your study guide here."),
            outputs=[input_text, input_audio, difficulty, focus, output],
        )

if __name__ == "__main__":
    demo.launch()
# trying
# good enough
# not sure why
# not sure why
# good enough
