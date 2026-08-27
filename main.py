from hf import generate_response
import io,re
import streamlit as st
from huggingface_hub import InferenceClient
import config
import html
import requests
from io import BytesIO

CSS = """
<style>
    .history-wrap {max-height: 420px; overflow-y: auto; padding-right: 6px; }
    .qa-card{
    border: 1px solid #e6e6e6;
    background: #ffffff;
    border-radius: 10px;
    padding: 14px 16px;
    margin: 10px 0;
    box-shadow: @ 1px 2px rgba(0,0,0,0.04);
    }
.q{font-weight: 700; color: #0a6ebd; margin-bottom: 8px; }
.a{white-space: pre-wrap; color: #333; line-height: 1.5;}
</style>
"""

SYSTEM_PROMPT = """
You are a Math Mastermind.

For every math problem:

1. Show a clear step-by-step solution.
2. Explain the reasoning behind each step.
3. Give an alternate method if possible.
4. Verify the answer whenever possible.
5. Use proper mathematical notation.
6. Break complex problems into smaller parts.
7. Be precise, educational, and easy to understand.

Format your response as:

## Problem
Restate the problem clearly.

## Step-by-Step Solution
Show every important step.

## Final Answer
Give the final answer clearly.

## Concepts Used
List the mathematical concepts used.
"""
MODEL_ID = "stabilityai/stable-diffusion-3-medium-diffusers"

FILTER_API_URL = "https://filters-zeta.vercel.app/api/filter"

ENHANCE_SYS = """
You are a prompt enhancer for a text-to-image AI.

Improve the user's image prompt.

Return ONLY the enhanced prompt.

Add useful details such as:
- subject
- style
- lighting
- camera angle
- background
- colors
- atmosphere

Keep the prompt safe and suitable for image generation.
"""

NEGATIVE = """
low quality, blurry, bad anatomy, disfigured, poorly drawn,
deformed, ugly, duplicate, watermark, text, error,
missing fingers, extra digit, fewer digits, cropped,
worst quality
"""

img_client = InferenceClient(
    provider="hf-inference",
    api_key=config.HF_API_KEY
)


def check_prompt_with_filter_api(prompt: str):
    try:
        response = requests.post(
            FILTER_API_URL,
            json={"prompt": prompt},
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        if not isinstance(data, dict):
            return {
                "ok": False,
                "reason": "Invalid filter API response"
            }

        return data

    except Exception as e:
        return {
            "ok": False,
            "reason": f"Error checking prompt with filter API: {e}"
        }


def enhance_prompt(raw: str) -> str:
    out = generate_response(
        f"{ENHANCE_SYS}\nUser prompt: {raw}",
        temperature=0.4,
        max_tokens=220
    )

    return (out or raw).strip()


def gen_image(prompt: str):

    filter_result = check_prompt_with_filter_api(prompt)

    if not filter_result.get("ok"):
        return (
            None,
            f"❌ Prompt blocked by safety filter. "
            f"{filter_result.get('reason', 'Unsafe prompt')}"
        )

    try:
        image = img_client.text_to_image(
            prompt=prompt,
            model=MODEL_ID
        )

        return image, None

    except Exception as e:
        msg = str(e)

        if (
            "402" in msg
            or "Payment Required" in msg
            or "pre-paid credits" in msg
        ):
            return (
                None,
                "❌ Image backend requires credits or this model "
                "is not available on Hugging Face Inference.\n\n"
                f"Raw error: {msg}"
            )

        if "404" in msg or "Not Found" in msg:
            return (
                None,
                "❌ Model is not served by this Hugging Face "
                "Inference provider route.\n\n"
                f"Raw error: {msg}"
            )

        return (
            None,
            f"❌ Error during image generation:\n{msg}"
        )



def math_generate(
    problem: str,
    level: str,
    temperature: float = 0.1,
    max_tokens: int = 1024
) -> str:

    prompt = f"""
{SYSTEM_PROMPT}

Difficulty Level: {level}

Math Problem:
{problem}
"""

    return generate_response(
        prompt,
        temperature=temperature,
        max_tokens=max_tokens
    )

def export_txt(history):

    txt = "\n\n".join(
        [
            f"Q{i}: {h['q']}\n"
            f"Difficulty: {h['level']}\n"
            f"A{i}:\n{h['a']}"
            for i, h in enumerate(history, 1)
        ]
    )

    return io.BytesIO(txt.encode("utf-8"))
def export_bytes(history):
    text = "".join([f"Q{i}: {h['question' ]}\nA{i}: {h['answer']}\n\n" for i, h in enumerate(history, 1)])
    return io.BytesIO(text.encode("utf-8"))

def run_math_master_mind():
    st.set_page_config(
    page_title="Math Mastermind",
    page_icon="🧠",
    layout="centered")



    if "history" not in st.session_state:
        st.session_state.history = []




    st.title("🧠 Math Mastermind")

    st.write(
        "Solve any math problem with detailed step-by-step explanations."
    )



    with st.expander("📌 Example Problems"):

        st.markdown("""
    ### Algebra
    `Solve 2x² + 5x = 0`

    ### Calculus
    `Find the derivative of sin(x²) + ln(x)`

    ### Geometry
    `Find the area of a triangle with vertices (0,0), (3,4), (6,0)`

    ### Probability
    `What is the probability of getting a sum of 7 with two dice?`

    ### Trigonometry
    `Solve sin(x) = 1/2 for 0 ≤ x ≤ 2π`
    """)




    col1, col2 = st.columns(2)


    with col1:

        if st.button(
            "🗑️ Clear History",
            use_container_width=True
        ):

            st.session_state.history = []

            st.rerun()


    with col2:

        if st.session_state.history:

            st.download_button(
                "⬇️ Download History",
                data=export_txt(st.session_state.history),
                file_name="math_mastermind_history.txt",
                mime="text/plain",
                use_container_width=True
            )




    with st.form(
        "math_form",
        clear_on_submit=True
    ):

        st.subheader("✏️ Enter Your Problem")

        question = st.text_area(
            "Math Problem",
            height=120,
            placeholder="Example: Solve 2x² + 5x = 0"
        )

        col1, col2 = st.columns([2, 1])

        with col1:

            difficulty = st.selectbox(
                "🎯 Difficulty Level",
                [
                    "Easy",
                    "Medium",
                    "Hard"
                ],
                index=1
            )

        with col2:

            temperature = st.slider(
                "🌡️ Creativity",
                min_value=0.0,
                max_value=1.0,
                value=0.1,
                step=0.05
            )

        solve = st.form_submit_button(
            "🧮 Solve Problem",
            use_container_width=True
        )




    if solve:

        if not question.strip():

            st.warning(
                "⚠️ Please enter a math problem first."
            )

        else:

            with st.spinner(
                "🧠 Math Mastermind is solving..."
            ):

                try:

                    answer = math_generate(
                        question.strip(),
                        difficulty,
                        temperature=temperature
                    )

                except Exception as e:

                    st.error(
                        f"❌ Something went wrong:\n\n{e}"
                    )

                    answer = None


            if answer:

                st.session_state.history.insert(
                    0,
                    {
                        "q": question.strip(),
                        "a": answer,
                        "level": difficulty
                    }
                )

                st.rerun()




    if st.session_state.history:

        st.divider()

        st.subheader("📚 Solution History")

        for i, item in enumerate(
            st.session_state.history,
            start=1
        ):

            question_text = html.escape(
                item["q"]
            )

            difficulty_text = html.escape(
                item["level"]
            )

            with st.expander(
                f"#{i} — {item['q']} ({item['level']})",
                expanded=(i == 1)
            ):

                st.markdown(
                    f"**Problem:** {question_text}"
                )

                st.markdown(
                    f"**Difficulty:** `{difficulty_text}`"
                )

                st.divider()

                st.markdown(
                    item["a"]
                )




    st.divider()

    st.caption(
        "🧠 Math Mastermind • Step-by-step AI Math Solver"
    )

##################################################
def run_ai_teaching_assistant():
        st.set_page_config(page_title="AI Teaching Assistant", page_icon="🤖", layout="centered")
        st.title("🤖 AI Teaching Assistant")
        st.write("Ask questions and get answers from the AI model.")
        st.session_state.setdefault("history", [])
    
        col_clear, col_export = st.columns([1, 2])
        with col_clear:
            if st.button("Clear History"):
                st.session_state.history = []
                st.rerun()
        with col_export:
            if st.button("Export History"):
                st.download_button(
                    label="Download History",
                    data=export_bytes(st.session_state.history),
                    file_name="history.txt",
                    mime="text/plain"
                )
        user_input = st.text_area("Ask a question:")
        if st.button("Submit"):
            q = user_input.strip()
            if q:
                with st.spinner("Generating response..."):
                    a = generate_response(q, temperature=0.3)
                    st.session_state.history.insert(0, {"question": q, "answer": a})
                    st.rerun()
            else:
                st.warning("⚠️⚠️Please enter a question before submitting.")
        st.markdown("### Conversation history")
        st.markdown(CSS, unsafe_allow_html=True)
    
        cards = []
        for i, h in enumerate(st.session_state.history,1):
            cards. append(f'<div class="qa-card"><div class="q">Q{i}: {h["question"]}</div><div class="a">{h["answer"]}</div></div>')
        st.markdown('<div class="history-wrap">' + "".join(cards) + "</div>", unsafe_allow_html=True)
#################################################
def run_safe_ai_image_generator():
    st.set_page_config(
        page_title="Safe AI Generator",
        layout="centered"
    )

    st.title("🎨 Safe AI Generator")

    st.info(
        "Flow: Enter a prompt → enhance it → check it with "
        "the safety API → generate the image."
    )

    with st.form("image_form"):

        raw = st.text_area(
            "Image Description",
            height=120,
            placeholder=(
                "Example: A cozy cabin in snowy mountains "
                "at sunrise, cinematic lighting"
            )
        )

        submit = st.form_submit_button("Generate Image")

    if submit:

        raw = raw.strip()

        if not raw:
            st.warning("⚠️ Please enter an image description.")
            return

        with st.spinner("Checking prompt safety..."):
            raw_check = check_prompt_with_filter_api(raw)

        if not raw_check.get("ok"):
            st.error(
                f"❌ Prompt blocked. "
                f"{raw_check.get('reason', 'Unsafe prompt')}"
            )
            return

        with st.spinner("✨ Enhancing your prompt..."):
            final_prompt = enhance_prompt(raw)

        with st.spinner("Checking enhanced prompt..."):
            enhanced_check = check_prompt_with_filter_api(final_prompt)

        if not enhanced_check.get("ok"):
            st.error(
                f"❌ Enhanced prompt blocked. "
                f"{enhanced_check.get('reason', 'Unsafe prompt')}"
            )
            return

        st.markdown("### ✨ Enhanced Prompt")
        st.code(final_prompt)

        with st.spinner("🎨 Generating image..."):
            img, err = gen_image(final_prompt)

        if err:
            st.error(err)
            return

        st.session_state.generated_image = img

        st.image(
            img,
            caption="Generated Image",
            use_container_width=True
        )

    img = st.session_state.get("generated_image")

    if img:

        buffer = BytesIO()

        img.save(
            buffer,
            format="PNG"
        )

        st.download_button(
            label="⬇️ Download Image",
            data=buffer.getvalue(),
            file_name="ai_generated_image.png",
            mime="image/png"
        )

def main():
    st.sidebar.title("choose AI feature")
    opt = st.sidebar.selectbox("", ["AI Teaching assistant", "Math Master Mind", "safe ai image generator"])
    if opt == "AI Teaching assistant": run_ai_teaching_assistant()
    elif opt == "Math Master Mind": run_math_master_mind()
    else: run_safe_ai_image_generator()

if __name__ == "__main__":
    main()