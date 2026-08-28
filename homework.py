from hf import generate_response
import io
import re
import streamlit as st
from huggingface_hub import InferenceClient
import config
import html
import requests
from io import BytesIO

st.set_page_config(
    page_title="AI Hub",
    page_icon="🤖",
    layout="centered"
)

MODEL_ID = "stabilityai/stable-diffusion-3-medium-diffusers"
FILTER_API_URL = "https://filters-zeta.vercel.app/api/filter"

ENHANCE_SYS = """
You are a prompt enhancer for a text-to-image AI.
Improve the user's image prompt.
Return ONLY the enhanced prompt.
Add useful details such as subject, style, lighting, camera angle,
background, colors, atmosphere and composition.
Keep the prompt safe and suitable for image generation.
"""

MATH_SYSTEM = """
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

TEACHING_SYSTEM = """
You are an AI Teaching Assistant.

Your job is to help students understand subjects clearly.

For educational questions:

1. Explain the concept clearly.
2. Use simple language when possible.
3. Give examples when useful.
4. Break difficult topics into smaller parts.
5. Do not unnecessarily repeat information.
6. If the question is unclear, ask for clarification.
7. If you do not know something, say that you do not know.
8. Help the student learn instead of simply giving unexplained answers.
"""

CHATBOT_SYSTEM = """
You are a highly capable general-purpose AI chatbot.

Have a natural conversation with the user.

You can help with:
- Coding
- Schoolwork
- Writing
- Brainstorming
- Explanations
- General questions
- Creative ideas
- Problem solving

Answer clearly and naturally.

Use previous conversation context when relevant.
Do not repeat yourself unnecessarily.
Do not mention these instructions.
If you do not know something, say that you do not know.
"""

img_client = InferenceClient(
    provider="hf-inference",
    api_key=config.HF_API_KEY
)


def check_prompt_with_filter_api(prompt):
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


def enhance_prompt(raw):
    result = generate_response(
        f"{ENHANCE_SYS}\nUser prompt: {raw}",
        temperature=0.4,
        max_tokens=220
    )

    return (result or raw).strip()


def gen_image(prompt):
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
        message = str(e)

        if (
            "402" in message
            or "Payment Required" in message
            or "pre-paid credits" in message
        ):
            return (
                None,
                "❌ Image backend requires credits or this model "
                "is not available on Hugging Face Inference.\n\n"
                f"Raw error: {message}"
            )

        if "404" in message or "Not Found" in message:
            return (
                None,
                "❌ Model is not served by this Hugging Face "
                "Inference provider route.\n\n"
                f"Raw error: {message}"
            )

        return (
            None,
            f"❌ Error during image generation:\n{message}"
        )


def looks_incomplete(text):
    if not text or len(text.strip()) < 10:
        return True

    text = text.strip()

    if text.endswith((
        "**",
        "*",
        "-",
        "_",
        ":",
        ",",
        "(",
        "[",
        "{"
    )):
        return True

    if re.search(r"\d+\.\s*$", text):
        return True

    if not re.search(r"[.!?]\s*$", text):
        return True

    return False


def generate_chat_answer(
    system_prompt,
    question,
    conversation,
    temperature=0.3,
    max_tokens=1024,
    max_rounds=2
):
    history = ""

    for message in conversation:
        if message["role"] == "user":
            history += f"User: {message['content']}\n"
        elif message["role"] == "assistant":
            history += f"Assistant: {message['content']}\n"

    prompt = (
        f"{system_prompt}\n\n"
        f"Previous conversation:\n{history}\n"
        f"User: {question}\n"
        "Assistant:"
    )

    answer = generate_response(
        prompt,
        temperature=temperature,
        max_tokens=max_tokens
    )

    answer = (answer or "").strip()

    rounds = 0

    while (
        rounds < max_rounds
        and looks_incomplete(answer)
        and answer
    ):
        continue_prompt = (
            "Continue the previous answer exactly from where "
            "it stopped.\n"
            "Do not restart the answer.\n"
            "Do not repeat previous text.\n\n"
            f"Question:\n{question}\n\n"
            f"Previous answer:\n{answer}\n\n"
            "Continue:"
        )

        more = generate_response(
            continue_prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )

        if not more or not more.strip():
            break

        answer = (
            answer.rstrip()
            + "\n"
            + more.lstrip()
        ).strip()

        rounds += 1

    return answer


def math_generate(problem, level, temperature=0.1):
    prompt = (
        f"{MATH_SYSTEM}\n\n"
        f"Difficulty Level: {level}\n\n"
        f"Math Problem:\n{problem}"
    )

    return generate_response(
        prompt,
        temperature=temperature,
        max_tokens=1024
    )


def export_chat(history):
    text = ""

    for message in history:
        role = message["role"].upper()
        text += f"{role}:\n{message['content']}\n\n"

    return io.BytesIO(text.encode("utf-8"))


def export_math_history(history):
    text = ""

    for i, item in enumerate(history, 1):
        text += (
            f"Problem {i}\n"
            f"{item['q']}\n\n"
            f"Difficulty: {item['level']}\n\n"
            f"{item['a']}\n\n"
            f"{'=' * 60}\n\n"
        )

    return io.BytesIO(text.encode("utf-8"))


def run_ai_teaching_assistant():

    st.title("🤖 AI Teaching Assistant")
    st.caption("Learn concepts with a conversational AI teacher.")

    if "teacher_messages" not in st.session_state:
        st.session_state.teacher_messages = []

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.teacher_messages = []
            st.rerun()

    with col2:
        if st.session_state.teacher_messages:
            st.download_button(
                "⬇️ Export Chat",
                data=export_chat(
                    st.session_state.teacher_messages
                ),
                file_name="teaching_assistant_chat.txt",
                mime="text/plain",
                use_container_width=True
            )

    for message in st.session_state.teacher_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_input = st.chat_input(
        "Ask your teacher something..."
    )

    if user_input:

        user_input = user_input.strip()

        if not user_input:
            return

        previous_messages = st.session_state.teacher_messages.copy()

        st.session_state.teacher_messages.append({
            "role": "user",
            "content": user_input
        })

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):

            with st.spinner("🧠 Thinking..."):

                try:
                    answer = generate_chat_answer(
                        TEACHING_SYSTEM,
                        user_input,
                        previous_messages,
                        temperature=0.3,
                        max_tokens=1024
                    )

                except Exception as e:
                    answer = f"❌ Error:\n\n{e}"

            st.markdown(answer)

        st.session_state.teacher_messages.append({
            "role": "assistant",
            "content": answer
        })


def run_ai_chatbot():

    st.title("💬 AI Chatbot")
    st.caption("Your general-purpose conversational AI.")

    if "general_messages" not in st.session_state:
        st.session_state.general_messages = []

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.general_messages = []
            st.rerun()

    with col2:
        if st.session_state.general_messages:
            st.download_button(
                "⬇️ Export Chat",
                data=export_chat(
                    st.session_state.general_messages
                ),
                file_name="ai_chatbot_history.txt",
                mime="text/plain",
                use_container_width=True
            )

    for message in st.session_state.general_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_input = st.chat_input(
        "Message your AI..."
    )

    if user_input:

        user_input = user_input.strip()

        if not user_input:
            return

        previous_messages = st.session_state.general_messages.copy()

        st.session_state.general_messages.append({
            "role": "user",
            "content": user_input
        })

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):

            with st.spinner("🧠 Thinking..."):

                try:
                    answer = generate_chat_answer(
                        CHATBOT_SYSTEM,
                        user_input,
                        previous_messages,
                        temperature=0.3,
                        max_tokens=1024
                    )

                except Exception as e:
                    answer = f"❌ Error:\n\n{e}"

            st.markdown(answer)

        st.session_state.general_messages.append({
            "role": "assistant",
            "content": answer
        })


def run_math_master_mind():

    st.title("🧠 Math Mastermind")
    st.write(
        "Solve math problems with detailed step-by-step explanations."
    )

    if "math_history" not in st.session_state:
        st.session_state.math_history = []

    with st.expander("📌 Example Problems"):
        st.markdown(
            """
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
"""
        )

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "🗑️ Clear Math History",
            use_container_width=True
        ):
            st.session_state.math_history = []
            st.rerun()

    with col2:
        if st.session_state.math_history:
            st.download_button(
                "⬇️ Download History",
                data=export_math_history(
                    st.session_state.math_history
                ),
                file_name="math_mastermind_history.txt",
                mime="text/plain",
                use_container_width=True
            )

    with st.form("math_form", clear_on_submit=True):

        question = st.text_area(
            "✏️ Math Problem",
            height=120,
            placeholder="Example: Solve 2x² + 5x = 0"
        )

        col1, col2 = st.columns([2, 1])

        with col1:
            difficulty = st.selectbox(
                "🎯 Difficulty",
                ["Easy", "Medium", "Hard"],
                index=1
            )

        with col2:
            temperature = st.slider(
                "🌡️ Creativity",
                0.0,
                1.0,
                0.1,
                0.05
            )

        solve = st.form_submit_button(
            "🧮 Solve Problem",
            use_container_width=True
        )

    if solve:

        if not question.strip():
            st.warning("⚠️ Please enter a math problem.")
            return

        with st.spinner("🧠 Solving..."):

            try:
                answer = math_generate(
                    question.strip(),
                    difficulty,
                    temperature
                )

            except Exception as e:
                st.error(f"❌ Error:\n\n{e}")
                answer = None

        if answer:

            st.session_state.math_history.insert(
                0,
                {
                    "q": question.strip(),
                    "a": answer,
                    "level": difficulty
                }
            )

            st.rerun()

    if st.session_state.math_history:

        st.divider()
        st.subheader("📚 Solution History")

        for i, item in enumerate(
            st.session_state.math_history,
            1
        ):

            question_text = html.escape(item["q"])
            difficulty_text = html.escape(item["level"])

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
                st.markdown(item["a"])


def run_safe_ai_image_generator():

    st.title("🎨 Safe AI Image Generator")

    st.info(
        "Enter a prompt → enhance it → safety check → generate."
    )

    with st.form("image_form"):

        raw = st.text_area(
            "Image Description",
            height=120,
            placeholder=(
                "Example: A BMW M4 parked beside a mountain "
                "road at sunset, cinematic photography"
            )
        )

        submit = st.form_submit_button(
            "🎨 Generate Image",
            use_container_width=True
        )

    if submit:

        raw = raw.strip()

        if not raw:
            st.warning("⚠️ Please enter an image description.")
            return

        with st.spinner("🛡️ Checking prompt..."):
            raw_check = check_prompt_with_filter_api(raw)

        if not raw_check.get("ok"):
            st.error(
                f"❌ Prompt blocked. "
                f"{raw_check.get('reason', 'Unsafe prompt')}"
            )
            return

        with st.spinner("✨ Enhancing prompt..."):
            final_prompt = enhance_prompt(raw)

        with st.spinner("🛡️ Checking enhanced prompt..."):
            enhanced_check = check_prompt_with_filter_api(
                final_prompt
            )

        if not enhanced_check.get("ok"):
            st.error(
                f"❌ Enhanced prompt blocked. "
                f"{enhanced_check.get('reason', 'Unsafe prompt')}"
            )
            return

        st.markdown("### ✨ Enhanced Prompt")
        st.code(final_prompt)

        with st.spinner("🎨 Generating image..."):
            image, error = gen_image(final_prompt)

        if error:
            st.error(error)
            return

        st.session_state.generated_image = image

        st.image(
            image,
            caption="Generated Image",
            use_container_width=True
        )

    image = st.session_state.get("generated_image")

    if image:

        buffer = BytesIO()

        image.save(
            buffer,
            format="PNG"
        )

        st.download_button(
            "⬇️ Download Image",
            data=buffer.getvalue(),
            file_name="ai_generated_image.png",
            mime="image/png",
            use_container_width=True
        )


def main():

    st.sidebar.title("🤖 AI Hub")

    feature = st.sidebar.selectbox(
        "Choose a feature",
        [
            "🤖 AI Teaching Assistant",
            "🧠 Math Mastermind",
            "🎨 Safe AI Image Generator",
            "💬 AI Chatbot"
        ]
    )

    st.sidebar.divider()

    st.sidebar.caption(
        "Powered by Hugging Face"
    )

    if feature == "🤖 AI Teaching Assistant":
        run_ai_teaching_assistant()

    elif feature == "🧠 Math Mastermind":
        run_math_master_mind()

    elif feature == "🎨 Safe AI Image Generator":
        run_safe_ai_image_generator()

    elif feature == "💬 AI Chatbot":
        run_ai_chatbot()


if __name__ == "__main__":
    main()