import streamlit as st
import ollama
from openai import OpenAI
import os
from easyocr_helper import extract_text_from_image   # OCR helper

# --------------------------
# Streamlit Page Configuration
# --------------------------
st.set_page_config(
    page_title="Ollama + DeepSeek Chatbot", 
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)
# --------------------------
# Upload directory
# --------------------------
UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --------------------------
# Initialize session state
# --------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "saved_chats" not in st.session_state:
    st.session_state.saved_chats = []
if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None
if "selected_model" not in st.session_state:
    st.session_state.selected_model = "llama3.2:1b"  # default model

# --------------------------
# DeepSeek API setup (cached)
# --------------------------
@st.cache_resource
def get_deepseek_client():
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        return None
    return OpenAI(api_key=key, base_url="https://api.deepseek.com")

deepseek_client = get_deepseek_client()

def chat_with_deepseek(messages):
    response = deepseek_client.chat.completions.create(
        model="deepseek-chat",
        messages=messages
    )
    return response.choices[0].message.content

# --------------------------
# Model options
# --------------------------
model_options = {
    "Llama 3.2 1B (Fast)": "llama3.2:1b",
    "Llama 3.1 8B (Better)": "llama3.1:8b",
    "DeepSeek Coder 1.3B (Lightweight)": "deepseek-coder:1.3b",
    "DeepSeek Coder 6.7B (Powerful)": "deepseek-coder:6.7b",
    "DeepSeek API (Cloud)": "deepseek-api",
}
# --------------------------
# SIDEBAR SECTION
# --------------------------
with st.sidebar:
    # --------------------------
    # Model Selection
    # --------------------------
    st.markdown("### 🤖 Model")

    model_names = list(model_options.keys())
    model_values = list(model_options.values())

    try:
        default_index = model_values.index(st.session_state.selected_model)
    except ValueError:
        default_index = 0

    selected_model_name = st.selectbox(
        "Select Model:",
        options=model_names,
        index=default_index,
        label_visibility="collapsed"
    )
    st.session_state.selected_model = model_options[selected_model_name]

    st.caption("Backend: Ollama + DeepSeek")
    st.divider()

    # --------------------------
    # New Chat Button
    # --------------------------
    if st.button("➕ New Chat", use_container_width=True):
        # Save current chat if exists
        if st.session_state.messages:
            chat_title = st.session_state.messages[0]["content"][:50] + "..." \
                if len(st.session_state.messages[0]["content"]) > 50 \
                else st.session_state.messages[0]["content"]

            # Update or append to saved chats
            if st.session_state.current_chat_id is not None and \
               st.session_state.current_chat_id < len(st.session_state.saved_chats):
                st.session_state.saved_chats[st.session_state.current_chat_id]["messages"] = st.session_state.messages.copy()
            else:
                st.session_state.saved_chats.append({
                    "title": chat_title,
                    "messages": st.session_state.messages.copy()
                })

        # Clear chat state
        st.session_state.messages = []
        st.session_state.current_chat_id = None
        st.rerun()

    # --------------------------
    # Search Saved Chats
    # --------------------------
    st.markdown("### 🔍 Search Chats")
    search_query = st.text_input(
        "Search chats...",
        placeholder="Type chat title...",
        label_visibility="collapsed"
    )

    if search_query:
        matching_chats = [
            (i, chat) for i, chat in enumerate(st.session_state.saved_chats)
            if search_query.lower() in chat["title"].lower()
        ]
        if matching_chats:
            st.caption(f"Found {len(matching_chats)} match(es):")
            for i, chat in matching_chats[:3]:
                if st.button(f"🔍 {chat['title']}", key=f"search_{i}", use_container_width=True):
                    st.session_state.messages = chat["messages"].copy()
                    st.session_state.current_chat_id = i
                    st.rerun()
        else:
            st.caption("No chats found.")
    st.divider()

    # --------------------------
    # Recent Chats
    # --------------------------
    st.markdown("### 💬 Recent Chats")

    if st.session_state.saved_chats:
        st.caption(f"Total saved: {len(st.session_state.saved_chats)}")

        # Show 5 most recent (latest on top)
        for idx, chat in enumerate(reversed(st.session_state.saved_chats[-5:])):
            actual_index = len(st.session_state.saved_chats) - 1 - idx
            is_active = st.session_state.current_chat_id == actual_index

            button_label = f"🗂️ {chat['title']}" + (" ✅" if is_active else "")

            if st.button(button_label, key=f"load_chat_{actual_index}", use_container_width=True):
                st.session_state.messages = chat["messages"].copy()
                st.session_state.current_chat_id = actual_index
                st.rerun()
    else:
        st.caption("No saved chats yet.")

    # --------------------------
    # Chat Metadata
    # --------------------------
    if st.session_state.messages:
        st.caption(f"🗨️ Current chat messages: {len(st.session_state.messages)}")


# --------------------------
# Main Chat Interface
# --------------------------
col1, col2, col3 = st.columns([1, 3, 1])

with col2:
    # Show empty prompt
    if not st.session_state.messages:
        st.markdown("\n\n")
        st.subheader("🤖 Ollama + DeepSeek Chatbot")
        st.write("How can I help you today?")

    # Display chat messages
    for msg in st.session_state.messages[-20:]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # --------------------------
    # Input (chat_input + file uploader)
    # --------------------------
    uploaded_file = st.file_uploader(
        "📤 Upload Image (optional)",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    # Image handling
    if uploaded_file:
        file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())

        st.image(file_path, caption="Uploaded Image", use_column_width=True)
        with st.spinner("🔎 Extracting text from image..."):
            try:
                ocr_text = extract_text_from_image(file_path)
                st.success(f"📜 OCR Text: {ocr_text}")
            except Exception as e:
                st.error(f"OCR error: {e}")
                ocr_text = ""

        # Use OCR text as input
        user_input = ocr_text
    else:
        # 🚀 Use chat_input (auto-clears)
        user_input = st.chat_input("Type your message...")

    # --------------------------
    # Process input
    # --------------------------
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Use short context for speed
                    context = st.session_state.messages[-10:]

                    if st.session_state.selected_model == "deepseek-api":
                        if deepseek_client is None:
                            assistant_response = "⚠️ DeepSeek API key not found."
                        else:
                            assistant_response = chat_with_deepseek(context)
                    else:
                        response = ollama.chat(
                            model=st.session_state.selected_model,
                            messages=context
                        )
                        assistant_response = response.get("message", {}).get("content", "")

                    st.markdown(assistant_response)
                    st.session_state.messages.append({"role": "assistant", "content": assistant_response})

                    # Save chat snapshot
                    if st.session_state.current_chat_id is not None:
                        st.session_state.saved_chats[st.session_state.current_chat_id]["messages"] = st.session_state.messages.copy()
                    else:
                        chat_title = st.session_state.messages[0]["content"][:50] + "..." if len(st.session_state.messages[0]["content"]) > 50 else st.session_state.messages[0]["content"]
                        st.session_state.saved_chats.append({
                            "title": chat_title,
                            "messages": st.session_state.messages.copy()
                        })
                        st.session_state.current_chat_id = len(st.session_state.saved_chats) - 1

                except Exception as e:
                    error_msg = f"❌ Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
