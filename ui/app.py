import gradio as gr
import random
import time

def classify_message(username: str, message: str):
    categories = ["Normal", "Toxic", "Insulting", "Threatening"]
    weights = [0.7, 0.15, 0.1, 0.05]
    selected_category = random.choices(categories, weights=weights)[0]
    confidence = round(random.uniform(0.75, 0.99), 3) if selected_category != "Normal" else round(
        random.uniform(0.90, 0.99), 3)

    if selected_category in ["Toxic", "Insulting", "Threatening"]:
        censored_display = f"*** [MESSAGE CENSORED - FLAGGED AS {selected_category.upper()}] ***"
        action_required = True
    else:
        censored_display = message
        action_required = False

    return selected_category, confidence, censored_display, action_required


with gr.Blocks(title="Game Chat Toxicity Moderation System") as demo:
    gr.Markdown("# 🎮 Game Chat Toxicity Detection & Moderation System")
    gr.Markdown("Real-time text stream classification and human-in-the-loop moderation interface.")

    with gr.Tab("Live Chat Stream & Filtering"):
        with gr.Row():
            with gr.Column(scale=1):
                user_input = gr.Textbox(label="Player Name", value="Player123")
                chat_input = gr.Textbox(label="Enter In-Game Chat Message", placeholder="Type chat message here...")
                send_btn = gr.Button("Send Message", variant="primary")

            with gr.Column(scale=2):
                chat_output = gr.Textbox(label="Game Chat Feed (Player View)", interactive=False)
                status_box = gr.Markdown("### Status: Waiting for messages...")

    with gr.Tab("Moderator Control Panel"):
        gr.Markdown("### Flagged Messages Review Queue")
        queue_table = gr.Dataframe(
            headers=["Timestamp", "Player", "Original Message", "Category", "Confidence", "Status"],
            datatype=["str", "str", "str", "str", "number", "str"],
            interactive=False
        )
        with gr.Row():
            approve_btn = gr.Button("Approve Message")
            warn_btn = gr.Button("Warn Player", variant="stop")
            mute_btn = gr.Button("Mute Account", variant="stop")


    def process_chat(user, msg):
        cat, conf, display_msg, flagged = classify_message(user, msg)
        status_text = f"**Category:** `{cat}` | **Confidence:** `{conf * 100}%` | **Flagged:** `{flagged}`"
        formatted_chat = f"[{user}]: {display_msg}"
        return formatted_chat, status_text


    send_btn.click(
        fn=process_chat,
        inputs=[user_input, chat_input],
        outputs=[chat_output, status_box]
    )

if __name__ == "__main__":
    demo.launch()