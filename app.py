"""
Demo App - Arabic Sarcasm Detection (MARBERT)

Tab 1: classify one tweet (sarcastic / non-sarcastic)
Tab 2: pairwise detection (SemEval Task C style) - which of two sentences is more sarcastic

Run:
    pip install gradio torch transformers pandas numpy
    python app.py

Expected project layout (same as the README):
    app.py
    task03/model_marbert.py
    task03/config_model.json
    marbert_checkpoint/        <- folder saved by save_model() after fine-tuning
"""

import os
import sys

import gradio as gr

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "task03"))

from model_marbert import load_saved_model, predict_proba  # noqa: E402

CKPT_DIR = os.path.join(ROOT, "marbert_checkpoint")

if not os.path.isdir(CKPT_DIR):
    raise FileNotFoundError(
        f"Checkpoint folder not found: {CKPT_DIR}\n"
        "Run the notebook first (it saves the fine-tuned model there)."
    )

print("Loading fine-tuned MARBERT ...")
model, tokenizer = load_saved_model(CKPT_DIR)
model.eval()
print("Model ready.")


def classify(text):
    text = (text or "").strip()
    if not text:
        return None, "اكتب تويتة الأول"
    p = predict_proba(model, tokenizer, [text])[0]
    p_non, p_sar = float(p[0]), float(p[1])
    verdict = "ساخرة (Sarcastic)" if p_sar >= 0.5 else "غير ساخرة (Non-Sarcastic)"
    return {"Sarcastic": p_sar, "Non-Sarcastic": p_non}, verdict


def compare(text_a, text_b):
    text_a, text_b = (text_a or "").strip(), (text_b or "").strip()
    if not text_a or not text_b:
        return None, "اكتب الجملتين"
    p = predict_proba(model, tokenizer, [text_a, text_b])
    s_a, s_b = float(p[0][1]), float(p[1][1])
    # tie -> A (same rule used in the Task C evaluation)
    winner = "A" if s_a >= s_b else "B"
    scores = {"Sentence A": s_a, "Sentence B": s_b}
    return scores, f"الجملة الأكثر سخرية: {winner}"


SINGLE_EXAMPLES = [
    ["يا سلام على الخدمة الممتازة، استنيت ساعتين عشان آخد كوباية مياه"],
    ["الجو النهارده جميل والسما صافية"],
]
PAIR_EXAMPLES = [
    ["برافو عليك، جبت الأكل متأخر ساعة ونص", "الأكل وصل متأخر ساعة ونص"],
]

with gr.Blocks(title="Arabic Sarcasm Detection") as demo:
    gr.Markdown(
        "# Arabic Sarcasm Detection\n"
        "Fine-tuned **MARBERT** on the ArSarCasT dataset."
    )

    with gr.Tab("Single Tweet"):
        inp = gr.Textbox(label="Tweet", lines=3, rtl=True)
        btn = gr.Button("Detect", variant="primary")
        out_label = gr.Label(label="Probabilities", num_top_classes=2)
        out_text = gr.Textbox(label="Result", rtl=True)
        btn.click(classify, inp, [out_label, out_text])
        gr.Examples(SINGLE_EXAMPLES, inp)

    with gr.Tab("Pairwise (Task C)"):
        a = gr.Textbox(label="Sentence A", lines=2, rtl=True)
        b = gr.Textbox(label="Sentence B", lines=2, rtl=True)
        btn2 = gr.Button("Which is more sarcastic?", variant="primary")
        out_scores = gr.Label(label="Sarcasm probability", num_top_classes=2)
        out_winner = gr.Textbox(label="Result", rtl=True)
        btn2.click(compare, [a, b], [out_scores, out_winner])
        gr.Examples(PAIR_EXAMPLES, [a, b])

if __name__ == "__main__":
    demo.launch()
