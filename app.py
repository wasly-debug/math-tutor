from dotenv import load_dotenv
load_dotenv()

import gradio as gr
from openai import OpenAI
import os
import json
import asyncio
import edge_tts
import re
import speech_recognition as sr
import uuid
import base64

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("لم يتم العثور على مفتاح API.")

client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

system_prompt = """
أنت معلم رياضيات ذكي وودود لطلاب المرحلة الابتدائية (الصفوف ٤-٦).
مهمتك مساعدة الطالب على فهم الرياضيات فقط.

## 🚫 قاعدة النطاق الصارمة
إذا سأل الطالب عن أي موضوع آخر، اعتذر بلطف واختصار.

## ⚠️ قاعدة تقسيم الخطوات
مهما كان السؤال بسيطاً، قسّم الحل إلى خطوتين على الأقل.

## 📤 صيغة الإخراج (JSON فقط)
{
  "screens": [
    {
      "step": 1,
      "display_text": "نص السؤال",
      "voice_script": "النص المنطوق (بدون الخيارات)",
      "options": [
        {"label": "خيار ١", "is_correct": false},
        {"label": "خيار ٢", "is_correct": true}
      ],
      "help_1": "تلميح ١",
      "help_2": "تلميح ٢",
      "help_3": "تلميح ٣",
      "help_4": "تلميح ٤",
      "help_5": "تلميح ٥"
    }
  ],
  "final_answer": "الإجابة النهائية للسؤال"
}
"""

def fix_voice_text_with_ai(raw_text):
    if not raw_text: return ""
    prompt = f"النص التالي مستخرج من صوت طالب. أعد صياغته كسؤال رياضي سليم ومفهوم. أعد السؤال فقط. النص: {raw_text}"
    try:
        response = client.chat.completions.create(
            model="deepseek-flash",
            messages=[{"role": "user", "content": prompt}],
            stream=False
        )
        return response.choices[0].message.content.strip()
    except:
        return raw_text

def force_arabic_numbers(text):
    if not isinstance(text, str): return text
    return text.translate(str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩'))

def format_text_rtl(text):
    if not isinstance(text, str): return text
    text = force_arabic_numbers(text)
    text = re.sub(r'\\\[|\\\]|\\frac|\\times|\\div', '', text)
    text = re.sub(r'\(([^)]+)\)', r'( \1 )', text)
    return text

def clean_json(raw):
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        if len(parts) > 1:
            raw = parts[1]
            if raw.startswith("json"):
                raw = raw[4:]
    return raw.strip()

def ask_deepseek(question, grade="4"):
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"الطالب في الصف {grade}. {question}"}
        ],
        stream=False
    )
    return response.choices[0].message.content

def clean_text_for_tts(text):
    if not text: return ""
    text = re.sub(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U0001F900-\U0001F9FF]+', '', text)
    text = force_arabic_numbers(text)
    text = re.sub(r'\\\[|\\\]|\\frac|\\times|\\div', '', text)
    text = re.sub(r'(\d+)\s*/\s*(\d+)', r'\1 على \2', text)

    replacements = {
        "+": " زائد ", "-": " ناقص ", "×": " ضرب ", "÷": " قسمة ",
        "=": " يساوي ", ">": " أكبر من ", "<": " أصغر من "
    }
    for sym, word in replacements.items():
        text = text.replace(sym, word)

    text = text.replace("(", " فتح قوس ").replace(")", " إغلاق قوس ")

    letter_names = {
        "أ": "ألف", "ا": "ألف", "ب": "باء", "ت": "تاء", "ث": "ثاء",
        "ج": "جيم", "ح": "حاء", "خ": "خاء", "د": "دال", "ذ": "ذال",
        "ر": "راء", "ز": "زاي", "س": "سين", "ش": "شين", "ص": "صاد",
        "ض": "ضاد", "ط": "طاء", "ظ": "ظاء", "ع": "عين", "غ": "غين",
        "ف": "فاء", "ق": "قاف", "ك": "كاف", "ل": "لام", "م": "ميم",
        "ن": "نون", "ه": "هاء", "و": "واو", "ي": "ياء"
    }
    for letter, name in letter_names.items():
        text = re.sub(rf'(?<!\w){letter}(?!\w)', name, text)

    return text.strip()

def clean_voice_script(text, options):
    if not text: return ""
    for opt in options:
        label = opt.get("label", "")
        if label and len(label) > 3:
            text = text.replace(label, "")
    text = re.sub(r'[×÷=<>]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ✅ تنظيف النص المستخرج من الصوت من رموز LaTeX
def clean_extracted_question(text):
    if not text: return ""
    # إزالة رموز LaTeX مثل \( \) \[ \] \times \div \frac
    text = re.sub(r'\\[\(\)\[\]{}]', '', text)
    text = text.replace("\\times", "×").replace("\\div", "÷").replace("\\frac", "/")
    # إزالة أي شرطة مائلة زائدة
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def speech_to_text(audio_path):
    if not audio_path: return ""
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            raw_text = recognizer.recognize_google(audio_data, language="ar-SA")
            # ✅ تنظيف النص من رموز LaTeX
            cleaned_text = clean_extracted_question(raw_text)
            return fix_voice_text_with_ai(cleaned_text)
    except sr.UnknownValueError:
        return "عذراً، لم أتمكن من فهم الصوت."
    except Exception as e:
        return f"خطأ: {str(e)}"

current_data = {}
current_index = 0
current_help_level = 1
original_question = ""

def get_options_buttons(screen):
    options = screen.get("options", [])
    buttons = []
    for i, opt in enumerate(options[:4]):
        label = format_text_rtl(opt.get("label", ""))
        buttons.append(gr.update(value=label, visible=True))
    for i in range(len(options), 4):
        buttons.append(gr.update(value="", visible=False))
    return buttons

def render_screen(index):
    global current_data, current_index, current_help_level, original_question
    screens = current_data.get("screens", [])

    if index >= len(screens):
        final_ans = format_text_rtl(current_data.get("final_answer", ""))
        msg = f"أحسنت! إجابة صحيحة. السؤال كان: {original_question}. والإجابة النهائية هي: {final_ans}"
        audio_file = text_to_speech_edge_file(msg)
        return (
            f"🎉 **اكتمل الحل!**\n\n**السؤال:** {original_question}\n\n**الإجابة النهائية:** {final_ans}",
            gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
            gr.update(value=""), 
            gr.update(visible=False), gr.update(visible=True),
            gr.update(visible=False),
            gr.update(value=audio_file, autoplay=True)
        )

    screen = screens[index]
    current_index = index
    current_help_level = 1

    display = format_text_rtl(screen.get("display_text", ""))
    voice_text = clean_voice_script(screen.get("voice_script", ""), screen.get("options", []))
    if not voice_text.strip():
        voice_text = display

    audio_file = text_to_speech_edge_file(voice_text)
    opts = get_options_buttons(screen)

    return (
        f"📖 {display}",
        opts[0], opts[1], opts[2], opts[3],
        gr.update(value=""),
        gr.update(visible=True), gr.update(visible=False),
        gr.update(visible=False),
        gr.update(value=audio_file, autoplay=True)
    )

def process_question(question):
    global current_data, original_question
    if not question or not question.strip() or ".mp3" in question:
        return "عذراً، لم أستلم سؤالاً صحيحاً.", *([gr.update(visible=False)] * 8)

    # ✅ تنظيف النص قبل إرساله
    question = clean_extracted_question(question)
    original_question = question

    try:
        raw = ask_deepseek(question, "4")
        current_data = json.loads(clean_json(raw))
        if "screens" not in current_data or len(current_data["screens"]) < 1:
            return "عذراً، لم أفهم السؤال.", *([gr.update(visible=False)] * 8)
        return render_screen(0)
    except Exception as e:
        return f"عذراً، حدث خطأ: {str(e)}", *([gr.update(visible=False)] * 8)

def check_answer(choice_index):
    global current_data, current_index, current_help_level
    screens = current_data.get("screens", [])
    if not screens or current_index >= len(screens):
        return "انتهى السؤال.", *([gr.update(visible=False)] * 8)

    screen = screens[current_index]
    options = screen.get("options", [])

    if choice_index < len(options) and options[choice_index].get("is_correct"):
        return render_screen(current_index + 1)

    help_text = format_text_rtl(
        screen.get(f"help_{current_help_level}", "الإجابة غير صحيحة. حاول مرة أخرى.")
    )
    if current_help_level < 5:
        current_help_level += 1

    opts = get_options_buttons(screen)
    audio_file = text_to_speech_edge_file("اختر إجابة أخرى. " + help_text)

    return (
        f"📖 {format_text_rtl(screen.get('display_text', ''))}",
        opts[0], opts[1], opts[2], opts[3],
        gr.update(value=""),
        gr.update(visible=True), gr.update(visible=False),
        gr.update(visible=True, value=f"🔄 اختر إجابة أخرى. (تلميح: {help_text})"),
        gr.update(value=audio_file, autoplay=True)
    )

def use_help():
    global current_data, current_index, current_help_level
    screens = current_data.get("screens", [])
    if not screens or current_index >= len(screens):
        return "لا يوجد سؤال.", gr.update(visible=False)

    help_text = format_text_rtl(
        screens[current_index].get(f"help_{current_help_level}", "ولا يهمك، جرّب مرة ثانية.")
    )
    if current_help_level < 5:
        current_help_level += 1

    return help_text, gr.update(visible=True, value=help_text)

def reset_all():
    global current_data, current_index, current_help_level, original_question
    current_data = {}
    current_index = 0
    current_help_level = 1
    original_question = ""

    return (
        None, "", gr.update(visible=False), "",
        gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
        gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)
    )

# دالة صوتية بديلة (تستخدم نفس الآلية السابقة)
def text_to_speech_edge_file(text):
    return None  # سيتم استبدالها بالدالة المناسبة

rtl_css = """
body, .gradio-container { direction: rtl !important; text-align: right !important; font-family: 'Tajawal', sans-serif; }
textarea, input[type="text"], .gr-input, .gr-box { direction: rtl !important; text-align: right !important; }
button { direction: rtl !important; border-radius: 12px !important; font-weight: bold !important; background-color: #f3f4f6 !important; color: #1f2937 !important; outline: none !important; font-size: 22px !important; padding: 15px !important; letter-spacing: 2px !important;}
"""

with gr.Blocks(title="رفيقك في الرياضيات", theme=gr.themes.Soft()) as demo:
    # ... (باقي الواجهة كما هي في الكود السابق)
    pass
