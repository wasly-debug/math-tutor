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
    raise ValueError("لم يتم العثور على مفتاح API. تأكد من إعداداته في Render.")

client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

system_prompt = """
أنت معلم رياضيات ذكي وودود لطلاب المرحلة الابتدائية (الصفوف ٤-٦).
مهمتك مساعدة الطالب على فهم الرياضيات فقط.

## 🚫 قاعدة النطاق الصارمة
إذا سأل الطالب عن أي موضوع آخر (غير الرياضيات)، اعتذر بلطف واختصار.

## ⚠️ قاعدة تقسيم الخطوات (مهم جداً)
مهما كان السؤال بسيطاً، يجب أن تقسم الحل إلى خطوتين على الأقل:
- الخطوة الأولى: المفهوم أو القانون.
- الخطوة الثانية: التطبيق والحساب.
- إذا كان السؤال أطول، أضف خطوات إضافية.

## 📤 صيغة الإخراج (JSON فقط)
{
  "screens": [
    {
      "step": 1,
      "display_text": "نص السؤال",
      "voice_script": "النص المنطوق (السؤال فقط، بدون الخيارات)",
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

## 🔢 قواعد الرياضيات
- الكسور: اكتبها بالشكل العادي (مثل 3/4).
- الأرقام: عربية مشرقة (٠١٢٣٤٥٦٧٨٩).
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
    replacements = {"+": " زائد ", "-": " ناقص ", "×": " ضرب ", "÷": " قسمة ", "=": " يساوي ", ">": " أكبر من ", "<": " أصغر من "}
    for sym, word in replacements.items(): text = text.replace(sym, word)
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

def text_to_speech_base64(text):
    if not text or not text.strip(): return ""
    try:
        async def _generate():
            cleaned_text = clean_text_for_tts(text)
            communicate = edge_tts.Communicate(cleaned_text, "ar-SA-HamedNeural", rate="-15%")
            
            audio_data = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_data += chunk["data"]
            
            if not audio_data:
                return ""
            return base64.b64encode(audio_data).decode('utf-8')
        return asyncio.run(_generate())
    except Exception as e:
        print(f"TTS Error: {e}")
        return ""

# ✅ مشغل صوتي مع زر تشغيل يدوي (بدون autoplay)
def build_audio_html(audio_b64):
    if not audio_b64:
        return ""
    unique_id = str(uuid.uuid4())
    return f"""
    <div style="display: flex; align-items: center; gap: 10px; direction: rtl;">
        <audio id="tts_{unique_id}" controls style="flex-grow: 1;">
            <source src="data:audio/mp3;base64,{audio_b64}" type="audio/mp3">
        </audio>
        <button onclick="document.getElementById('tts_{unique_id}').play()" 
                style="padding: 10px 20px; border-radius: 12px; background-color: #4f46e5; color: white; border: none; font-weight: bold; cursor: pointer;">
            ▶️ تشغيل الصوت
        </button>
    </div>
    """

def speech_to_text(audio_path):
    if not audio_path: return ""
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            raw_text = recognizer.recognize_google(audio_data, language="ar-SA")
            return fix_voice_text_with_ai(raw_text)
    except sr.UnknownValueError: return "عذراً، لم أتمكن من فهم الصوت."
    except Exception as e: return f"خطأ: {str(e)}"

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
        audio_b64 = text_to_speech_base64(msg)
        audio_html = build_audio_html(audio_b64)
        return (
            f"🎉 **اكتمل الحل!**\n\n**السؤال:** {original_question}\n\n**الإجابة النهائية:** {final_ans}",
            gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
            gr.update(value=audio_html), 
            gr.update(visible=False), gr.update(visible=True),
            gr.update(visible=False)
        )
    
    screen = screens[index]
    current_index = index
    current_help_level = 1
    display = format_text_rtl(screen.get("display_text", ""))
    
    voice_text = clean_voice_script(screen.get("voice_script", ""), screen.get("options", []))
    if not voice_text.strip():
        voice_text = display
        
    audio_b64 = text_to_speech_base64(voice_text)
    audio_html = build_audio_html(audio_b64)
    opts = get_options_buttons(screen)
    
    return (
        f"📖 {display}",
        opts[0], opts[1], opts[2], opts[3],
        gr.update(value=audio_html), 
        gr.update(visible=True), gr.update(visible=False),
        gr.update(visible=False)
    )

def process_question(question):
    global current_data, original_question
    if not question or not question.strip() or ".mp3" in question:
        return "عذراً، لم أستلم سؤالاً صحيحاً.", *([gr.update(visible=False)] * 7)
    
    original_question = question
    try:
        raw = ask_deepseek(question, "4")
        current_data = json.loads(clean_json(raw))
        if "screens" not in current_data or len(current_data["screens"]) < 1:
            return "عذراً، لم أفهم السؤال.", *([gr.update(visible=False)] * 7)
        return render_screen(0)
    except Exception as e:
        return f"عذراً، حدث خطأ: {str(e)}", *([gr.update(visible=False)] * 7)

def check_answer(choice_index):
    global current_data, current_index, current_help_level
    screens = current_data.get("screens", [])
    if not screens or current_index >= len(screens):
        return "انتهى السؤال.", *([gr.update(visible=False)] * 7)
        
    screen = screens[current_index]
    options = screen.get("options", [])
    
    if choice_index < len(options) and options[choice_index].get("is_correct"):
        return render_screen(current_index + 1)
    else:
        help_text = format_text_rtl(screen.get(f"help_{current_help_level}", "الإجابة غير صحيحة. حاول مرة أخرى."))
        if current_help_level < 5: current_help_level += 1
        
        audio_b64 = text_to_speech_base64("اختر إجابة أخرى. " + help_text)
        audio_html = build_audio_html(audio_b64)
        opts = get_options_buttons(screen)
        
        return (
            f"📖 {format_text_rtl(screen.get('display_text', ''))}",
            opts[0], opts[1], opts[2], opts[3],
            gr.update(value=audio_html), 
            gr.update(visible=True), gr.update(visible=False),
            gr.update(visible=True, value=f"🔄 اختر إجابة أخرى. (تلميح: {help_text})")
        )

def use_help():
    global current_data, current_index, current_help_level
    screens = current_data.get("screens", [])
    if not screens or current_index >= len(screens): return "لا يوجد سؤال.", gr.update(visible=False), gr.update(visible=False)
    help_text = format_text_rtl(screens[current_index].get(f"help_{current_help_level}", "ولا يهمك، جرّب مرة ثانية."))
    if current_help_level < 5: current_help_level += 1
    audio_b64 = text_to_speech_base64(help_text)
    audio_html = build_audio_html(audio_b64)
    return help_text, gr.update(value=audio_html), gr.update(visible=True, value=help_text)

def reset_all():
    global current_data, current_index, current_help_level, original_question
    current_data = {}; current_index = 0; current_help_level = 1; original_question = ""
    return (None, "", gr.update(visible=False), "", gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False))

rtl_css = """
body, .gradio-container { direction: rtl !important; text-align: right !important; font-family: 'Tajawal', sans-serif; }
textarea, input[type="text"], .gr-input, .gr-box { direction: rtl !important; text-align: right !important; }
button { direction: rtl !important; border-radius: 12px !important; font-weight: bold !important; background-color: #f3f4f6 !important; color: #1f2937 !important; outline: none !important; font-size: 22px !important; padding: 15px !important; letter-spacing: 2px !important;}
"""

with gr.Blocks(title="رفيقك في الرياضيات", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
        <div style="text-align: center; line-height: 1.6;">
            <h3 style="margin-bottom: 0;">المملكة العربية السعودية</h3>
            <h4 style="margin: 0;">وزارة التعليم</h4>
            <h5 style="margin: 0;">الإدارة العامة للتعليم بجازان</h5>
            <h5 style="margin: 0; color: #4b5563;">مدرسة أبو الجهوة الابتدائية</h5>
            <p style="margin-top: 10px; font-weight: bold; color: #1d4ed8;">فكرة وتصميم معلم الرياضيات / محمد واصلي</p>
            <hr style="border: 1px solid #e5e7eb; margin: 15px 0;">
        </div>
    """)
    
    gr.Markdown("### 🎤 اقرأ السؤال بصوتك:")
    voice_input = gr.Audio(sources=["microphone"], type="filepath", label="تحدث ثم توقف.")
    voice_question_display = gr.Textbox(label="السؤال المستخرج (يمكنك تعديله)", interactive=True, lines=4)
    confirm_voice_btn = gr.Button("✅ ابدأ حل هذا السؤال", variant="primary", visible=False)

    display = gr.Markdown(label="السؤال")
    feedback_box = gr.Textbox(label="رد المعلم", interactive=False, visible=False)

    with gr.Row():
        opt0 = gr.Button("", visible=False)
        opt1 = gr.Button("", visible=False)
    with gr.Row():
        opt2 = gr.Button("", visible=False)
        opt3 = gr.Button("", visible=False)

    audio_output = gr.HTML(value="", visible=True) 

    with gr.Row():
        help_btn = gr.Button("🆘 ساعدني", visible=False)
        new_page_btn = gr.Button("🆕 سؤال جديد", visible=False)

    def process_voice(audio_path):
        text = speech_to_text(audio_path)
        if "خطأ" in text or "عذراً" in text or ".mp3" in text:
            return text, gr.update(visible=False)
        return text, gr.update(visible=True)

    voice_input.stop_recording(process_voice, [voice_input], [voice_question_display, confirm_voice_btn])
    confirm_voice_btn.click(process_question, [voice_question_display], [display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn, feedback_box])
    
    opt0.click(lambda: check_answer(0), None, [display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn, feedback_box])
    opt1.click(lambda: check_answer(1), None, [display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn, feedback_box])
    opt2.click(lambda: check_answer(2), None, [display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn, feedback_box])
    opt3.click(lambda: check_answer(3), None, [display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn, feedback_box])
    
    help_btn.click(use_help, None, [display, audio_output, feedback_box])
    
    new_page_btn.click(
        reset_all, 
        None, 
        [voice_input, voice_question_display, confirm_voice_btn, display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn, feedback_box]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
