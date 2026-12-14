from dotenv import load_dotenv
load_dotenv()

import gradio as gr
from openai import OpenAI
import os
import json
import tempfile
import asyncio
import edge_tts
import re
import speech_recognition as sr

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("لم يتم العثور على مفتاح API. تأكد من إعداداته في Render.")

client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

system_prompt = """
أنت معلم رياضيات ذكي وودود لطلاب المرحلة الابتدائية (الصفوف ٤-٦).

## 🚫 قاعدة النطاق الصارمة
1. أنت مختص فقط في الرياضيات المدرسية.
2. إذا سأل الطالب عن أي موضوع آخر، اعتذر بلطف واختصار: "عذراً، أنا مساعد الرياضيات فقط. هل لديك سؤال رياضي؟"

## 📤 صيغة الإخراج (JSON فقط)
البنية المطلوبة:
{
  "analysis": { "topic": "الموضوع", "grade_fit": "الصف" },
  "screens": [
    {
      "step": 1,
      "display_text": "نص السؤال",
      "voice_script": "النص المنطوق (بدون رموز)",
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

## 🔢 قواعد الرياضيات (إلزامية)
1. **تنبيه**: قد يأتيك السؤال من تحويل صوتي، فقد يكون فيه أخطاء إملائية بسيطة. حاول فهم القصد الرياضي.
2. **الكسور**: اكتبها بالشكل العادي (مثل 3/4). ممنوع تماماً استخدام رموز LaTeX.
3. **الشرح**: اجعل الشرح بسيطاً جداً ومناسباً لطالب الابتدائي.
4. **الأرقام**: عربية مشرقية حصراً (٠١٢٣٤٥٦٧٨٩).
"""

def force_arabic_numbers(text):
    if not isinstance(text, str): return text
    return text.translate(str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩'))

def format_text_rtl(text):
    if not isinstance(text, str): return text
    text = force_arabic_numbers(text)
    text = re.sub(r'\\\[|\\\]|\\frac|\\times|\\div', '', text)
    text = text.replace(">", "\u200f   >   \u200f").replace("<", "\u200f   <   \u200f").replace("=", "\u200f   =   \u200f")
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
    text = re.sub(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U0001F900-\U0001F9FF]+', '', text)
    text = force_arabic_numbers(text)
    text = re.sub(r'\\\[|\\\]|\\frac|\\times|\\div', '', text)
    text = text.replace("1/2", "نصف").replace("1/4", "ربع").replace("3/4", "ثلاثة أرباع")
    replacements = {"+": " زائد ", "-": " ناقص ", "×": " ضرب ", "÷": " قسمة ", "=": " يساوي ", ">": " أكبر من ", "<": " أصغر من "}
    for sym, word in replacements.items(): text = text.replace(sym, word)
    return text.strip()

def text_to_speech_edge(text):
    if not text or not text.strip(): return None
    try:
        async def _generate():
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            communicate = edge_tts.Communicate(clean_text_for_tts(text), "ar-SA-HamedNeural", rate="+0%")
            await communicate.save(temp_file.name)
            return temp_file.name
        return asyncio.run(_generate())
    except: return None

# ✅ الحل الجذري: دالة تحويل النص الصوتي إلى صيغة رياضية
def improve_speech_text(text):
    if not text:
        return ""
    
    # 1. تحويل الكلمات الشائعة للكسور
    text = text.replace("نصف", "1/2")
    text = text.replace("ربع", "1/4")
    text = text.replace("ثلث", "1/3")
    text = text.replace("ثلثين", "2/3")
    text = text.replace("ثلاثة أرباع", "3/4")
    text = text.replace("خمس", "1/5")
    text = text.replace("سدس", "1/6")
    text = text.replace("سبع", "1/7")
    text = text.replace("ثمن", "1/8")
    text = text.replace("تسع", "1/9")
    text = text.replace("عشر", "1/10")

    # 2. تحويل التعبيرات التي تحتوي على "على" أو "فوق" أو "كسر"
    # مثال: "3 على 4" -> "3/4"
    # مثال: "2 فوق 9" -> "2/9"
    # مثال: "كسر 5 على 6" -> "5/6"
    text = re.sub(r'(\d+)\s*(?:على|فوق|كسر)\s*(\d+)', r'\1/\2', text)
    
    # 3. تحويل الكلمات العربية للأرقام
    text = text.replace("واحد", "1").replace("اثنان", "2").replace("اثنين", "2").replace("ثلاثة", "3").replace("أربعة", "4").replace("خمسة", "5").replace("ستة", "6").replace("سبعة", "7").replace("ثمانية", "8").replace("تسعة", "9").replace("عشرة", "10")
    
    # 4. إزالة أي أحرف غير مفهومة قد تنتج عن الصوت (مثل "أ" و "إ")
    # (اختياري، يمكن تفعيله إذا كانت النتائج مشوشة)
    # text = re.sub(r'[^\w\s\d/+\-×÷=]', '', text)

    return text.strip()

def speech_to_text(audio_path):
    if not audio_path: return ""
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            raw_text = recognizer.recognize_google(audio_data, language="ar-SA")
            # تطبيق التحسين هنا
            improved_text = improve_speech_text(raw_text)
            return improved_text
    except sr.UnknownValueError: return "عذراً، لم أتمكن من فهم الصوت."
    except sr.RequestError: return "عذراً، خدمة التعرف على الصوت غير متاحة."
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
        final_ans = format_text_rtl(current_data.get("final_answer", "تم الانتهاء من الحل."))
        # ✅ قراءة السؤال الأصلي مع الإجابة النهائية
        msg = f"السؤال كان: {original_question}. والإجابة النهائية هي: {final_ans}"
        audio = text_to_speech_edge(msg)
        
        return (
            f"🎉 **اكتمل الحل!**\n\n**السؤال:** {original_question}\n\n**الإجابة النهائية:** {final_ans}",
            gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
            gr.update(visible=True, value=audio), 
            gr.update(visible=False), 
            gr.update(visible=True)
        )
    
    screen = screens[index]
    current_index = index
    current_help_level = 1
    display = format_text_rtl(screen.get("display_text", ""))
    voice = screen.get("voice_script", "")
    audio = text_to_speech_edge(voice)
    opt_updates = get_options_buttons(screen)
    
    return (
        f"📖 {display}",
        opt_updates[0], opt_updates[1], opt_updates[2], opt_updates[3],
        gr.update(visible=True, value=audio), 
        gr.update(visible=True),  
        gr.update(visible=False)  
    )

def process_question(question):
    global current_data, original_question
    if not question or not question.strip() or ".mp3" in question or "/tmp/" in question:
        return "عذراً، لم أستلم سؤالاً صحيحاً. يرجى المحاولة مرة أخرى.", *([gr.update(visible=False)] * 6)
    
    original_question = question  # حفظ السؤال الأصلي
    try:
        raw = ask_deepseek(question, "4")
        cleaned = clean_json(raw)
        
        if not cleaned.startswith("{"):
            return format_text_rtl(cleaned), *([gr.update(visible=False)] * 6)
            
        current_data = json.loads(cleaned)
        return render_screen(0)
    except Exception as e:
        return f"عذراً، حدث خطأ: {str(e)}", *([gr.update(visible=False)] * 6)

def check_answer(choice_index):
    global current_data, current_index, current_help_level
    screens = current_data.get("screens", [])
    if not screens or current_index >= len(screens):
        return "انتهى السؤال.", *([gr.update(visible=False)] * 6)
        
    screen = screens[current_index]
    options = screen.get("options", [])
    
    if options[choice_index].get("is_correct"):
        audio = text_to_speech_edge("أحسنت! إجابة صحيحة.")
        if current_index + 1 >= len(screens):
            return render_screen(current_index + 1)
        else:
            return render_screen(current_index + 1)
    else:
        help_text = format_text_rtl(screen.get(f"help_{current_help_level}", "ولا يهمك، جرّب مرة ثانية."))
        if current_help_level < 5: current_help_level += 1
        audio = text_to_speech_edge("ليس تماما. " + help_text)
        return f"❌ ليس تمامًا. {help_text}", *([gr.update(visible=True)] * 4), gr.update(visible=True, value=audio), gr.update(visible=True)

def use_help():
    global current_data, current_index, current_help_level
    screens = current_data.get("screens", [])
    if not screens or current_index >= len(screens):
        return "لا يوجد سؤال حالي.", gr.update(visible=False)
    help_text = format_text_rtl(screens[current_index].get(f"help_{current_help_level}", "ولا يهمك، جرّب مرة ثانية."))
    if current_help_level < 5: current_help_level += 1
    audio = text_to_speech_edge(help_text)
    return help_text, gr.update(visible=True, value=audio)

def reset_all():
    global current_data, current_index, current_help_level, original_question
    current_data = {}; current_index = 0; current_help_level = 1; original_question = ""
    return (
        None, "", gr.update(visible=False), "",
        gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
        gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)
    )

rtl_css = """
body, .gradio-container { direction: rtl !important; text-align: right !important; font-family: 'Tajawal', sans-serif; }
textarea, input[type="text"], .gr-input, .gr-box { direction: rtl !important; text-align: right !important; }
button { direction: rtl !important; border-radius: 12px !important; font-weight: bold !important; background-color: #f3f4f6 !important; color: #1f2937 !important; outline: none !important; font-size: 22px !important; padding: 15px !important; letter-spacing: 2px !important;}
.gr-audio { display: none !important; }
/* تصغير ارتفاع صندوق التسجيل */
.audio-container, .gr-audio-recorder {
    min-height: 80px !important;
    height: 80px !important;
    padding: 5px !important;
}
"""

with gr.Blocks(title="رفيقك في الرياضيات", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        <div style="text-align: center; line-height: 1.6;">
            <h3 style="margin-bottom: 0;">المملكة العربية السعودية</h3>
            <h4 style="margin: 0;">وزارة التعليم</h4>
            <h5 style="margin: 0;">الإدارة العامة للتعليم بجازان</h5>
            <h5 style="margin: 0; color: #4b5563;">مدرسة أبو الجهوة الابتدائية</h5>
            <p style="margin-top: 10px; font-weight: bold; color: #1d4ed8;">فكرة وتصميم معلم الرياضيات / محمد واصلي</p>
            <hr style="border: 1px solid #e5e7eb; margin: 15px 0;">
        </div>
        """
    )
    
    gr.Markdown("### 🎤 اقرأ السؤال بصوتك (سيتم تحويله إلى نص):")
    
    voice_input = gr.Audio(sources=["microphone"], type="filepath", label="اضغط على المايكروفون واقرأ السؤال، ثم توقف.")
    voice_question_display = gr.Textbox(label="السؤال المستخرج (يرجى التأكد من صحته، يمكنك تعديله)", interactive=True, lines=4)
    confirm_voice_btn = gr.Button("✅ ابدأ حل هذا السؤال", variant="primary", visible=False)

    display = gr.Markdown(label="السؤال")

    with gr.Row():
        opt0 = gr.Button("", visible=False, variant="secondary")
        opt1 = gr.Button("", visible=False, variant="secondary")
    with gr.Row():
        opt2 = gr.Button("", visible=False, variant="secondary")
        opt3 = gr.Button("", visible=False, variant="secondary")

    audio_output = gr.Audio(label="🔊 اسمع", visible=False, autoplay=True) 

    with gr.Row():
        help_btn = gr.Button("🆘 ساعدني", visible=False, variant="secondary")
        new_page_btn = gr.Button("🆕 سؤال جديد (مسح الكل)", visible=False, variant="secondary")

    def process_voice(audio_path):
        text = speech_to_text(audio_path)
        if "خطأ" in text or "عذراً" in text or "لم يتم" in text or ".mp3" in text:
            return text, gr.update(visible=False)
        return text, gr.update(visible=True)

    voice_input.stop_recording(
        fn=process_voice,
        inputs=[voice_input],
        outputs=[voice_question_display, confirm_voice_btn]
    )

    confirm_voice_btn.click(process_question, [voice_question_display], [display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn])
    
    opt0.click(lambda: check_answer(0), None, [display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn])
    opt1.click(lambda: check_answer(1), None, [display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn])
    opt2.click(lambda: check_answer(2), None, [display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn])
    opt3.click(lambda: check_answer(3), None, [display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn])
    
    help_btn.click(use_help, None, [feedback := gr.Markdown(visible=False), audio_output])
    
    new_page_btn.click(
        reset_all, 
        None, 
        [voice_input, voice_question_display, confirm_voice_btn, display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
