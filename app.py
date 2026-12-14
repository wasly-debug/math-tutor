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
import base64
from PIL import Image
import speech_recognition as sr

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("لم يتم العثور على مفتاح API. تأكد من إعداداته في Render.")

client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

# --- الـ Prompt المعدل لتبسيط الشرح ---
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
1. **الكسور**: اكتبها بالشكل العادي (مثل 3/4). ممنوع تماماً استخدام رموز LaTeX مثل \[ \] أو \frac.
2. **الشرح**: اجعل الشرح بسيطاً جداً ومناسباً لطالب الابتدائي. استخدم كلمات مثل "نضرب" و"نجمع" و"يساوي" بدلاً من الرموز المعقدة.
3. **المقارنة**: إذا كان السؤال يقارن بين كسرين، اكتبهما بالترتيب الذي يظهران به في الصورة (الكسر الأيمن أولاً ثم الأيسر)، وضع بينهما علامة ( < ) أو ( > ) أو ( = ) مع مسافات واضحة.
   مثال: ( ٣/٤ )  <  ( ٥/٦ )
4. **الأرقام**: عربية مشرقية حصراً (٠١٢٣٤٥٦٧٨٩).
"""

# --- دوال التنظيف والتحويل ---
def force_arabic_numbers(text):
    if not isinstance(text, str): return text
    return text.translate(str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩'))

def format_text_rtl(text):
    if not isinstance(text, str): return text
    text = force_arabic_numbers(text)
    # إزالة أي رموز LaTeX متبقية وتنظيف النص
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

def ask_deepseek_vision(image_path, grade="4", question_number=""):
    try:
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")

        search_num = question_number.translate(str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩')).strip()
        prompt_text = f"هذه صورة من كتاب رياضيات للصف {grade}. "
        if search_num:
            prompt_text += (
                f"⚠️ ابحث في الصورة بدقة عن السؤال رقم {search_num} فقط. "
                f"تجاهل أي رقم آخر. اقرأ الكسور والأرقام كما هي. "
                f"أعد النص الكامل للسؤال فقط دون رقمه."
            )
        
        response = client.chat.completions.create(
            model="deepseek-flash",
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
            ]}],
            stream=False
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"❌ خطأ: {str(e)}"

def compress_image(image_path):
    if not image_path: return None
    try:
        img_path = image_path if isinstance(image_path, str) else image_path.name
        img = Image.open(img_path)
        if img.mode in ("RGBA", "P"): img = img.convert("RGB")
        img.thumbnail((1200, 1200))
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
        img.save(temp_file.name, "JPEG", quality=95)
        return temp_file.name
    except: return None

def clean_text_for_tts(text):
    text = re.sub(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U0001F900-\U0001F9FF]+', '', text)
    text = force_arabic_numbers(text)
    text = re.sub(r'\\\[|\\\]|\\frac|\\times|\\div', '', text) # تنظيف إضافي
    text = text.replace("1/2", "نصف").replace("1/4", "ربع").replace("3/4", "ثلاثة أرباع")
    text = text.replace("مقابل", " مقارنة بـ ")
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

# --- دالة تحويل الصوت إلى نص ---
def speech_to_text(audio_path):
    if not audio_path:
        return "لم يتم تسجيل صوت."
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data, language="ar-SA")
            return text
    except sr.UnknownValueError:
        return "عذراً، لم أتمكن من فهم الصوت. حاول مرة أخرى."
    except sr.RequestError:
        return "عذراً، خدمة التعرف على الصوت غير متاحة حالياً."
    except Exception as e:
        return f"خطأ: {str(e)}"

current_data = {}
current_index = 0
current_help_level = 1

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
    global current_data, current_index, current_help_level
    screens = current_data.get("screens", [])
    
    if index >= len(screens):
        final_ans = format_text_rtl(current_data.get("final_answer", "تم الانتهاء من الحل."))
        msg = f"الإجابة النهائية هي: {final_ans}"
        audio = text_to_speech_edge(msg)
        return (
            f"🎉 **اكتمل الحل!**\n\n**الإجابة النهائية:** {final_ans}",
            gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
            gr.update(visible=True, value=audio), 
            gr.update(visible=False), 
            gr.update(visible=True),  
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
        gr.update(visible=True),  
        gr.update(visible=False)  
    )

# ✅ إضافة تنظيف المدخلات قبل إرسالها للذكاء الاصطناعي
def process_question(question):
    global current_data
    # التحقق من أن النص ليس مسار ملف أو نص فارغ
    if not question or not question.strip() or ".mp3" in question or "/tmp/" in question:
        return "عذراً، لم أستلم سؤالاً صحيحاً. الرجاء المحاولة مرة أخرى.", *([gr.update(visible=False)] * 7)
    
    try:
        raw = ask_deepseek(question, "4")
        cleaned = clean_json(raw)
        
        if not cleaned.startswith("{"):
            return format_text_rtl(cleaned), *([gr.update(visible=False)] * 4), gr.update(visible=False), gr.update(visible=True), gr.update(visible=True), gr.update(visible=False)
            
        current_data = json.loads(cleaned)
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
    
    if options[choice_index].get("is_correct"):
        audio = text_to_speech_edge("أحسنت! إجابة صحيحة.")
        if current_index + 1 >= len(screens):
            final_ans = format_text_rtl(current_data.get("final_answer", ""))
            return (
                f"🎉 **اكتمل الحل!**\n\n**الإجابة النهائية:** {final_ans}",
                gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
                gr.update(visible=True, value=audio),
                gr.update(visible=False), 
                gr.update(visible=True),  
                gr.update(visible=True)   
            )
        else:
            return render_screen(current_index + 1)
    else:
        help_text = format_text_rtl(screen.get(f"help_{current_help_level}", "ولا يهمك، جرّب مرة ثانية."))
        if current_help_level < 5: current_help_level += 1
        audio = text_to_speech_edge("ليس تماما. " + help_text)
        return f"❌ ليس تمامًا. {help_text}", *([gr.update(visible=True)] * 4), gr.update(visible=True, value=audio), gr.update(visible=True), gr.update(visible=True), gr.update(visible=False)

def use_help():
    global current_data, current_index, current_help_level
    screens = current_data.get("screens", [])
    if not screens or current_index >= len(screens):
        return "لا يوجد سؤال حالي.", gr.update(visible=False)
    help_text = format_text_rtl(screens[current_index].get(f"help_{current_help_level}", "ولا يهمك، جرّب مرة ثانية."))
    if current_help_level < 5: current_help_level += 1
    audio = text_to_speech_edge(help_text)
    return help_text, gr.update(visible=True, value=audio)

def reset_for_new_same_page():
    global current_data, current_index, current_help_level
    current_data = {}; current_index = 0; current_help_level = 1
    return (gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(value="", visible=True))

def reset_for_new_page():
    global current_data, current_index, current_help_level
    current_data = {}; current_index = 0; current_help_level = 1
    return ("", gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(value=None, visible=True), gr.update(value="", visible=True))

rtl_css = """
body, .gradio-container { direction: rtl !important; text-align: right !important; font-family: 'Tajawal', sans-serif; }
textarea, input[type="text"], .gr-input, .gr-box { direction: rtl !important; text-align: right !important; }
button { direction: rtl !important; border-radius: 12px !important; font-weight: bold !important; background-color: #f3f4f6 !important; color: #1f2937 !important; outline: none !important; font-size: 22px !important; padding: 15px !important; letter-spacing: 2px !important;}
.gr-audio { display: none !important; }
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
    
    # --- قسم اختيار طريقة الإدخال ---
    gr.Markdown("### 🔘 كيف تفضل إدخال السؤال؟")
    with gr.Row():
        mode_voice_btn = gr.Button("🎤 إدخال صوتي", variant="primary")
        mode_image_btn = gr.Button("📸 رفع صورة", variant="secondary")

    # --- قسم الإدخال الصوتي (مخفي افتراضياً) ---
    with gr.Column(visible=False) as voice_section:
        gr.Markdown("### 🎤 اقرأ السؤال بصوتك (سيتم تحويله وحله تلقائياً):")
        voice_input = gr.Audio(sources=["microphone"], type="filepath", label="اضغط على المايكروفون واقرأ السؤال، ثم توقف.")

    # --- قسم إدخال الصورة (مخفي افتراضياً) ---
    with gr.Column(visible=False) as image_section:
        gr.Markdown("### 📸 ارفع صورة سؤال من كتابك:")
        with gr.Row():
            image_input = gr.Image(label="📸 صورة صفحة الكتاب", type="filepath", sources=["upload"])
            with gr.Column():
                question_number_input = gr.Textbox(label="🔢 رقم السؤال المطلوب (عربي أو إنجليزي)", placeholder="مثال: 5 أو ٥")
                process_image_btn = gr.Button("🔍 استخراج السؤال وعرضه", variant="primary")
                extracted_question_display = gr.Textbox(label="السؤال المستخرج (يرجى التأكد من صحته، يمكنك تعديله)", interactive=True, lines=4)
                confirm_question_btn = gr.Button("✅ ابدأ حل هذا السؤال", variant="primary")

    # --- شاشة عرض السؤال والخيارات (تظهر بعد الإدخال) ---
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
        same_page_btn = gr.Button("🔄 تدريب جديد (نفس الصفحة)", visible=False, variant="secondary")
        new_page_btn = gr.Button("🆕 سؤال جديد (صفحة أخرى)", visible=False, variant="secondary")

    # --- دوال التحكم في الإدخال ---
    def show_voice():
        return gr.update(visible=True), gr.update(visible=False)

    def show_image():
        return gr.update(visible=False), gr.update(visible=True)

    mode_voice_btn.click(show_voice, None, [voice_section, image_section])
    mode_image_btn.click(show_image, None, [voice_section, image_section])

    def process_voice(audio_path):
        text = speech_to_text(audio_path)
        # التحقق من أن النص ليس مسار ملف
        if "خطأ" in text or "عذراً" in text or "لم يتم" in text or ".mp3" in text:
            return text, *([gr.update(visible=False)] * 7)
        return text, *process_question(text)[1:]

    voice_input.stop_recording(
        fn=process_voice,
        inputs=[voice_input],
        outputs=[extracted_question_display, display, opt0, opt1, opt2, opt3, audio_output, same_page_btn, new_page_btn]
    )

    def extract_question(image_path, question_number):
        if not image_path: return "⚠️ لم يتم رفع صورة.", gr.update(visible=False)
        try:
            img_path = image_path if isinstance(image_path, str) else image_path.name
            compressed = compress_image(img_path)
            extracted = ask_deepseek_vision(compressed, "4", question_number)
            if "❌" in extracted or "خطأ" in extracted: return extracted, gr.update(visible=False)
            return extracted, gr.update(visible=True)
        except Exception as e:
            return f"❌ خطأ: {str(e)}", gr.update(visible=False)

    process_image_btn.click(extract_question, [image_input, question_number_input], [extracted_question_display, confirm_question_btn])
    confirm_question_btn.click(process_question, [extracted_question_display], [display, opt0, opt1, opt2, opt3, audio_output, same_page_btn, new_page_btn])
    
    opt0.click(lambda: check_answer(0), None, [display, opt0, opt1, opt2, opt3, audio_output, same_page_btn, new_page_btn])
    opt1.click(lambda: check_answer(1), None, [display, opt0, opt1, opt2, opt3, audio_output, same_page_btn, new_page_btn])
    opt2.click(lambda: check_answer(2), None, [display, opt0, opt1, opt2, opt3, audio_output, same_page_btn, new_page_btn])
    opt3.click(lambda: check_answer(3), None, [display, opt0, opt1, opt2, opt3, audio_output, same_page_btn, new_page_btn])
    
    help_btn.click(use_help, None, [feedback := gr.Markdown(visible=False), audio_output])
    same_page_btn.click(reset_for_new_same_page, None, [opt0, opt1, opt2, opt3, audio_output, help_btn, same_page_btn, new_page_btn, question_number_input])
    new_page_btn.click(reset_for_new_page, None, [extracted_question_display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn, display, confirm_question_btn, image_input, question_number_input])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
