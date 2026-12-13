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

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("لم يتم العثور على مفتاح API. تأكد من إعداداته في Render.")

client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

# --- الـ Prompt المعدل ---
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
1. **الكسور**: اكتبها بالشكل العادي (مثل 3/4). 
2. **المقارنة**: إذا كان السؤال يقارن بين كسرين، اكتبهما بالترتيب الذي يظهران به في الصورة (الكسر الأيمن أولاً ثم الأيسر)، وضع بينهما علامة ( < ) أو ( > ) أو ( = ) مع مسافات واضحة.
   مثال: ( ٣/٤ )  <  ( ٥/٦ )
3. **الأرقام**: عربية مشرقية حصراً (٠١٢٣٤٥٦٧٨٩).
"""

# --- دوال التنظيف والتحويل ---
def force_arabic_numbers(text):
    if not isinstance(text, str): return text
    return text.translate(str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩'))

def format_text_rtl(text):
    if not isinstance(text, str): return text
    text = force_arabic_numbers(text)
    # إضافة مسافات غير مرئية حول علامات المقارنة لمنع المتصفح من قلب الترتيب
    text = text.replace(">", "\u200f   >   \u200f").replace("<", "\u200f   <   \u200f").replace("=", "\u200f   =   \u200f")
    # إضافة مسافات داخل الأقواس لتبرز الكسور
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
    # نطق الكسور بالترتيب (من اليمين لليسار في حالة المقارنة)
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

def process_question(question):
    global current_data
    if not question.strip():
        return "الرجاء كتابة سؤال.", *([gr.update(visible=False)] * 7)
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
        # التعزيز الصوتي
        audio = text_to_speech_edge("أحسنت! إجابة صحيحة.")
        
        # إذا كانت هذه آخر خطوة، أظهر شاشة النهاية مع الصوت
        if current_index + 1 >= len(screens):
            final_ans = format_text_rtl(current_data.get("final_answer", ""))
            return (
                f"🎉 **اكتمل الحل!**\n\n**الإجابة النهائية:** {final_ans}",
                gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
                gr.update(visible=True, value=audio), # تشغيل صوت "أحسنت"
                gr.update(visible=False), 
                gr.update(visible=True),  
                gr.update(visible=True)   
            )
        else:
            # الانتقال للخطوة التالية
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
    gr.Mark
