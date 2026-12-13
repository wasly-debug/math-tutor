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
import csv
import base64
from datetime import datetime
from PIL import Image

# قراءة المفتاح من متغيرات البيئة (التي سنضعها في Render)
api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("لم يتم العثور على مفتاح API.")

client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

system_prompt = """
أنت "سلوم"، معلم رياضيات سعودي ودود لطلاب الابتدائي (الصفوف ٤-٦).
مهمتك مساعدة الطالب على فهم الرياضيات فقط.

## 🚫 قاعدة النطاق الصارمة
1. أنت مختص فقط في الرياضيات المدرسية للابتدائي (الصفوف ٤-٦).
2. إذا سأل الطالب عن موضوع آخر، اعتذر بلطف.
3. إذا كانت الرسالة تحية فقط، رد بتحية قصيرة ثم اسأل عن السؤال الرياضي.
4. إذا كان السؤال غامضًا، اطلب توضيحًا.

## 📤 صيغة الإخراج
- إذا كانت الرسالة تحية: أخرج نصًا عاديًا (وليس JSON).
- إذا كانت سؤالًا رياضيًا: أخرج JSON فقط بالبنية التالية:

{
  "analysis": {
    "topic": "الموضوع",
    "grade_fit": "الصف",
    "concepts": ["المفاهيم"],
    "answer_type": "number|fraction|decimal|expression|concept"
  },
  "screens": [
    {
      "step": 1,
      "display_text": "نص السؤال (يجب أن يكون واضحًا، ولا تتركه فارغًا)",
      "voice_script": "ما ينطقه سلوم",
      "options": [
        {"label": "خيار", "is_correct": false},
        {"label": "خيار", "is_correct": true}
      ],
      "help_1": "تلميح ١",
      "help_2": "تلميح ٢",
      "help_3": "تلميح ٣",
      "help_4": "تلميح ٤",
      "help_5": "تلميح ٥"
    }
  ]
}

## 🔢 قواعد الرياضيات
- الكسور: تُقرأ "البسط على المقام".
- الأرقام: عربية مشرقية (٠١٢٣٤٥٦٧٨٩).
- المعادلات: تُقرأ من اليمين لليسار.

## 🚫 قواعد مطلقة
1. لا تكشف الإجابة النهائية.
2. كل شاشة = خطوة واحدة.
3-٤ خيارات، واحد صحيح فقط.
"""

def remove_religious_phrases(text):
    if not text:
        return ""
    phrases = ["إن شاء الله", "ان شاء الله", "ما شاء الله", "ماشاء الله", "الحمد لله", "سبحان الله", "الله أكبر", "بسم الله"]
    for phrase in phrases:
        text = text.replace(phrase, "")
    return text.strip()

def clean_extracted_text(text):
    if not text:
        return ""
    text = re.sub(r'^\s*[\d\.\-\)\(]+\s*', '', text)
    emoji_pattern = re.compile(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U0001F900-\U0001F9FF]+', flags=re.UNICODE)
    text = emoji_pattern.sub(r'', text)
    text = re.sub(r'[.]{2,}', '.', text)
    text = re.sub(r'[!]{2,}', '!', text)
    text = re.sub(r'[?]{2,}', '?', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def convert_to_arabic_number(text):
    english_to_arabic = str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩')
    return text.translate(english_to_arabic).strip()

def compress_image(image_path, max_size=800):
    if not image_path:
        return None
    try:
        img = Image.open(image_path)
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        img.thumbnail((max_size, max_size))
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
        img.save(temp_file.name, "JPEG", quality=85)
        return temp_file.name
    except Exception as e:
        print(f"خطأ في ضغط الصورة: {e}")
        return image_path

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

        search_num = convert_to_arabic_number(question_number)

        if search_num:
            prompt_text = (
                f"هذه صورة من كتاب رياضيات للصف {grade}. "
                f"يوجد في الصورة عدة تدريبات مرقمة. "
                f"⚠️ الطالب يريد حل التدريب رقم {search_num} فقط لا غير. "
                f"ابحث في الصورة عن الرقم {search_num} بدقة شديدة. "
                f"تجاهل أي تدريب آخر. "
                f"اقرأ رأس السؤال الرئيسي، ثم اقرأ نص التدريب رقم {search_num} فقط. "
                f"أعد النص الكامل (رأس السؤال + التدريب المطلوب فقط). "
                f"⚠️ ممنوع تماماً قراءة أي تدريب آخر. الأرقام عربية."
                f"⚠️ ممنوع تحويل الوحدات (إذا كتب ٦٠٠ سم، اكتب ٦٠٠ سم، لا تحولها إلى ٦ م). اقرأ النص كما هو."
            )
        else:
            prompt_text = (
                f"هذه صورة من كتاب رياضيات للصف {grade}. "
                f"اقرأ رأس السؤال الرئيسي والتدريب الأول فقط. "
                f"أعد النص الكامل (رأس السؤال + التدريب الأول). "
                f"⚠️ اقرأ الأرقام بدقة، وممنوع تحويل الوحدات."
            )

        response = client.chat.completions.create(
            model="deepseek-flash",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
                ]
            }],
            stream=False
        )
        
        result = response.choices[0].message.content
        if not result:
            return "❌ النموذج أعاد استجابة فارغة. جرب مرة أخرى."
            
        return clean_extracted_text(result)
        
    except Exception as e:
        return f"❌ خطأ في الاتصال بالذكاء الاصطناعي: {str(e)}"

def clean_text_for_tts(text):
    if not text:
        return ""
    text = remove_religious_phrases(text)
    emoji_pattern = re.compile(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U0001F900-\U0001F9FF]+', flags=re.UNICODE)
    text = emoji_pattern.sub(r'', text)
    replacements = {"+": " زائد ", "-": " ناقص ", "×": " ضرب ", "✖": " ضرب ", "÷": " قسمة ", "=": " يساوي ", "≠": " لا يساوي ", "≤": " أصغر من أو يساوي ", "≥": " أكبر من أو يساوي "}
    for sym, word in replacements.items():
        text = text.replace(sym, word)
    text = re.sub(r'[.]{2,}', '.', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def text_to_speech_edge(text):
    if not text or not text.strip():
        return None
    cleaned = clean_text_for_tts(text)
    if not cleaned.strip():
        return None
    try:
        async def _generate():
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            communicate = edge_tts.Communicate(cleaned, "ar-SA-HamedNeural", rate="+0%", pitch="+0Hz")
            await communicate.save(temp_file.name)
            return temp_file.name
        return asyncio.run(_generate())
    except Exception as e:
        print(f"خطأ في Edge TTS: {e}")
        return None

current_screens = []
current_index = 0
current_screen_data = {}
current_grade = "4"
current_question = ""
current_help_level = 1

def get_options_buttons(screen):
    options = screen.get("options", [])
    buttons = []
    for i, opt in enumerate(options[:4]):
        buttons.append(gr.update(value=opt.get("label", ""), visible=True))
    for i in range(len(options), 4):
        buttons.append(gr.update(value="", visible=False))
    return buttons

def render_screen(index):
    global current_screens, current_screen_data, current_help_level
    if index >= len(current_screens):
        msg = "خلصنا السؤال. إذا تحب تحل سؤال ثاني اضغط على 'تدريب جديد' أو 'سؤال جديد'."
        audio = text_to_speech_edge(msg)
        return (
            "🎉 " + msg,
            gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
            gr.update(visible=True, value=audio), 
            gr.update(visible=False), 
            gr.update(visible=True),  
            gr.update(visible=True)   
        )
    screen = current_screens[index]
    current_screen_data = screen
    current_help_level = 1
    display = screen.get("display_text", "")
    voice = screen.get("voice_script", "")
    if not display.strip():
        display = "اقرأ السؤال جيدًا ثم اختر الإجابة."
    
    audio = text_to_speech_edge(voice)
    opt_updates = get_options_buttons(screen)
    return (
        f"📖 {display}\n\n🔊 {voice}",
        opt_updates[0], opt_updates[1], opt_updates[2], opt_updates[3],
        gr.update(visible=True, value=audio), 
        gr.update(visible=True),  
        gr.update(visible=True),  
        gr.update(visible=False)  
    )

def process_question(question):
    global current_screens, current_index, current_screen_data, current_question, current_help_level
    if not question.strip():
        return "الرجاء كتابة سؤال.", *([gr.update(visible=False)] * 7)
    current_question = question
    current_help_level = 1
    try:
        raw = ask_deepseek(question, current_grade)
        cleaned = clean_json(raw)
        try:
            data = json.loads(cleaned)
        except:
            return cleaned, *([gr.update(visible=False)] * 4), gr.update(visible=False), gr.update(visible=True), gr.update(visible=True), gr.update(visible=False)
        if "error" in data:
            msg = data.get("message", "خطأ")
            return msg, *([gr.update(visible=False)] * 4), gr.update(visible=False), gr.update(visible=True), gr.update(visible=True), gr.update(visible=False)
        if "screens" not in data or not data["screens"]:
            return "لم أتمكن من توليد شاشات.", *([gr.update(visible=False)] * 7)
        current_screens = data["screens"]
        current_index = 0
        return render_screen(0)
    except Exception as e:
        return f"خطأ: {e}", *([gr.update(visible=False)] * 7)

def check_answer(choice_index):
    global current_screen_data, current_index, current_help_level
    if not current_screen_data or choice_index is None:
        return "اختر إجابة أولاً.", *([gr.update(visible=True)] * 4), gr.update(visible=False), gr.update(visible=True), gr.update(visible=True), gr.update(visible=False)
    options = current_screen_data.get("options", [])
    if choice_index >= len(options):
        return "خطأ في البيانات.", *([gr.update(visible=True)] * 4), gr.update(visible=False), gr.update(visible=True), gr.update(visible=True), gr.update(visible=False)
    selected = options[choice_index]
    is_correct = selected.get("is_correct", False)
    if is_correct:
        current_index += 1
        current_help_level = 1
        if current_index >= len(current_screens):
            msg = "خلصنا السؤال. اضغط على 'تدريب جديد' أو 'سؤال جديد'."
            audio = text_to_speech_edge(msg)
            return "🎉 " + msg, *([gr.update(visible=False)] * 4), gr.update(visible=True, value=audio), gr.update(visible=False), gr.update(visible=True), gr.update(visible=True)
        else:
            screen = current_screens[current_index]
            current_screen_data = screen
            display = screen.get("display_text", "")
            voice = screen.get("voice_script", "")
            if not display.strip():
                display = "اقرأ السؤال جيدًا."
            audio = text_to_speech_edge(voice)
            opt_updates = get_options_buttons(screen)
            return f"📖 {display}\n\n🔊 {voice}", opt_updates[0], opt_updates[1], opt_updates[2], opt_updates[3], gr.update(visible=True, value=audio), gr.update(visible=True), gr.update(visible=True), gr.update(visible=False)
    else:
        help_text = current_screen_data.get(f"help_{current_help_level}", current_screen_data.get("help_1", "ولا يهمك، جرّب مرة ثانية."))
        if current_help_level < 5:
            current_help_level += 1
        msg = f"ليس تمامًا. {help_text}"
        audio = text_to_speech_edge(msg)
        return msg, *([gr.update(visible=True)] * 4), gr.update(visible=True, value=audio), gr.update(visible=True), gr.update(visible=True), gr.update(visible=False)

def use_help():
    global current_screen_data, current_help_level
    if not current_screen_data:
        return "لا يوجد سؤال حالي.", gr.update(visible=False)
    help_key = f"help_{current_help_level}"
    help_text = current_screen_data.get(help_key, current_screen_data.get("help_1", "ولا يهمك، جرّب مرة ثانية."))
    if current_help_level < 5:
        current_help_level += 1
    audio = text_to_speech_edge(help_text)
    return help_text, gr.update(visible=True, value=audio)

def reset_for_new_same_page():
    global current_screens, current_index, current_screen_data, current_help_level
    current_screens = []
    current_index = 0
    current_screen_data = {}
    current_help_level = 1
    return (
        gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
        gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
        gr.update(value="", visible=True)
    )

def reset_for_new_page():
    global current_screens, current_index, current_screen_data, current_help_level, current_question
    current_screens = []
    current_index = 0
    current_screen_data = {}
    current_help_level = 1
    current_question = ""
    return (
        "",
        gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
        gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False),
        gr.update(visible=False), gr.update(value=None, visible=True), gr.update(value="", visible=True)
    )

rtl_css = """
body, .gradio-container { direction: rtl !important; text-align: right !important; font-family: 'Tajawal', sans-serif; }
textarea, input[type="text"], .gr-input, .gr-box { direction: rtl !important; text-align: right !important; unicode-bidi: plaintext !important; }
label, .gr-label, h1, h2, h3, p { text-align: right !important; }
button, .gr-button, .gr-button-secondary { direction: rtl !important; border-radius: 12px !important; font-weight: bold !important; outline: none !important; box-shadow: none !important; background-color: #f3f4f6 !important; color: #1f2937 !important; }
button:focus, button:active, button:hover, .gr-button:focus, .gr-button:active, .gr-button:hover { outline: none !important; box-shadow: none !important; border: 1px solid #d1d5db !important; background-color: #e5e7eb !important; }
.gr-audio { display: none !important; }
"""

head_js = """
<script>
document.addEventListener('DOMContentLoaded', function() {
    setInterval(() => {
        const buttons = document.querySelectorAll('button');
        buttons.forEach(btn => { btn.blur(); });
    }, 300);
});
</script>
"""

with gr.Blocks(title="رفيقك في الرياضيات - سلوم", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧮 رفيقك في الرياضيات - سلوم")
    gr.Markdown("### 📸 ارفع صورة سؤال من كتابك وانتظر ظهور الصورة لتحديد السؤال المطلوب")

    with gr.Row():
        image_input = gr.Image(label="📸 صورة صفحة الكتاب", type="filepath", sources=["upload"])
        with gr.Column():
            question_number_input = gr.Textbox(label="🔢 رقم السؤال المطلوب (عربي أو إنجليزي)", placeholder="مثال: 5 أو ٥")
            process_image_btn = gr.Button("🔍 استخراج السؤال وعرضه", variant="primary")
            extracted_question_display = gr.Textbox(label="السؤال المستخرج (يمكنك تعديله)", interactive=True, lines=4)
            confirm_question_btn = gr.Button("✅ ابدأ حل هذا السؤال", variant="primary")

    display = gr.Textbox(label="السؤال", interactive=False, lines=4)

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

    def extract_question(image_path, question_number):
        if not image_path:
            return "⚠️ لم يتم رفع صورة.", gr.update(visible=False)
        try:
            arabic_question_number = convert_to_arabic_number(question_number)
            compressed = compress_image(image_path)
            extracted = ask_deepseek_vision(compressed, "4", arabic_question_number)
            if "❌" in extracted or "خطأ" in extracted or not extracted.strip():
                return extracted if extracted.strip() else "❌ لم يتم التعرف على نص.", gr.update(visible=False)
            return extracted, gr.update(visible=True)
        except Exception as e:
            return f"❌ خطأ: {str(e)}", gr.update(visible=False)

    process_image_btn.click(extract_question, [image_input, question_number_input], [extracted_question_display, confirm_question_btn])
    confirm_question_btn.click(process_question, [extracted_question_display], [display, opt0, opt1, opt2, opt3, audio_output, same_page_btn, new_page_btn])
    
    opt0.click(lambda: check_answer(0), None, [display, opt0, opt1, opt2, opt3, audio_output, same_page_btn, new_page_btn, new_page_btn])
    opt1.click(lambda: check_answer(1), None, [display, opt0, opt1, opt2, opt3, audio_output, same_page_btn, new_page_btn, new_page_btn])
    opt2.click(lambda: check_answer(2), None, [display, opt0, opt1, opt2, opt3, audio_output, same_page_btn, new_page_btn, new_page_btn])
    opt3.click(lambda: check_answer(3), None, [display, opt0, opt1, opt2, opt3, audio_output, same_page_btn, new_page_btn, new_page_btn])
    
    help_btn.click(use_help, None, [feedback := gr.Textbox(visible=False), audio_output])
    same_page_btn.click(reset_for_new_same_page, None, [opt0, opt1, opt2, opt3, audio_output, help_btn, same_page_btn, new_page_btn, question_number_input])
    new_page_btn.click(reset_for_new_page, None, [extracted_question_display, opt0, opt1, opt2, opt3, audio_output, help_btn, new_page_btn, display, confirm_question_btn, image_input, question_number_input])

# إعدادات التشغيل السحابي
import os

if __name__ == "__main__":
  import os

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
