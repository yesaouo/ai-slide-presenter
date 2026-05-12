from transformers import AutoModelForCausalLM, AutoTokenizer

model_name_or_path = "tencent/HY-MT1.5-1.8B"

tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
model = AutoModelForCausalLM.from_pretrained(
    model_name_or_path,
    device_map="auto"
)

messages = [
    {
        "role": "user",
        # "content": "Translate the following segment into Japanese, without additional explanation.\n\n大家好，我是國立臺灣海洋大學資工所的李宇捷。"
        "content": "Translate the following segment into Chinese, without additional explanation.\n\nHello everyone, I’m Yu-Jie Li, a graduate student in Computer Science and Engineering at National Taiwan Ocean University."
    },
]

input_ids = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt"
).to(model.device)

outputs = model.generate(
    input_ids,
    max_new_tokens=2048,

    # HY-MT 建議參數
    do_sample=True,
    top_k=20,
    top_p=0.6,
    repetition_penalty=1.05,
    temperature=0.7,
)

generated_ids = outputs[0][input_ids.shape[-1]:]

translated_text = tokenizer.decode(
    generated_ids,
    skip_special_tokens=True
).strip()

print(translated_text)


import opencc
converter = opencc.OpenCC('s2twp')
simplified_text = translated_text
traditional_text = converter.convert(simplified_text)
print(traditional_text)