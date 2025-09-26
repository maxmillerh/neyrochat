from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import torch

model_name = "friend_model_final"  # указываем финальную обученную модель
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Ограничение истории
MAX_HISTORY = 3  # помним последние 6 сообщений (3 User + 3 Friend)
dialog_history = []

# Конфиг генерации
gen_config = GenerationConfig(
    do_sample=True,
    top_p=0.9,
    temperature=0.5,
    max_new_tokens=50,
)

def chat_with_friend(user_input):
    # добавляем сообщение пользователя
    dialog_history.append(f"User: {user_input}")
    
    # оставляем только последние MAX_HISTORY сообщений
    recent_history = dialog_history[-MAX_HISTORY:]
    
    # формируем контекст для модели
    context = " ".join(recent_history) + " Friend:"
    
    inputs = tokenizer(context, return_tensors="pt")
    
    output = model.generate(
        **inputs,
        generation_config=gen_config,
        pad_token_id=tokenizer.eos_token_id,
    )
    
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    friend_reply = response.split("Friend:")[-1].strip()
    
    dialog_history.append(f"Friend: {friend_reply}")
    
    return friend_reply

# Чат
print("Начат чат")
while True:
    user_input = input("Я: ")
    if user_input.lower() == "exit":
        break
    reply = chat_with_friend(user_input)
    print(f"Сын: {reply}")
