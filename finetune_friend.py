from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments

# 1. Загружаем текстовый датасет
dataset = load_dataset("text", data_files={"train": "dialogues.txt"})

# 2. Загружаем токенизатор и модель
# ⚡ Если обучаем с нуля — ставь distilgpt2, если продолжаем — папку чекпоинта
model_name = "friend_model"       # <- тут лежит твой последний чекпоинт
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token  # GPT-2 не имеет pad_token

# 3. Токенизация
def tokenize_fn(example):
    tokens = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=64,
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized = dataset.map(tokenize_fn, batched=True)

# 4. Загружаем модель
model = AutoModelForCausalLM.from_pretrained(model_name)

# 5. Параметры обучения
args = TrainingArguments(
    output_dir="friend_model",      # тут trainer будет писать промежуточные чекпоинты
    learning_rate=5e-5,
    per_device_train_batch_size=2,
    num_train_epochs=6,
    weight_decay=0.01,
    save_total_limit=1,
    logging_steps=10,
)

# 6. Тренер
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    tokenizer=tokenizer,
)

# 7. Запуск обучения
# Если уже есть чекпоинт и нужно продолжить — оставляем resume_from_checkpoint=True
# trainer.train(resume_from_checkpoint=True)

# 8. Финальное сохранение в НОВУЮ папку
# Чтобы избежать ошибки блокировки файлов на Windows
final_dir = "friend_model_final"
model.save_pretrained(final_dir)
tokenizer.save_pretrained(final_dir)

print(f"✅ Финальная модель сохранена в папку: {final_dir}")
