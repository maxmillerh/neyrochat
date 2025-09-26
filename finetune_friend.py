from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments

# Загрузка данных для обучения
dataset = load_dataset("text", data_files={"train": "dialogues.txt"})

# Загрузка токинизатора и модели
model_name = "distilgpt2"  #выбор модели
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token  

# Токенизация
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

# Загружаем модель
model = AutoModelForCausalLM.from_pretrained(model_name)

# Параметры обучения
args = TrainingArguments(
    output_dir="friend_model",
    learning_rate=5e-5, # Скорорость обучения
    per_device_train_batch_size=2,
    num_train_epochs=6, #Кол-во эпох обучения
    weight_decay=0.01,
    save_total_limit=1,
    logging_steps=10,
)

# Тренер
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    tokenizer=tokenizer,
)

# Запуск обучения
# Если уже есть чекпоинт и нужно продолжить — resume_from_checkpoint=True
trainer.train()

# Сохранение обученной модели
trainer.save_model("friend_model")


