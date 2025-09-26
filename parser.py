import requests
import json
import time

TOKEN = "ваш_токен"
USER_ID = 123456  # id собеседника
FILE = "dialogues.txt"
API_VERSION = "5.131"

def get_all_messages(user_id, token):
    all_messages = []
    offset = 0
    count = 200  # максимум за один запрос

    while True:
        url = "https://api.vk.com/method/messages.getHistory"
        params = {
            "access_token": token,
            "v": API_VERSION,
            "user_id": user_id,
            "count": count,
            "offset": offset,
            "rev": 0
        }
        response = requests.get(url, params=params).json()
        if "response" not in response:
            print("Ошибка:", response)
            break

        items = response["response"]["items"]
        if not items:
            break

        for msg in reversed(items):  # чтобы идти от старых к новым
            sender = "User" if msg["from_id"] == user_id else "Friend"
            text = msg.get("text", "")

            # добавляем стикеры
            if "attachments" in msg:
                for attach in msg["attachments"]:
                    if attach["type"] == "sticker":
                        text += f" [sticker:{attach['sticker']['sticker_id']}]"
                    elif attach["type"] == "photo":
                        text += f" [photo:{attach['photo']['id']}]"
                    elif attach["type"] == "doc":
                        text += f" [doc:{attach['doc']['id']}]"

            all_messages.append(f"{sender}: {text}")

        offset += count
        time.sleep(0.4)  # чтобы не забанили API

    return all_messages

messages = get_all_messages(USER_ID, TOKEN)

with open(FILE, "w", encoding="utf-8") as f:
    for m in messages:
        f.write(m + "\n")

print(f"Сохранили {len(messages)} сообщений в {FILE}")
