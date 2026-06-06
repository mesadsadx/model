"""
train_local_model.py
====================
Дообучение (fine-tune) wav2vec2-base на задаче детекции ИИ-синтеза речи.

ПОДДЕРЖИВАЕМЫЕ ДАТАСЕТЫ
------------------------
1. FakeOrReal (Hugging Face, скачивается автоматически, ~2 ГБ):
      python train_local_model.py --dataset fakeorreal

2. ASVspoof 2019 LA (нужно скачать вручную с https://datashare.ed.ac.uk/handle/10283/3336):
      python train_local_model.py --dataset asvspoof --asvspoof_dir /path/to/LA

3. Ваши собственные файлы (папки real/ и fake/):
      python train_local_model.py --dataset custom \
             --custom_real /path/to/real_voices \
             --custom_fake /path/to/tts_voices

4. Смешанный (рекомендуется — максимальное качество):
      python train_local_model.py --dataset mixed \
             --custom_real ./my_voices/real \
             --custom_fake ./my_voices/fake

РЕЗУЛЬТАТ
---------
Сохраняется папка  local_deepfake_model/  рядом со скриптом.
Её нужно положить рядом с programma.py.

СИСТЕМНЫЕ ТРЕБОВАНИЯ
--------------------
CPU:  ~4–8 ч на 10 000 образцов
GPU:  ~30–60 мин (CUDA)
RAM:  ≥ 8 ГБ
Диск: ~5 ГБ (датасет + модель)

УСТАНОВКА ЗАВИСИМОСТЕЙ
----------------------
pip install transformers datasets torch torchaudio accelerate librosa soundfile
"""

import argparse
import os
import random
import glob
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    Wav2Vec2ForSequenceClassification,
    Wav2Vec2FeatureExtractor,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import accuracy_score, f1_score, classification_report

# ── Константы ─────────────────────────────────────────────────────────────────
BASE_MODEL   = "facebook/wav2vec2-base"   # стартовые веса ~360 МБ
TARGET_SR    = 16_000                     # wav2vec2 требует 16 кГц
MAX_DURATION = 6.0                        # секунд (обрезаем длинные записи)
OUTPUT_DIR   = "local_deepfake_model"
LABEL2ID     = {"real": 0, "fake": 1}
ID2LABEL     = {0: "real", 1: "fake"}


# ─────────────────────────────────────────────────────────────────────────────
#  Загрузка/подготовка данных
# ─────────────────────────────────────────────────────────────────────────────

def load_audio(path: str) -> np.ndarray | None:
    """Загружает аудиофайл, ресемплирует до 16 кГц, обрезает до MAX_DURATION."""
    try:
        y, sr = librosa.load(path, sr=TARGET_SR, mono=True,
                             duration=MAX_DURATION)
        return y.astype(np.float32)
    except Exception as e:
        print(f"  [пропущен] {path}: {e}")
        return None


def collect_custom(real_dir: str, fake_dir: str) -> list[dict]:
    """Собирает образцы из пользовательских папок real/ и fake/."""
    samples = []
    exts = ("*.wav", "*.mp3", "*.ogg", "*.flac", "*.m4a")

    for label, folder in (("real", real_dir), ("fake", fake_dir)):
        if not folder or not os.path.isdir(folder):
            print(f"  [предупреждение] папка не найдена: {folder}")
            continue
        files = []
        for ext in exts:
            files += glob.glob(os.path.join(folder, "**", ext), recursive=True)
        print(f"  {label}: найдено {len(files)} файлов в {folder}")
        for f in files:
            samples.append({"path": f, "label": LABEL2ID[label]})

    return samples


def collect_asvspoof(asvspoof_dir: str) -> list[dict]:
    """
    Парсит ASVspoof 2019 LA.
    Структура: LA/ASVspoof2019_LA_cm_protocols/ содержит .txt протоколы.
    """
    samples = []
    data_dir = Path(asvspoof_dir)

    for split in ("train", "dev"):
        proto_path = (data_dir / "ASVspoof2019_LA_cm_protocols" /
                      f"ASVspoof2019.LA.cm.{split}.trl.txt")
        flac_dir = data_dir / f"ASVspoof2019_LA_{split}" / "flac"

        if not proto_path.exists():
            print(f"  [предупреждение] не найден протокол: {proto_path}")
            continue
        if not flac_dir.exists():
            print(f"  [предупреждение] не найдена папка: {flac_dir}")
            continue

        with open(proto_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                utt_id = parts[1]           # ID файла
                is_bonafide = parts[4]       # "bonafide" или "spoof"
                label = 0 if is_bonafide == "bonafide" else 1
                fpath = flac_dir / f"{utt_id}.flac"
                if fpath.exists():
                    samples.append({"path": str(fpath), "label": label})

    print(f"  ASVspoof: {sum(s['label']==0 for s in samples)} живых, "
          f"{sum(s['label']==1 for s in samples)} синтезированных")
    return samples


def collect_fakeorreal() -> list[dict]:
    """Скачивает FakeOrReal с Hugging Face и конвертирует в список образцов."""
    try:
        from datasets import load_dataset, Audio
    except ImportError:
        raise ImportError("pip install datasets")

    print("  Загрузка FakeOrReal с Hugging Face (~2 ГБ, один раз)...")
    ds = load_dataset("motheecreator/deepfake-audio-detection", trust_remote_code=True)

    samples = []
    for split in ("train", "test"):
        if split not in ds:
            continue
        for item in ds[split]:
            # Поле "audio" содержит {"array": ..., "sampling_rate": ...}
            audio = item.get("audio")
            label_raw = str(item.get("label", "")).lower()

            if audio is None:
                continue

            # Определяем метку
            if any(k in label_raw for k in ("fake", "1", "spoof", "synthetic")):
                label = 1
            else:
                label = 0

            # Сохраняем массив прямо в память (без создания файлов)
            arr = np.array(audio["array"], dtype=np.float32)
            sr  = audio["sampling_rate"]

            # Ресемплируем если нужно
            if sr != TARGET_SR:
                arr = librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR)

            # Обрезаем
            max_samples = int(MAX_DURATION * TARGET_SR)
            if len(arr) > max_samples:
                arr = arr[:max_samples]

            samples.append({"array": arr, "label": label})

    real_n = sum(s["label"] == 0 for s in samples)
    fake_n = sum(s["label"] == 1 for s in samples)
    print(f"  FakeOrReal: {real_n} живых, {fake_n} синтезированных")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
#  Dataset class
# ─────────────────────────────────────────────────────────────────────────────

class AudioDataset(Dataset):
    def __init__(self, samples: list[dict], feature_extractor):
        self.samples = samples
        self.fe = feature_extractor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]

        # Образец либо содержит уже загруженный массив, либо путь к файлу
        if "array" in item:
            arr = item["array"]
        else:
            arr = load_audio(item["path"])
            if arr is None:
                # Возвращаем нулевой массив при ошибке чтения
                arr = np.zeros(TARGET_SR, dtype=np.float32)

        inputs = self.fe(
            arr,
            sampling_rate=TARGET_SR,
            return_tensors="pt",
            padding=True,
            max_length=int(MAX_DURATION * TARGET_SR),
            truncation=True,
        )
        return {
            "input_values": inputs["input_values"].squeeze(0),
            "labels": torch.tensor(item["label"], dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
#  Метрики
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, average="weighted")
    return {"accuracy": acc, "f1": f1}


# ─────────────────────────────────────────────────────────────────────────────
#  Обучение
# ─────────────────────────────────────────────────────────────────────────────

def train(samples: list[dict], epochs: int = 5, batch_size: int = 8,
          learning_rate: float = 1e-4):
    print(f"\n{'='*60}")
    print(f"Всего образцов: {len(samples)}")
    real_n = sum(s["label"] == 0 for s in samples)
    fake_n = sum(s["label"] == 1 for s in samples)
    print(f"  real (живой голос):  {real_n}")
    print(f"  fake (синтез ИИ):    {fake_n}")
    print(f"{'='*60}\n")

    if len(samples) < 20:
        print("⚠️  Слишком мало образцов (< 20). Добавьте больше данных.")
        return

    # Перемешиваем и делим 80/20
    random.shuffle(samples)
    split = int(len(samples) * 0.8)
    train_samples = samples[:split]
    eval_samples  = samples[split:]

    # ── Feature extractor ────────────────────────────────────────────────────
    print("Загружаем feature extractor...")
    fe = Wav2Vec2FeatureExtractor.from_pretrained(BASE_MODEL)

    train_ds = AudioDataset(train_samples, fe)
    eval_ds  = AudioDataset(eval_samples, fe)

    # ── Модель ───────────────────────────────────────────────────────────────
    print("Загружаем базовую модель wav2vec2-base (~360 МБ, первый раз)...")
    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # Замораживаем нижние слои трансформера — обучаем только классификатор
    # и верхние 4 блока. Это ускоряет обучение и снижает переобучение на
    # малых датасетах.
    model.freeze_feature_encoder()

    total_layers = len(model.wav2vec2.encoder.layers)
    for i, layer in enumerate(model.wav2vec2.encoder.layers):
        if i < total_layers - 4:
            for param in layer.parameters():
                param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Обучаемых параметров: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    # ── Аргументы обучения ───────────────────────────────────────────────────
    use_gpu = torch.cuda.is_available()
    print(f"Устройство: {'CUDA GPU' if use_gpu else 'CPU'}")

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=100,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=20,
        fp16=use_gpu,
        dataloader_num_workers=0,
        report_to="none",
        save_total_limit=2,
    )

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=fe,
        compute_metrics=compute_metrics,
    )

    print("\nНачинаем обучение...")
    trainer.train()

    # ── Финальная оценка ─────────────────────────────────────────────────────
    print("\n📊 Финальная оценка на тестовой выборке:")
    preds_out = trainer.predict(eval_ds)
    preds = np.argmax(preds_out.predictions, axis=-1)
    labels = preds_out.label_ids
    print(classification_report(labels, preds, target_names=["real", "fake"]))

    # ── Сохранение ──────────────────────────────────────────────────────────
    model.save_pretrained(OUTPUT_DIR)
    fe.save_pretrained(OUTPUT_DIR)
    print(f"\n✅ Модель сохранена в папку: {OUTPUT_DIR}/")
    print("   Скопируйте эту папку рядом с programma.py")


# ─────────────────────────────────────────────────────────────────────────────
#  Инструмент записи/генерации своих образцов
# ─────────────────────────────────────────────────────────────────────────────

def generate_tts_samples_info():
    """Выводит инструкцию по генерации TTS-образцов."""
    print("""
=== КАК СОЗДАТЬ СВОИ ОБРАЗЦЫ ===

ЖИВЫЕ ГОЛОСА (папка real/):
  • Запишите фразы в разных условиях: тихая комната, небольшой фоновый шум
  • 5–10 секунд на запись, 50–200 записей минимум
  • Разные люди, возраст, акцент — чем разнообразнее, тем лучше
  • Формат: WAV 16-bit 44100 Гц (или любой, скрипт ресемплирует сам)

СИНТЕЗИРОВАННЫЕ ГОЛОСА (папка fake/):
  Вариант 1 — Qwen3-TTS (Python, локально):
    pip install transformers torch torchaudio
    Пример генерации в README ниже.

  Вариант 2 — Coqui TTS (локально):
    pip install TTS
    tts --text "Пример текста" --out_path fake/sample_001.wav

  Вариант 3 — Edge TTS (бесплатно, онлайн):
    pip install edge-tts
    edge-tts --voice ru-RU-SvetlanaNeural --text "Текст" --write-media fake/001.wav

  Вариант 4 — ElevenLabs / Bark / XTTS — любой TTS даст хорошие fake-образцы.

МИНИМУМ ДЛЯ НОРМАЛЬНОГО КАЧЕСТВА:
  ≥ 500 образцов каждого класса (real + fake)
  Разнообразные тексты (не одна и та же фраза!)
  Длительность 3–8 секунд

ЗАПУСК ПОСЛЕ СБОРА ДАННЫХ:
  python train_local_model.py \\
    --dataset custom \\
    --custom_real ./my_data/real \\
    --custom_fake ./my_data/fake \\
    --epochs 10
""")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune wav2vec2 для детекции ИИ-синтеза речи"
    )
    parser.add_argument(
        "--dataset",
        choices=["fakeorreal", "asvspoof", "custom", "mixed"],
        default="fakeorreal",
        help="Источник данных",
    )
    parser.add_argument("--asvspoof_dir", default="",
                        help="Путь к папке ASVspoof 2019 LA")
    parser.add_argument("--custom_real", default="./my_data/real",
                        help="Папка с живыми голосами")
    parser.add_argument("--custom_fake", default="./my_data/fake",
                        help="Папка с синтезированными голосами")
    parser.add_argument("--epochs",     type=int,   default=5)
    parser.add_argument("--batch_size", type=int,   default=8)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--info",       action="store_true",
                        help="Показать инструкцию по сбору данных и выйти")
    args = parser.parse_args()

    if args.info:
        generate_tts_samples_info()
        return

    print("=" * 60)
    print("   Обучение локальной модели детекции ИИ-синтеза речи")
    print("   Базовая модель: facebook/wav2vec2-base")
    print("=" * 60)

    samples = []

    if args.dataset in ("fakeorreal", "mixed"):
        print("\n[1/n] FakeOrReal (HuggingFace)...")
        samples += collect_fakeorreal()

    if args.dataset in ("asvspoof", "mixed"):
        print("\n[+] ASVspoof 2019...")
        samples += collect_asvspoof(args.asvspoof_dir)

    if args.dataset in ("custom", "mixed"):
        print("\n[+] Свои данные...")
        samples += collect_custom(args.custom_real, args.custom_fake)

    if not samples:
        print("\n❌ Данные не загружены. Проверьте пути или выберите другой --dataset")
        generate_tts_samples_info()
        return

    train(samples, epochs=args.epochs, batch_size=args.batch_size,
          learning_rate=args.lr)


if __name__ == "__main__":
    main()
