# Нейро Криэйт (Neuro Create)

Android-приложение для создания и обучения небольших нейросетей прямо на телефоне, без сетевых запросов.

## Прототип 0.1.0
- Android / Kotlin / Jetpack Compose.
- Локальный CPU-движок многослойного перцептрона (MLP).
- Настраиваемые скрытые слои, эпохи (1000 по умолчанию), learning rate и активация.
- SGD, Momentum, Adam, RMSprop, Adagrad.
- Примеры XOR и AND.
- Импорт числовых CSV: все столбцы, кроме последнего, — признаки; последний — целевая переменная.
- График Loss и предсказания.
- Нет разрешения INTERNET и сетевых SDK.

## Ограничения первой версии
CNN/RNN/LSTM/Transformer, обработка изображений и текста, сохранение/загрузка весов, отмена обучения, нормализация и разбиение train/validation будут добавляться отдельно. CSV пока поддерживает числовые данные и одну числовую целевую колонку.

## Сборка
Открой проект в Android Studio с JDK 17 и Android SDK 36 и собери модуль app.

Импортированные данные и обучение остаются на устройстве.


## Build pipeline
GitHub Actions builds a debug APK on pushes to the main branch. The workflow installs Android SDK 36 and uses JDK 17.
