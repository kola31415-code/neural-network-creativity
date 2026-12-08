package com.neurocreate

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

private data class CharacterExample(val input: String, val output: String)
private data class CharacterMessage(val user: String, val assistant: String)

private fun persistCharacterModel(file: File, model: CharacterLanguageModel) {
    val directory = file.parentFile ?: error("Не удалось определить хранилище модели")
    require(directory.exists() || directory.mkdirs()) { "Не удалось создать внутреннее хранилище модели" }
    val temporary = File(directory, file.name + ".tmp")
    temporary.outputStream().buffered().use(model::writeTo)
    require(temporary.renameTo(file)) { "Не удалось сохранить модель" }
}

@Composable
fun CharacterAiScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val modelFile = remember(context) { File(context.filesDir, "character_ai/current.ncrm") }
    val prefs = remember(context) { context.getSharedPreferences("character_ai", 0) }
    var model by remember { mutableStateOf(runCatching {
        if (modelFile.isFile && modelFile.length() in 1..(16L * 1024L * 1024L)) modelFile.inputStream().buffered().use(CharacterLanguageModel::readFrom) else null
    }.getOrNull()) }
    var examples by remember {
        mutableStateOf(runCatching {
            val array = JSONArray(prefs.getString("examples", "[]"))
            (0 until array.length()).map { i ->
                val item = array.getJSONObject(i)
                CharacterExample(item.getString("input"), item.getString("output"))
            }
        }.getOrDefault(emptyList()))
    }
    var messages by remember { mutableStateOf(emptyList<CharacterMessage>()) }
    var inputText by remember { mutableStateOf("") }
    var outputText by remember { mutableStateOf("") }
    var chatInput by remember { mutableStateOf("") }
    var modelName by remember { mutableStateOf(prefs.getString("model_name", "Моя символьная сеть") ?: "Моя символьная сеть") }
    var epochs by remember { mutableStateOf("20") }
    var hiddenSize by remember { mutableStateOf("64") }
    var isTraining by remember { mutableStateOf(false) }
    var isGenerating by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf(if (model == null) "Создай нейросеть: её веса будут случайными." else "Модель загружена из памяти телефона.") }
    var lastLoss by remember { mutableStateOf<Double?>(null) }
    var showTraining by remember { mutableStateOf(true) }

    fun persistExamples(value: List<CharacterExample>) {
        val array = JSONArray()
        value.takeLast(500).forEach { example ->
            array.put(JSONObject().put("input", example.input).put("output", example.output))
        }
        prefs.edit().putString("examples", array.toString()).apply()
    }

    Column(modifier.fillMaxSize().padding(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text("Символьная нейросеть", style = MaterialTheme.typography.headlineSmall)
        Text("Обучение с нуля на телефоне. Один токен — один символ: русские и английские буквы, цифры и знаки. Никаких загрузок моделей.", style = MaterialTheme.typography.bodySmall, color = Color.LightGray)
        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(modelName, style = MaterialTheme.typography.titleMedium)
                Text("Словарь: " + CharacterTokenizer.size + " символьных токенов · " + if (model == null) "веса ещё не созданы" else "веса сохранены локально")
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedTextField(
                        value = modelName,
                        onValueChange = { modelName = it.take(50); prefs.edit().putString("model_name", it.take(50)).apply() },
                        modifier = Modifier.weight(1f), label = { Text("Название") }, singleLine = true
                    )
                    Button(enabled = !isTraining && !isGenerating, onClick = {
                        runCatching { CharacterLanguageModel.create(hiddenSize = hiddenSize.toIntOrNull() ?: 64) }
                            .onSuccess { fresh ->
                                model = fresh; lastLoss = null
                                runCatching { persistCharacterModel(modelFile, fresh) }
                                    .onSuccess { status = "Создана сеть со случайными весами и сохранена на телефоне. Она ещё ничего не знает." }
                                    .onFailure { status = it.message ?: "Не удалось сохранить начальные веса" }
                            }
                            .onFailure { status = it.message ?: "Не удалось создать сеть" }
                    }) { Text("С нуля") }
                }
                OutlinedTextField(
                    value = hiddenSize,
                    onValueChange = { hiddenSize = it.filter(Char::isDigit).take(3) },
                    label = { Text("Размер скрытого слоя (8–256)") },
                    modifier = Modifier.fillMaxWidth(), singleLine = true
                )
                Text("Архитектура: символьная рекуррентная сеть Elman RNN · BPTT · softmax · градиентный спуск.")
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilterChip(selected = showTraining, onClick = { showTraining = true }, label = { Text("Обучение") })
            FilterChip(selected = !showTraining, onClick = { showTraining = false }, label = { Text("Чат") })
        }
        if (showTraining) {
            Text("Примеры обучения «Вход → Выход»", style = MaterialTheme.typography.titleMedium)
            OutlinedTextField(inputText, { inputText = it.take(2_000) }, Modifier.fillMaxWidth(), label = { Text("Вход: текст") }, minLines = 2, maxLines = 4)
            OutlinedTextField(outputText, { outputText = it.take(2_000) }, Modifier.fillMaxWidth(), label = { Text("Выход: ожидаемый текст") }, minLines = 2, maxLines = 4)
            Button(enabled = inputText.isNotBlank() && outputText.isNotBlank() && !isTraining, onClick = {
                examples = (examples + CharacterExample(inputText.trim(), outputText.trim())).takeLast(500)
                persistExamples(examples); inputText = ""; outputText = ""
                status = "Пример добавлен в обучающую выборку."
            }, modifier = Modifier.fillMaxWidth()) { Text("Добавить пример") }
            LazyColumn(Modifier.weight(1f, fill = false).heightIn(max = 220.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                itemsIndexed(examples) { index, example ->
                    Card(Modifier.fillMaxWidth()) {
                        Column(Modifier.padding(10.dp)) {
                            Text((index + 1).toString() + ". Вход: " + example.input, style = MaterialTheme.typography.bodySmall)
                            Text("Выход: " + example.output, style = MaterialTheme.typography.bodySmall, color = Color(0xFF72E3D4))
                        }
                    }
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(epochs, { epochs = it.filter(Char::isDigit).take(3) }, Modifier.weight(1f), label = { Text("Эпохи (1–500)") }, singleLine = true)
                Button(enabled = model != null && examples.isNotEmpty() && !isTraining, onClick = {
                    val active = model ?: return@Button
                    val count = (epochs.toIntOrNull() ?: 20).coerceIn(1, 500)
                    isTraining = true; status = "Обучение выполняется на устройстве…"
                    scope.launch {
                        try {
                            var loss = 0.0
                            withContext(Dispatchers.Default) {
                                active.train(examples.map { it.input to it.output }, count) { _, value -> loss = value }
                            }
                            persistCharacterModel(modelFile, active)
                            lastLoss = loss
                            status = "Обучение завершено. Веса обновлены и сохранены. Можно дообучать дальше."
                        } catch (error: Throwable) {
                            status = "Ошибка обучения: " + (error.message ?: error::class.java.simpleName)
                        } finally { isTraining = false }
                    }
                }) { Text(if (isTraining) "Обучение…" else "Обучить / дообучить") }
            }
            Text("Последняя ошибка: " + (lastLoss?.let { "%.5f".format(it) } ?: "пока нет данных"))
        } else {
            Text("Чат с обученной моделью", style = MaterialTheme.typography.titleMedium)
            Text("Ответ генерируется из текущих весов. Случайная сеть до обучения будет выдавать случайный текст.")
            LazyColumn(Modifier.weight(1f).fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                itemsIndexed(messages) { _, message ->
                    Card(Modifier.fillMaxWidth()) {
                        Column(Modifier.padding(10.dp)) {
                            Text("Ты: " + message.user)
                            Text("Модель: " + message.assistant, color = Color(0xFF72E3D4))
                        }
                    }
                }
            }
            OutlinedTextField(chatInput, { chatInput = it.take(1_000) }, Modifier.fillMaxWidth(), label = { Text("Напиши сообщение") }, maxLines = 3)
            Button(enabled = model != null && chatInput.isNotBlank() && !isGenerating && !isTraining, onClick = {
                val active = model ?: return@Button
                val prompt = chatInput.trim()
                chatInput = ""; isGenerating = true
                scope.launch {
                    try {
                        val answer = withContext(Dispatchers.Default) {
                            active.generate("Вход: " + prompt + "\nВыход:", maxCharacters = 240)
                        }.substringBefore("\nВход:").trim()
                        messages = (messages + CharacterMessage(prompt, answer.ifBlank { "Модель не сгенерировала продолжение." })).takeLast(100)
                    } catch (error: Throwable) {
                        status = "Ошибка генерации: " + (error.message ?: "неизвестная ошибка")
                    } finally { isGenerating = false }
                }
            }, modifier = Modifier.fillMaxWidth()) { Text(if (isGenerating) "Генерирую…" else "Отправить") }
        }
        Text(status, color = if (status.startsWith("Ошибка")) MaterialTheme.colorScheme.error else Color(0xFF72E3D4), style = MaterialTheme.typography.bodySmall)
    }
}
