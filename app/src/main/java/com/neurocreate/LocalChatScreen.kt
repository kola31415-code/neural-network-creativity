package com.neurocreate

import android.net.Uri
import android.os.Handler
import android.os.Looper
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.weight
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.llamatik.core.platform.LlamaBridge
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean

private data class ChatLine(
    val role: String,
    val text: String
)

@Composable
fun LocalChatScreen(
    importModel: (Uri) -> String,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val handler = remember { Handler(Looper.getMainLooper()) }
    val defaultModel = remember {
        File(context.filesDir, "models/current.gguf").takeIf { it.isFile && it.length() > 0L }
    }
    var modelPath by remember { mutableStateOf(defaultModel?.absolutePath) }
    var modelLoaded by remember { mutableStateOf(false) }
    var loadingModel by remember { mutableStateOf(false) }
    var generating by remember { mutableStateOf(false) }
    var prompt by remember { mutableStateOf("") }
    var status by remember {
        mutableStateOf(if (defaultModel != null) "Модель найдена. Нажми «Загрузить модель»." else "Сначала импортируй GGUF-модель.")
    }
    var errorMessage by remember { mutableStateOf<String?>(null) }
    val messages = remember { mutableStateListOf<ChatLine>() }
    val alive = remember { AtomicBoolean(true) }
    val scrollState = rememberScrollState()

    DisposableEffect(Unit) {
        alive.set(true)
        onDispose {
            alive.set(false)
            runCatching { LlamaBridge.nativeCancelGenerate() }
            runCatching { LlamaBridge.shutdown() }
        }
    }

    LaunchedEffect(messages.size, messages.lastOrNull()?.text) {
        scrollState.animateScrollTo(scrollState.maxValue)
    }

    val modelPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            scope.launch {
                loadingModel = true
                modelLoaded = false
                errorMessage = null
                status = "Импортирую модель во внутреннее хранилище…"
                try {
                    val path = withContext(Dispatchers.IO) {
                        runCatching { LlamaBridge.shutdown() }
                        importModel(uri)
                    }
                    modelPath = path
                    messages.clear()
                    status = "Модель импортирована. Теперь загрузи её."
                } catch (error: Throwable) {
                    errorMessage = error.message ?: "Не удалось импортировать модель"
                    status = "Импорт не завершён"
                } finally {
                    loadingModel = false
                }
            }
        }
    }

    Column(
        modifier = modifier.fillMaxSize().padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text("Локальный ИИ-чат", style = MaterialTheme.typography.headlineSmall)
        Text(
            "Языковая модель работает на телефоне через llama.cpp. После импорта интернет не нужен.",
            style = MaterialTheme.typography.bodySmall,
            color = Color.LightGray
        )

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(
                enabled = !loadingModel && !generating,
                onClick = { modelPicker.launch(arrayOf("*/*")) },
                modifier = Modifier.weight(1f)
            ) {
                Text(if (loadingModel) "Импорт…" else "Выбрать GGUF")
            }
            Button(
                enabled = modelPath != null && !loadingModel && !generating,
                onClick = {
                    val path = modelPath ?: return@Button
                    scope.launch {
                        loadingModel = true
                        modelLoaded = false
                        errorMessage = null
                        status = "Загружаю модель в память телефона…"
                        try {
                            val loaded = withContext(Dispatchers.IO) {
                                LlamaBridge.updateGenerateParams(
                                    temperature = 0.7f,
                                    maxTokens = 512,
                                    topP = 0.9f,
                                    topK = 40,
                                    repeatPenalty = 1.1f,
                                    contextLength = 2048,
                                    numThreads = 4,
                                    useMmap = true,
                                    flashAttention = false,
                                    batchSize = 256,
                                    gpuLayers = 0
                                )
                                LlamaBridge.initGenerateModel(path)
                            }
                            modelLoaded = loaded
                            status = if (loaded) "Модель загружена. Можно начинать диалог." else "Движок не смог загрузить эту модель."
                        } catch (error: Throwable) {
                            errorMessage = error.message ?: error::class.java.simpleName
                            status = "Не удалось загрузить модель"
                        } finally {
                            loadingModel = false
                        }
                    }
                }
            ) {
                Text(if (loadingModel) "Загрузка…" else "Загрузить модель")
            }
        }

        Text(
            modelPath?.let { "Файл: ${File(it).name}" } ?: "Модель пока не выбрана",
            style = MaterialTheme.typography.bodySmall
        )
        Text(
            status,
            color = if (modelLoaded) Color(0xFF54D6C7) else MaterialTheme.colorScheme.onSurfaceVariant,
            style = MaterialTheme.typography.bodySmall
        )
        errorMessage?.let { Text(it, color = MaterialTheme.colorScheme.error) }

        Column(
            modifier = Modifier.weight(1f).fillMaxWidth().verticalScroll(scrollState),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (messages.isEmpty()) {
                Text(
                    "Здесь появится диалог. Для общения нужна GGUF-модель, обученная следовать инструкциям (Instruct/Chat).",
                    color = Color.LightGray,
                    style = MaterialTheme.typography.bodyMedium
                )
            }
            messages.forEach { message ->
                val isUser = message.role == "user"
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    colors = CardDefaults.cardColors(
                        containerColor = if (isUser) Color(0xFF292442) else Color(0xFF172B2B)
                    )
                ) {
                    Column(Modifier.padding(12.dp)) {
                        Text(if (isUser) "Ты" else "Нейросеть", style = MaterialTheme.typography.labelMedium)
                        Spacer(Modifier.height(4.dp))
                        Text(message.text)
                    }
                }
            }
        }

        Row(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = androidx.compose.ui.Alignment.Bottom
        ) {
            OutlinedTextField(
                value = prompt,
                onValueChange = { prompt = it },
                modifier = Modifier.weight(1f),
                enabled = modelLoaded && !generating,
                label = { Text("Напиши сообщение") },
                maxLines = 4
            )
            if (generating) {
                OutlinedButton(
                    onClick = {
                        scope.launch(Dispatchers.IO) {
                            runCatching { LlamaBridge.nativeCancelGenerate() }
                        }
                    }
                ) { Text("Стоп") }
            } else {
                Button(
                    enabled = modelLoaded && prompt.isNotBlank(),
                    onClick = {
                        val userText = prompt.trim()
                        if (userText.isEmpty()) return@Button
                        val contextBlock = messages.takeLast(12).joinToString("\n\n") { line ->
                            "${if (line.role == "user") "Пользователь" else "Ассистент"}: ${line.text}"
                        }
                        messages.add(ChatLine("user", userText))
                        val assistantIndex = messages.size
                        messages.add(ChatLine("assistant", ""))
                        prompt = ""
                        generating = true
                        errorMessage = null

                        scope.launch {
                            try {
                                withContext(Dispatchers.IO) {
                                    LlamaBridge.generateWithContextStream(
                                        system = "Ты полезный русскоязычный ИИ-ассистент. Отвечай ясно, честно и по существу.",
                                        context = contextBlock,
                                        user = userText,
                                        onDelta = { delta ->
                                            handler.post {
                                                if (alive.get() && assistantIndex < messages.size) {
                                                    val current = messages[assistantIndex]
                                                    messages[assistantIndex] = current.copy(text = current.text + delta)
                                                }
                                            }
                                        },
                                        onDone = {
                                            handler.post {
                                                if (alive.get()) {
                                                    generating = false
                                                    if (assistantIndex < messages.size && messages[assistantIndex].text.isBlank()) {
                                                        messages[assistantIndex] = messages[assistantIndex].copy(text = "Модель завершила ответ без текста.")
                                                    }
                                                }
                                            }
                                        },
                                        onError = { message ->
                                            handler.post {
                                                if (alive.get()) {
                                                    generating = false
                                                    errorMessage = message
                                                    if (assistantIndex < messages.size && messages[assistantIndex].text.isBlank()) {
                                                        messages[assistantIndex] = messages[assistantIndex].copy(text = "Не удалось получить ответ.")
                                                    }
                                                }
                                            }
                                        }
                                    )
                                }
                            } catch (error: Throwable) {
                                handler.post {
                                    if (alive.get()) {
                                        generating = false
                                        errorMessage = error.message ?: "Ошибка генерации"
                                    }
                                }
                            }
                        }
                    }
                ) { Text("Отправить") }
            }
        }
        Text(
            "Совет: начни с небольшой GGUF Instruct-модели в квантовании Q4. Большие модели могут не поместиться в оперативную память.",
            color = Color.LightGray,
            style = MaterialTheme.typography.bodySmall
        )
    }
}
