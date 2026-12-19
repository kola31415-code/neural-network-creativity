package com.neurocreate

/** Optimizers shared by the RNN and CNN models. Keep existing order stable: ordinals are persisted in model files. */
enum class Optimizer { SGD, MOMENTUM, ADAM, ADAMW, NADAM, RMSPROP, ADAGRAD, ADADELTA, LION, AUTO }
