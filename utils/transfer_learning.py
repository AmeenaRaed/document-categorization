import tf_keras as keras
from transformers.modeling_tf_utils import TFPreTrainedModel

def get_encoder(model):
    for layer in model.layers:
        if isinstance(layer, TFPreTrainedModel):
            return layer
    raise ValueError("The classifier does not contain a Hugging Face TensorFlow encoder.")

def freeze_encoder(model):
    encoder = get_encoder(model)
    encoder.trainable = False
    return encoder

def unfreeze_top_encoder_layers(model, number_of_layers=4):
    encoder = get_encoder(model)
    container = getattr(encoder, "roberta", None)
    encoder_module = getattr(container, "encoder", None)
    layers = getattr(encoder_module, "layer", None)
    embeddings = getattr(container, "embeddings", None)
    if layers is None or embeddings is None:
        raise ValueError("Selective fine-tuning requires a RoBERTa-compatible encoder.")
    if not 1 <= number_of_layers <= len(layers):
        raise ValueError(f"number_of_layers must be between 1 and {len(layers)}.")

    encoder.trainable = True
    embeddings.trainable = False
    for index, layer in enumerate(layers):
        layer.trainable = index >= len(layers) - number_of_layers
    return list(layers)[-number_of_layers:]


def compile_model(model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="binary_accuracy")]
    )


def fine_tune_model(model, train_dataset, validation_dataset=None, head_epochs=1, fine_tune_epochs=1, batch_size=8, unfreeze_last_n=4):
    freeze_encoder(model)
    compile_model(model, learning_rate=3e-5)
    head_history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=head_epochs,
        batch_size=batch_size
    )

    top_layers = unfreeze_top_encoder_layers(model, unfreeze_last_n)
    compile_model(model, learning_rate=1e-5)
    fine_tune_history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=fine_tune_epochs,
        batch_size=batch_size
    )

    return {
        "head_history": head_history.history,
        "fine_tune_history": fine_tune_history.history,
        "unfrozen_layers": len(top_layers)
    }