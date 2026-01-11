import tensorflow as tf
from tensorflow.keras import layers, models

def mobile_encoder_block(inputs, filters, kernel_size=3, strides=1, use_batch_norm=True, dropout_rate=None):
    x = layers.SeparableConv2D(filters, kernel_size, padding='same', strides=strides)(inputs)
    if use_batch_norm:
        x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.SeparableConv2D(filters, kernel_size, padding='same')(x)
    if use_batch_norm:
        x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    if dropout_rate:
        x = layers.Dropout(dropout_rate)(x)
    return x

def refinement_module(inputs, skip_connection, filters):
    refined_skip = layers.Conv2D(filters//2, 1, padding='same')(skip_connection)
    refined_skip = layers.BatchNormalization()(refined_skip)
    refined_skip = layers.LeakyReLU(alpha=0.1)(refined_skip)
    
    edge_detect1 = layers.SeparableConv2D(filters//4, 3, padding='same')(refined_skip)
    edge_detect2 = layers.SeparableConv2D(filters//4, 5, padding='same')(refined_skip)
    
    edge_features = layers.Concatenate()([edge_detect1, edge_detect2])
    combined = layers.Concatenate()([inputs, edge_features])
    
    refined = layers.Conv2D(filters, 1, padding='same')(combined)
    refined = layers.BatchNormalization()(refined)
    refined = layers.LeakyReLU(alpha=0.1)(refined)
    return refined

def spatial_attention(inputs):
    """Mecanismo de atenção espacial para focar em áreas importantes"""
    # Operações de pooling para reduzir dimensionalidade
    # Especificamos output_shape para ajudar na inferência de forma durante o carregamento
    avg_pool = layers.Lambda(
        lambda x: tf.reduce_mean(x, axis=3, keepdims=True),
        output_shape=lambda shape: (shape[0], shape[1], shape[2], 1)
    )(inputs)
    
    max_pool = layers.Lambda(
        lambda x: tf.reduce_max(x, axis=3, keepdims=True),
        output_shape=lambda shape: (shape[0], shape[1], shape[2], 1)
    )(inputs)
    
    # Concatena os mapas de característica de pooling
    attention = layers.Concatenate()([avg_pool, max_pool])
    
    # Gera mapa de atenção usando convolução
    attention = layers.Conv2D(1, 7, padding='same', activation='sigmoid')(attention)
    
    # Aplica o mapa de atenção aos inputs
    return layers.multiply([inputs, attention])

def unetmer_model(input_size=(128, 128, 3), num_classes=1):
    inputs = layers.Input(input_size)
    enc1 = mobile_encoder_block(inputs, 64, dropout_rate=0.1)
    pool1 = layers.MaxPooling2D(pool_size=(2, 2))(enc1)
    enc2 = mobile_encoder_block(pool1, 128, dropout_rate=0.1)
    pool2 = layers.MaxPooling2D(pool_size=(2, 2))(enc2)
    enc3 = mobile_encoder_block(pool2, 256, dropout_rate=0.2)
    enc3 = spatial_attention(enc3)
    pool3 = layers.MaxPooling2D(pool_size=(2, 2))(enc3)
    enc4 = mobile_encoder_block(pool3, 512, dropout_rate=0.2)
    enc4 = spatial_attention(enc4)
    pool4 = layers.MaxPooling2D(pool_size=(2, 2))(enc4)

    bridge = mobile_encoder_block(pool4, 1024, dropout_rate=0.3)

    up4 = layers.Conv2DTranspose(512, (2, 2), strides=(2, 2), padding='same')(bridge)
    dec4 = refinement_module(up4, enc4, 512)
    dec4 = mobile_encoder_block(dec4, 512, dropout_rate=0.2)
    
    up3 = layers.Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(dec4)
    dec3 = refinement_module(up3, enc3, 256)
    dec3 = mobile_encoder_block(dec3, 256, dropout_rate=0.2)
    
    up2 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(dec3)
    dec2 = refinement_module(up2, enc2, 128)
    dec2 = mobile_encoder_block(dec2, 128, dropout_rate=0.1)
    
    up1 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(dec2)
    dec1 = refinement_module(up1, enc1, 64)
    dec1 = mobile_encoder_block(dec1, 64, dropout_rate=0.1)

    output_layer = layers.Conv2D(num_classes, (1, 1), activation='sigmoid')(dec1)
    return models.Model(inputs=inputs, outputs=output_layer)

def dice_coef(y_true, y_pred, smooth=1.0):
    y_true_f = tf.cast(tf.keras.backend.flatten(y_true), tf.float32)
    y_pred_f = tf.cast(tf.keras.backend.flatten(y_pred), tf.float32)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)

def bce_dice_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    return tf.keras.losses.binary_crossentropy(y_true, y_pred) + dice_loss(y_true, y_pred)

def compile_unetmer(model, learning_rate=1e-4):
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss=bce_dice_loss,
        metrics=[dice_coef, 'binary_accuracy', tf.keras.metrics.Recall(), tf.keras.metrics.Precision()]
    )
    return model
