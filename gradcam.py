import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    # Create a model that maps input to the activations of the last conv layer and predictions
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    # Compute gradients of the target class wrt conv layer output
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize heatmap
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def overlay_heatmap(heatmap, image_path, alpha=0.4, colormap=cv2.COLORMAP_JET):
    # Load and resize original image
    image = cv2.imread(image_path)
    image = cv2.resize(image, (224, 224))

    # Resize heatmap to match image size
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), colormap)

    # Overlay heatmap on image
    superimposed_img = cv2.addWeighted(image, 1 - alpha, heatmap_color, alpha, 0)
    return superimposed_img

# Optional: Test script
if __name__ == "__main__":
    from preprocess import preprocess_image
    from tensorflow.keras.models import load_model

    model = load_model("model/brain_tumor_model.h5")  # Make sure this path is correct
    image_path = "dataset/tumor/Y1.jpg"               # Update this path if needed

    preprocessed = np.expand_dims(preprocess_image(image_path), axis=0)

    # ✅ Use the correct last conv layer for MobileNetV2 or your model
    heatmap = make_gradcam_heatmap(preprocessed, model, last_conv_layer_name="Conv_1")
    overlay = overlay_heatmap(heatmap, image_path)

    # Display result
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title("Grad-CAM Result")
    plt.axis("off")
    plt.show()
