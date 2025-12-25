# 6_gradcam.py (simple Grad-CAM)
import tensorflow.keras.backend as K
def make_gradcam_heatmap(img_array, model, last_conv_layer_name="Conv_1"):
    grad_model = tf.keras.models.Model([model.inputs], [model.get_layer(last_conv_layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        loss = predictions[:, pred_index]
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs), axis=-1).numpy()
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap) + 1e-9
    return heatmap

# pick one validation image
img = val_images[0:1]
heatmap = make_gradcam_heatmap(img, model, last_conv_layer_name='Conv_1')
plt.matshow(heatmap)
plt.title("Grad-CAM heatmap")
plt.show()
