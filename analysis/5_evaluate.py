# 5_evaluate.py
# build arrays of images and true labels for val set
val_images = []
val_labels = []
val_paths = []
for batch_imgs, batch_labels in val_ds:
    val_images.append(batch_imgs.numpy())
    val_labels.append(batch_labels.numpy())
val_images = np.vstack(val_images)
val_labels = np.hstack(val_labels)

pred_probs = model.predict(val_images)
preds = np.argmax(pred_probs, axis=1)

# Confusion matrix
cm = confusion_matrix(val_labels, preds)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()

print(classification_report(val_labels, preds, target_names=class_names))
