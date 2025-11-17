import streamlit as st
import tensorflow as tf
from keras import datasets
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import seaborn as sns
import pandas as pd

# CIFAR-10 class labels
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# ------------ Cache Functions ------------

@st.cache_resource
def load_data():
    (x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()
    return x_train / 255.0, y_train.flatten(), x_test / 255.0, y_test.flatten()

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("cifar10_cnn_model.h5")

# ------------ Utility Functions ------------

def show_predictions(model, x_test, y_test, num_images):
    indices = np.random.choice(len(x_test), num_images, replace=False)
    predictions = model.predict(x_test[indices])
    report_data = []

    cols = 5
    rows = (num_images + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))

    for i in range(num_images):
        ax = axes.flat[i]
        img = x_test[indices[i]]
        pred_idx = np.argmax(predictions[i])
        pred_label = class_names[pred_idx]
        true_label = class_names[y_test[indices[i]]]
        confidence = np.max(predictions[i]) * 100
        color = 'blue' if pred_label == true_label else 'red'
        ax.imshow(img)
        ax.set_title(f"{pred_label} ({confidence:.1f}%)\nTrue: {true_label}", color=color, fontsize=9)
        ax.axis('off')

        report_data.append({
            "Index": int(indices[i]),
            "Predicted": pred_label,
            "Confidence (%)": f"{confidence:.2f}",
            "True Label": true_label,
            "Correct": pred_label == true_label
        })

    for j in range(num_images, len(axes.flat)):
        axes.flat[j].axis('off')

    st.pyplot(fig)
    return pd.DataFrame(report_data)

def plot_conf_matrix(model, x_test, y_test):
    y_pred = np.argmax(model.predict(x_test), axis=1)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=class_names,
                yticklabels=class_names,
                cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)



def plot_accuracy_graph():
    if os.path.exists("training_history.csv"):
        history_df = pd.read_csv("training_history.csv")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(history_df['accuracy'], label='Train Accuracy')
        ax.plot(history_df['val_accuracy'], label='Validation Accuracy')
        ax.set_title('Training vs Validation Accuracy')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)
    else:
        st.warning("Training history file not found.")

def plot_per_class_metrics(model, x_test, y_test, metric="Accuracy"):
    y_pred = np.argmax(model.predict(x_test), axis=1)
    metrics = []

    for i in range(10):
        true = (y_test == i).astype(int)
        pred = (y_pred == i).astype(int)
        if metric == "Accuracy":
            acc = np.mean((y_test == y_pred)[y_test == i]) if np.sum(y_test == i) > 0 else 0
            metrics.append(acc)
        elif metric == "Precision":
            metrics.append(precision_score(true, pred, zero_division=0))
        elif metric == "Recall":
            metrics.append(recall_score(true, pred, zero_division=0))
        elif metric == "F1-score":
            metrics.append(f1_score(true, pred, zero_division=0))

    colors = []
    for val in metrics:
        if val < 0.8:
            colors.append("red")
        elif val < 0.9:
            colors.append("orange")
        else:
            colors.append("green")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(class_names, metrics, color=colors)
    ax.set_ylim(0, 1)
    ax.set_ylabel(metric)
    ax.set_title(f"Per-Class {metric}")
    for i, val in enumerate(metrics):
        ax.text(i, val + 0.01, f"{val:.2f}", ha='center', fontsize=9)
    st.pyplot(fig)



def apply_image_augmentation(image, augmentation_type, intensity=0.5):
    """Apply various image augmentations"""
    from scipy import ndimage
    
    if augmentation_type == "Rotation":
        angle = intensity * 30  # Max 30 degrees
        result = ndimage.rotate(image, angle, reshape=False)
        return np.clip(result, 0, 1)
    elif augmentation_type == "Brightness":
        factor = 1 + intensity * 0.5  # 1.0 to 1.5
        return np.clip(image * factor, 0, 1)
    elif augmentation_type == "Contrast":
        factor = 1 + intensity * 0.5  # 1.0 to 1.5
        mean = np.mean(image)
        result = (image - mean) * factor + mean
        return np.clip(result, 0, 1)
    elif augmentation_type == "Blur":
        sigma = intensity * 2  # 0 to 2
        result = ndimage.gaussian_filter(image, sigma=sigma)
        return np.clip(result, 0, 1)
    elif augmentation_type == "Noise":
        noise = np.random.normal(0, intensity * 0.1, image.shape)
        result = image + noise
        return np.clip(result, 0, 1)
    elif augmentation_type == "Flip":
        return np.clip(np.fliplr(image), 0, 1)
    else:
        return np.clip(image, 0, 1)

# ------------ Page Setup ------------

st.set_page_config(page_title="CIFAR-10 Classifier", layout="centered")
st.title("Image Classification using CNN")

# Initialize session state for tab management
if 'active_tab' not in st.session_state:
    st.session_state.active_tab = "🧪 Show Predictions"

# ------------ Load Model and Data ------------

if os.path.exists("cifar10_cnn_model.h5"):
    model = load_model()
    x_train, y_train, x_test, y_test = load_data()
    st.success(" Model loaded.")
else:
    st.error(" Model not found. Please train the model first.")
    st.stop()

# ------------ Sidebar Navigation ------------

with st.sidebar:
    st.title("CIFAR-10 Classifier")
    st.markdown("*Image Classification using CNN*")
    
    st.markdown("---")
    
    # Model Analysis Section
    st.markdown("**📊 Model Analysis**")
    if st.button("🧪 Show Predictions", key="tab1_btn", use_container_width=True):
        st.session_state.active_tab = "🧪 Show Predictions"
    if st.button("📊 Confusion Matrix", key="tab2_btn", use_container_width=True):
        st.session_state.active_tab = "📊 Confusion Matrix"
    
    st.markdown("---")
    
    # Interactive Features Section
    st.markdown("**🎯 Interactive Features**")
    if st.button("📉 Accuracy & Class Metrics", key="tab4_btn", use_container_width=True):
        st.session_state.active_tab = "📉 Accuracy & Class Metrics"
    if st.button("🎨 Image Augmentation", key="tab6_btn", use_container_width=True):
        st.session_state.active_tab = "🎨 Image Augmentation"
    
    st.markdown("---")
    
    # Settings Section
    st.markdown("**⚙️ Settings**")
    theme = st.selectbox("Theme", ["Light", "Dark"], key="theme_selector")
    if theme == "Dark":
        st.markdown("""
        <style>
        .stApp {
            background-color: #1e1e1e;
            color: white;
        }
        </style>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("*Select a feature above to explore the model*")

# --- Tab 1: Show Predictions ---
if st.session_state.active_tab == "🧪 Show Predictions":
    st.subheader("Random Test Image Predictions")
    num_images = st.selectbox("Select number of test images to predict:", [4, 6, 10, 12, 16], index=2)
    predictions_df = show_predictions(model, x_test, y_test, num_images)
    st.dataframe(predictions_df)
    csv = predictions_df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Prediction Report (CSV)", csv, file_name="predictions_report.csv", mime='text/csv')

# --- Tab 2: Confusion Matrix ---
elif st.session_state.active_tab == "📊 Confusion Matrix":
    st.subheader("📊 Model Confusion Matrix")
    plot_conf_matrix(model, x_test, y_test)

# --- Tab 4: Accuracy & Class Metrics ---
elif st.session_state.active_tab == "📉 Accuracy & Class Metrics":
    st.subheader("📉 Training vs Validation Accuracy")
    plot_accuracy_graph()

    st.markdown("---")
    st.subheader("📊Per-Class Evaluation Metrics")
    selected_metric = st.selectbox(
        "Select metric to visualize:", 
        ["Accuracy", "Precision", "Recall", "F1-score"], 
        index=0
    )
    plot_per_class_metrics(model, x_test, y_test, metric=selected_metric)

# --- Tab 6: Image Augmentation ---
elif st.session_state.active_tab == "🎨 Image Augmentation":
    st.subheader("🎨 Image Augmentation Demo")
    st.markdown("Upload an image and apply various augmentations to see how they affect the model's predictions.")
    
    uploaded_file = st.file_uploader("Upload an image for augmentation", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        # Load and preprocess image
        img = Image.open(uploaded_file).resize((32, 32))
        img_array = np.array(img) / 255.0
        
        if img_array.shape == (32, 32, 3):
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Original Image")
                st.image(img, width=200)
                
                # Original prediction
                original_pred = model.predict(np.expand_dims(img_array, axis=0))
                original_class = class_names[np.argmax(original_pred[0])]
                original_conf = np.max(original_pred[0]) * 100
                st.markdown(f"**Prediction:** {original_class} ({original_conf:.1f}%)")
            
            with col2:
                st.subheader("Augmented Image")
                
                # Augmentation controls
                augmentation_type = st.selectbox(
                    "Select augmentation:",
                    ["Rotation", "Brightness", "Contrast", "Blur", "Noise", "Flip"]
                )
                
                intensity = st.slider("Intensity:", 0.0, 1.0, 0.5, 0.1)
                
                # Apply augmentation
                augmented_img = apply_image_augmentation(img_array, augmentation_type, intensity)
                
                # Display augmented image
                st.image(augmented_img, width=200)
                
                # Augmented prediction
                aug_pred = model.predict(np.expand_dims(augmented_img, axis=0))
                aug_class = class_names[np.argmax(aug_pred[0])]
                aug_conf = np.max(aug_pred[0]) * 100
                st.markdown(f"**Prediction:** {aug_class} ({aug_conf:.1f}%)")
                
                # Show difference
                if original_class!=aug_class:
                    st.error(f" Prediction changed from {original_class} to {aug_class}")
                else:
                    st.success(f" Prediction remained {original_class}")
                confidence_change = aug_conf - original_conf
                st.markdown(f"**Confidence change:** {confidence_change:+.1f}%")
        else:
            st.error("Please upload a 32x32 RGB image.")
