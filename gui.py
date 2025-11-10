
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np
import tensorflow as tf
import os

# Load model
model = tf.keras.models.load_model("fruit_model.h5")

# Class labels
train_dir = "data_split_2/train"
class_names = sorted(os.listdir(train_dir))

# Predict function
def predict_image(img: Image.Image):
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    preds = model.predict(img_array, verbose=0)
    class_index = np.argmax(preds)
    confidence = float(np.max(preds)) * 100
    return class_names[class_index], confidence

# ====== Tkinter App ======
root = tk.Tk()
root.title("Fruit Recognition System")
root.geometry("1000x650")
root.configure(bg="#f5f5f5")

# ----- Title -----
title_label = tk.Label(root, text="FRUIT RECOGNITION SYSTEM",
                       font=("Arial", 22, "bold"), bg="#f5f5f5", fg="#333")
title_label.pack(pady=20)

# ----- Main Frame (chứa 2 cột) -----
main_frame = tk.Frame(root, bg="#f5f5f5")
main_frame.pack(expand=True, fill="both", padx=20, pady=10)

# ----- Left Frame -----
left_frame = tk.Frame(main_frame, bg="#f5f5f5", padx=20, pady=50)
left_frame.pack(side="left", fill="y")

result_label = tk.Label(left_frame, text="Result: ---",
                        font=("Arial", 16), bg="#f5f5f5", fg="#007acc")
result_label.pack(pady=10)

confidence_label = tk.Label(left_frame, text="Confidence: ---",
                            font=("Arial", 14), bg="#f5f5f5", fg="#ff6600")
confidence_label.pack(pady=5)

# Buttons style
btn_style = {"font": ("Arial", 14), "width": 15, "height": 2, "relief": "flat"}

btn_upload = tk.Button(left_frame, text="Upload Image", bg="#4CAF50", fg="white",
                       command=lambda: upload_image(), **btn_style)
btn_upload.pack(pady=10)

btn_webcam = tk.Button(left_frame, text="Open Webcam", bg="#4CAF50", fg="white",
                       command=lambda: start_webcam(), **btn_style)
btn_webcam.pack(pady=10)

btn_stop = tk.Button(left_frame, text="Stop Webcam", bg="#e74c3c", fg="white",
                     command=lambda: stop_webcam(), **btn_style)
btn_stop.pack(pady=10)

btn_clear = tk.Button(left_frame, text="Clear Image", bg="#f39c12", fg="white",
                      command=lambda: clear_image(), **btn_style)
btn_clear.pack(pady=10)

# ----- Right Frame -----
right_frame = tk.Frame(main_frame, bg="#eaeaea", padx=10, pady=10, relief="sunken", bd=2)
right_frame.pack(side="right", expand=True, fill="both")

canvas = tk.Label(right_frame, bg="#ddd")
canvas.pack(expand=True)

# ====== Functions ======
def upload_image():
    stop_webcam()  # tắt webcam nếu đang chạy
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.png;*.jpeg")])
    if not file_path:
        return
    img = Image.open(file_path).convert("RGB")
    result, confidence = predict_image(img)

    # Update labels
    result_label.config(text=f"Result: {result}")
    confidence_label.config(text=f"Confidence: {confidence:.2f}%")

    # Show image
    img_resized = img.resize((450, 400))
    tk_img = ImageTk.PhotoImage(img_resized)
    canvas.config(image=tk_img)
    canvas.image = tk_img

cap = None
running = False

def start_webcam():
    global cap, running
    stop_webcam()
    cap = cv2.VideoCapture(0)
    running = True
    update_frame()

def stop_webcam():
    global cap, running
    running = False
    if cap is not None:
        cap.release()
        cap = None

def update_frame():
    global cap, running
    if cap is not None and running:
        ret, frame = cap.read()
        if ret:
            # Predict
            img_resized = cv2.resize(frame, (224, 224))
            img_array = np.expand_dims(img_resized / 255.0, axis=0)
            preds = model.predict(img_array, verbose=0)
            class_index = np.argmax(preds)
            confidence = np.max(preds) * 100
            label = f"{class_names[class_index]} ({confidence:.1f}%)"

            # Draw label
            cv2.putText(frame, label, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0), 2)

            # Convert OpenCV frame -> Tkinter
            cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(cv2image).resize((500, 400))
            imgtk = ImageTk.PhotoImage(image=img)
            canvas.imgtk = imgtk
            canvas.config(image=imgtk)

        if running:
            root.after(30, update_frame)

def clear_image():
    stop_webcam()
    result_label.config(text="Result: ---")
    confidence_label.config(text="Confidence: ---")
    canvas.config(image="", text="No Image", font=("Arial", 14), bg="#ddd")

root.mainloop()

