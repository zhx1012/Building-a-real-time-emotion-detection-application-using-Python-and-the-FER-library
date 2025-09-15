from fer import FER
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import imageio
import matplotlib
import time

# Set the backend for matplotlib to 'TkAgg' for compatibility
matplotlib.use('TkAgg')

# --- Initialization ---
print("Initializing detectors and cameras...")

# Initialize the FER (Face Emotion Recognition) detector
detector = FER(mtcnn=True)

# Start capturing video from the webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot open webcam.")
    exit()

# Get frame dimensions dynamically for the VideoWriter
ret, frame = cap.read()
if not ret:
    print("Error: Cannot read from webcam.")
    cap.release()
    exit()
height, width, _ = frame.shape
frame_size = (width, height)

# Set a realistic frame rate for recording
recording_fps = 10.0
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('emotion_video.avi', fourcc, recording_fps, frame_size)
print(f"Video will be saved with resolution {frame_size} at {recording_fps} FPS.")

# --- Matplotlib Live Chart Setup (Optimized) ---
plt.ion()  # Turn on interactive mode
fig, ax = plt.subplots(figsize=(7, 5))
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Initialize bars ONCE. We will only update their height later.
bars = ax.bar(emotion_labels, [0] * 7, color='lightblue')
ax.set_ylim(0, 1)
ax.set_ylabel('Confidence')
ax.set_title('Real-time Emotion Detection')
# Rotate labels for better readability
plt.xticks(rotation=45, ha="right") 
fig.tight_layout() # Adjust layout to prevent labels from being cut off

# Function to efficiently update the live chart
def update_chart_efficient(detected_emotions, bars):
    """Updates the height of the bars instead of redrawing the whole chart."""
    confidences = [detected_emotions.get(emotion, 0) for emotion in emotion_labels]
    for bar, confidence in zip(bars, confidences):
        bar.set_height(confidence)
    fig.canvas.draw()
    fig.canvas.flush_events()

# --- GIF and Data Collection Setup ---
gif_writer = imageio.get_writer('emotion_chart.gif', mode='I', duration=1/recording_fps)
emotion_statistics = []

# --- Main Loop ---
print("Starting real-time detection... Press 'q' to quit.")
webcam_start_time = time.time()

try:
    # Use the first frame we already read
    first_frame = True
    while True:
        # For the first iteration, we use the frame already read.
        # For subsequent iterations, we read a new frame.
        if not first_frame:
            ret, frame = cap.read()
            if not ret:
                print("End of video stream.")
                break
        first_frame = False

        # Detect emotions
        result = detector.detect_emotions(frame)
        
        current_emotions = {label: 0.0 for label in emotion_labels} # Default to zero
        
        if result:
            # Find the largest face
            largest_face = max(result, key=lambda face: face['box'][2] * face['box'][3])
            
            box = largest_face["box"]
            current_emotions = largest_face["emotions"]
            x, y, w, h = box

            # Draw bounding box and label on the frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            emotion_type = max(current_emotions, key=current_emotions.get)
            emotion_score = current_emotions[emotion_type]
            emotion_text = f"{emotion_type}: {emotion_score:.2f}"
            cv2.putText(frame, emotion_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Always update chart and stats to show current state (even if no face)
        emotion_statistics.append(current_emotions)
        update_chart_efficient(current_emotions, bars)

        # Write frame to video and GIF
        out.write(frame)
        
        # --- This is the new, correct code ---

        # Ensure the canvas is drawn before reading the buffer
        fig.canvas.draw() 
        # Read the RGBA buffer and convert it to an RGB numpy array in one go
        image = np.array(fig.canvas.buffer_rgba())[:, :, :3]

        # --- End of new code ---
        
        gif_writer.append_data(image)

        # Display the frame
        cv2.imshow('Emotion Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\nInterrupted by user.")

finally:
    # --- Cleanup and Final Analysis ---
    print("Cleaning up resources...")
    webcam_end_time = time.time()
    print(f"Webcam active time: {webcam_end_time - webcam_start_time:.2f} seconds")

    cap.release()
    out.release()
    gif_writer.close()
    cv2.destroyAllWindows()
    plt.ioff()  # Turn off interactive mode
    plt.close(fig)

    # --- Generate Cumulative Emotion Chart ---
    if emotion_statistics:
        print("Generating cumulative emotion chart...")
        emotion_df = pd.DataFrame(emotion_statistics)
        
        plt.figure(figsize=(12, 8))
        for emotion in emotion_labels:
            if emotion in emotion_df.columns:
                plt.plot(emotion_df[emotion].cumsum(), label=emotion.capitalize())
        plt.title('Cumulative Emotion Statistics Over Time')
        plt.xlabel('Frame Number')
        plt.ylabel('Cumulative Confidence Score')
        plt.legend()
        plt.grid(True)
        plt.savefig('cumulative_emotions.png')
        plt.close()
        print("Chart saved to 'cumulative_emotions.png'")
    else:
        print("No emotion data was collected to generate a chart.")

    print("Script finished.")