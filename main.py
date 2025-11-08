import cv2
import numpy as np
import os

# Load the image
image_path = os.path.join(os.getcwd(), "test_image.jpg")
img = cv2.imread(image_path)

if img is None:
    raise FileNotFoundError("❌ Image not found. Make sure test_image.jpg is in the same folder.")

# Resize for consistency
h, w = img.shape[:2]
if max(h, w) > 1000:
    scale = 1000 / max(h, w)
    img = cv2.resize(img, None, fx=scale, fy=scale)

# Convert to HSV for better color filtering
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Detect red color (stop sign color range)
lower_red1 = np.array([0, 70, 50])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([160, 70, 50])
upper_red2 = np.array([180, 255, 255])

mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask = cv2.bitwise_or(mask1, mask2)

# Clean the mask
kernel = np.ones((5, 5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

# Find contours of red areas
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

count = 0

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 1000:  # skip small red objects
        continue

    x, y, w, h = cv2.boundingRect(cnt)
    aspect_ratio = w / float(h)

    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
    sides = len(approx)

    # Stop signs usually have 6–10 sides and a near-square ratio
    if 6 <= sides <= 10 and 0.8 <= aspect_ratio <= 1.2:
        count += 1
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(img, "STOP SIGN", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

print(f"🛑 Stop signs detected: {count}")

# Save and show output
cv2.imwrite("detected_stop_sign.jpg", img)
cv2.imshow("Detected Stop Sign", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
