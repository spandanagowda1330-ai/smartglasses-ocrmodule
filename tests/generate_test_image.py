import cv2
import numpy as np

def create_test_image(path: str):
    img = np.zeros((300, 700, 3), dtype=np.uint8)
    for y in range(300):
        brightness = 200 + int(40 * (y / 300))
        img[y, :] = (brightness, brightness, brightness)

    cv2.putText(img, "EXIT THIS WAY", (60, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (10, 10, 10), 3)
    cv2.putText(img, "Platform 4B", (60, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (10, 10, 10), 2)
    cv2.putText(img, "Mind the Gap", (60, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)

    noise = np.random.normal(0, 8, img.shape).astype(np.int16)
    noisy_img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    cv2.imwrite(path, noisy_img)
    print(f"Test image saved to {path}")


if __name__ == "__main__":
    create_test_image("../data/sample_sign.jpg")