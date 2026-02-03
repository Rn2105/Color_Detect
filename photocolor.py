# -*- coding: utf-8 -*-
import cv2
import numpy as np

# 画像を読み込む
image = cv2.imread("input.jpg")
if image is None:
    print("画像を読み込めませんでした")
    exit()

# BGR色空間 → HSV色空間へ変換
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# 赤・緑・黄色のHSV色範囲を定義
color_ranges = {
    "red": [
        ([0, 120, 70], [10, 255, 255]),
        ([170, 120, 70], [180, 255, 255])
    ],
    "green": [
        ([36, 50, 70], [89, 255, 255])
    ],
    "yellow": [
        ([20, 100, 100], [35, 255, 255])
    ]
}

for color_name, ranges in color_ranges.items():
    mask = None

    for lower, upper in ranges:
        lower = np.array(lower)
        upper = np.array(upper)
        temp_mask = cv2.inRange(hsv, lower, upper)
        mask = temp_mask if mask is None else mask + temp_mask

    # ノイズ除去（モルフォロジー処理）
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 輪郭ごとに処理
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:
        if cv2.contourArea(cnt) < 1000:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            image,
            color_name,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

  # 色名を表示
cv2.imshow("Color Detection Result", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
