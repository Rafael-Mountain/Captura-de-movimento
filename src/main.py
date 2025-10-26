import cv2
import mediapipe as mp
import numpy as np

# Inicializa MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Converte BGR -> RGB para MediaPipe
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = hands.process(image)

        # Volta para BGR
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2:
            index_tips = []
            thumb_tips = []

            # Captura coordenadas normalizadas
            for hand_landmarks in results.multi_hand_landmarks:
                x_index = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].x
                y_index = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].y
                x_thumb = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP].x
                y_thumb = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP].y

                index_tips.append((x_index, y_index))
                thumb_tips.append((x_thumb, y_thumb))

            h, w, _ = image.shape

            # Converte para pixels
            ix1, iy1 = int(index_tips[0][0] * w), int(index_tips[0][1] * h)
            ix2, iy2 = int(index_tips[1][0] * w), int(index_tips[1][1] * h)
            tx1, ty1 = int(thumb_tips[0][0] * w), int(thumb_tips[0][1] * h)
            tx2, ty2 = int(thumb_tips[1][0] * w), int(thumb_tips[1][1] * h)

            # Cria paralelogramo entre indicador e polegar das duas mãos
            pts = np.array([
                [ix1, iy1],  # vértice 1
                [tx1, ty1],  # vértice 2
                [tx2, ty2],  # vértice 3
                [ix2, iy2]   # vértice 4
            ], dtype=np.int32)

            # Cria máscara do paralelogramo
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)

            # Cria cópia para glitch
            glitched_frame = image.copy()

            # Glitch horizontal em blocos de 5 pixels
            # for i in range(0, h, 5):
            #     shift = np.random.randint(-15, 15)
            #     glitched_frame[i:i+5] = np.roll(glitched_frame[i:i+5], shift, axis=1)

            for i in range(0, w, 5):  # percorre blocos de 5 colunas
                shift = np.random.randint(-15, 15)
                glitched_frame[:, i:i+5] = np.roll(glitched_frame[:, i:i+5], shift, axis=0)

            # Troca de canais para efeito visual
            b, g, r = cv2.split(glitched_frame)
            glitched_frame = cv2.merge([r, b, g])

            # Aplica glitch apenas dentro do paralelogramo
            image = np.where(mask[:, :, None] == 255, glitched_frame, image)

            # Desenha contorno do paralelogramo
            # cv2.polylines(image, [pts], isClosed=True, color=(0,0,0), thickness=0)

        # Mostra resultado
        cv2.imshow('Glitch Hands', image)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC para sair
            break

cap.release()
cv2.destroyAllWindows()
