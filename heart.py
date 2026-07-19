import cv2
import mediapipe as mp
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import numpy as np
import math
import threading
import time

# ==========================================
# KONFIGURASI & INISIALISASI
# ==========================================
WIDTH, HEIGHT = 1000, 700
NUM_PARTICLES = 1500  

lock = threading.Lock()
shared_data = {
    "mode": 1,
    "target_x": 0.0,
    "target_y": 0.0,
    "target_z": -12.0,
    "frame": None,
    "running": True,
    "camera_active": False
}

# ==========================================
# GENERASI DATA BENTUK (PARTIKEL 3D)
# ==========================================
# Mode 1: Kosmos / Space (Partikel acak)
pos_space = np.random.uniform(-4.0, 4.0, (NUM_PARTICLES, 3)).astype(np.float32)
colors_space = np.tile([0.2, 0.6, 1.0, 0.8], (NUM_PARTICLES, 1)).astype(np.float32)

# Mode 2: Saturnus (Bola Inti + Cincin)
pos_planet = np.zeros((NUM_PARTICLES, 3), dtype=np.float32)
colors_planet = np.zeros((NUM_PARTICLES, 4), dtype=np.float32)
NUM_SPHERE = 700  

# Bola Inti Planet
for i in range(NUM_SPHERE):
    phi = np.random.uniform(0, 2 * np.pi)
    costheta = np.random.uniform(-1, 1)
    theta = np.arccos(costheta)
    r = 1.3  
    pos_planet[i, 0] = r * np.sin(theta) * np.cos(phi)
    pos_planet[i, 1] = r * np.sin(theta) * np.sin(phi)
    pos_planet[i, 2] = r * np.cos(theta)
    colors_planet[i] = [1.0, 0.5, 0.1, 0.9]

# Cincin Planet
for i in range(NUM_SPHERE, NUM_PARTICLES):
    theta = np.random.uniform(0, 2 * np.pi)
    r = np.random.uniform(1.8, 3.8)  
    pos_planet[i, 0] = r * np.cos(theta)
    pos_planet[i, 1] = np.random.uniform(-0.05, 0.05)  
    pos_planet[i, 2] = r * np.sin(theta)
    colors_planet[i] = [1.0, 0.8, 0.3, 0.75]

# Mode 3: Tulisan "I LOVE YOU"
text_img = np.zeros((200, 800), dtype=np.uint8)
cv2.putText(text_img, "I LOVE YOU", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 3.2, 255, 10, cv2.LINE_AA)
y_indices, x_indices = np.where(text_img > 0)

if len(x_indices) > 0:
    x_center = (x_indices.min() + x_indices.max()) / 2.0
    y_center = (y_indices.min() + y_indices.max()) / 2.0
    x_text = (x_indices - x_center) / 80.0
    y_text = -(y_indices - y_center) / 80.0 
    z_text = np.random.uniform(-0.1, 0.1, len(x_text))
    text_points = np.stack((x_text, y_text, z_text), axis=-1)
    
    replace_flag = len(text_points) < NUM_PARTICLES
    chosen_indices = np.random.choice(len(text_points), NUM_PARTICLES, replace=replace_flag)
    pos_text = text_points[chosen_indices].astype(np.float32)
else:
    pos_text = np.random.uniform(-2.0, 2.0, (NUM_PARTICLES, 3)).astype(np.float32)

colors_text = np.tile([0.0, 0.85, 1.0, 0.95], (NUM_PARTICLES, 1)).astype(np.float32)

# Mode 4: Bentuk Hati / Love
pos_heart = np.zeros((NUM_PARTICLES, 3), dtype=np.float32)
colors_heart = np.tile([1.0, 0.15, 0.45, 0.95], (NUM_PARTICLES, 1)).astype(np.float32)

for i in range(NUM_PARTICLES):
    t = np.random.uniform(-np.pi, np.pi)
    p = np.random.uniform(-np.pi, np.pi)
    
    x = 2.0 * (np.sin(t) ** 3)
    y = 2.0 * np.cos(t) - 0.7 * np.cos(2*t) - 0.3 * np.cos(3*t) - 0.1 * np.cos(4*t)
    z = np.sin(p) * 0.35 * (1.0 - abs(x) / 3.0)
    
    pos_heart[i, 0] = x * 0.85
    pos_heart[i, 1] = (y * 0.85) + 0.3  
    pos_heart[i, 2] = z

current_pos = np.copy(pos_space).astype(np.float32)
target_pos = np.copy(pos_space).astype(np.float32)
current_colors = np.copy(colors_space).astype(np.float32)
target_colors = np.copy(colors_space).astype(np.float32)

# ==========================================
# FUNGSI LOGIKA DETEKSI GESTUR
# ==========================================
def hitung_mode_gestur(hand_landmarks):
    tips = [8, 12, 16, 20]  
    pips = [6, 10, 14, 18]
    jari_berdiri = [
        hand_landmarks.landmark[t].y < (hand_landmarks.landmark[p].y - 0.01)
        for t, p in zip(tips, pips)
    ]
    
    if sum(jari_berdiri) == 0: 
        return 4  # Genggam / Kepal -> Hati
    if jari_berdiri[0] and not any(jari_berdiri[1:]):
        return 2  # 1 Jari (Telunjuk) -> Saturnus
    if jari_berdiri[0] and jari_berdiri[1] and not jari_berdiri[2] and not jari_berdiri[3]:
        return 3  # 2 Jari (Peace) -> Teks I LOVE YOU
    return 1  # Default -> Kosmos

# ==========================================
# THREAD BACKGROUND: PROSES KAMERA & AI
# ==========================================
def open_camera():
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for backend in backends:
        for idx in range(4):
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    return cap
                cap.release()
    return None

def camera_thread_func():
    cap = open_camera()
        
    if cap is None or not cap.isOpened():
        print("\n=======================================================")
        print("[INFO] Kamera fisik tidak terdeteksi / diblokir izin Windows.")
        print("[KONTROL MANUAL AKTIF]:")
        print(" -> Tekan tombol keyboard [1] = Kosmos")
        print(" -> Tekan tombol keyboard [2] = Saturnus 3D")
        print(" -> Tekan tombol keyboard [3] = Teks I LOVE YOU")
        print(" -> Tekan tombol keyboard [4] = Bentuk Hati / Love")
        print(" -> Gerakkan Mouse untuk memindahkan posisi 3D di layar!")
        print(" -> Scroll Mouse Wheel untuk zoom in/out kedalaman Z!")
        print("=======================================================\n")
        with lock:
            shared_data["camera_active"] = False
        return

    with lock:
        shared_data["camera_active"] = True

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)   
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    while shared_data["running"]:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)  
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        local_mode = 1
        local_x, local_y, local_z = 0.0, 0.0, -12.0

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )
                local_mode = hitung_mode_gestur(hand_landmarks)
                
                wrist = hand_landmarks.landmark[0]
                local_x = (wrist.x - 0.5) * 10.0 
                local_y = -(wrist.y - 0.5) * 7.0 
                
                pinky_mcp = hand_landmarks.landmark[17]
                distance = math.sqrt((wrist.x - pinky_mcp.x)**2 + (wrist.y - pinky_mcp.y)**2)
                raw_z = -10.0 - (1.0 / (distance + 0.01)) * 0.2
                local_z = max(-18.0, min(-7.0, raw_z))

        with lock:
            shared_data["mode"] = local_mode
            shared_data["target_x"] = local_x
            shared_data["target_y"] = local_y
            shared_data["target_z"] = local_z
            shared_data["frame"] = frame

    cap.release()

# Jalankan Thread Kamera
camera_thread = threading.Thread(target=camera_thread_func, daemon=True)
camera_thread.start()

time.sleep(0.3)

# ==========================================
# MAIN THREAD: RENDERING GRAFIS 3D
# ==========================================
pygame.init()
pygame.display.set_mode((WIDTH, HEIGHT), DOUBLEBUF | OPENGL)
pygame.display.set_caption("Space Gesture Controller - NebulaHeart 3D")

glMatrixMode(GL_PROJECTION)
glLoadIdentity()
gluPerspective(45, (WIDTH / HEIGHT), 0.1, 50.0)
glMatrixMode(GL_MODELVIEW)
glEnable(GL_DEPTH_TEST)
glEnable(GL_BLEND)
glBlendFunc(GL_SRC_ALPHA, GL_ONE)
glEnable(GL_POINT_SMOOTH)
glHint(GL_POINT_SMOOTH_HINT, GL_NICEST)

clock = pygame.time.Clock()
rotation_angle = 0.0
hand_x, hand_y, hand_z = 0.0, 0.0, -12.0

# State kontrol manual jika kamera tidak aktif
manual_mode = 1
manual_x, manual_y, manual_z = 0.0, 0.0, -12.0

while shared_data["running"]:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
            shared_data["running"] = False
        elif event.type == KEYDOWN:
            if event.key == K_1:
                manual_mode = 1
            elif event.key == K_2:
                manual_mode = 2
            elif event.key == K_3:
                manual_mode = 3
            elif event.key == K_4:
                manual_mode = 4
        elif event.type == MOUSEMOTION:
            mx, my = event.pos
            manual_x = (mx / WIDTH - 0.5) * 10.0
            manual_y = -(my / HEIGHT - 0.5) * 7.0
        elif event.type == MOUSEBUTTONDOWN:
            if event.button == 4:  # Scroll Up -> Zoom in
                manual_z = min(-6.0, manual_z + 0.8)
            elif event.button == 5:  # Scroll Down -> Zoom out
                manual_z = max(-22.0, manual_z - 0.8)

    with lock:
        camera_active = shared_data["camera_active"]
        if camera_active:
            current_mode = shared_data["mode"]
            target_hand_x = shared_data["target_x"]
            target_hand_y = shared_data["target_y"]
            target_hand_z = shared_data["target_z"]
        else:
            current_mode = manual_mode
            target_hand_x = manual_x
            target_hand_y = manual_y
            target_hand_z = manual_z
        frame = shared_data["frame"]

    if frame is not None:
        mode_labels = {
            1: "ROTASI KOSMOS (Terbuka)", 
            2: "SATURNUS 3D (Satu Jari)", 
            3: "TEKS I LOVE YOU (Peace)", 
            4: "BENTUK HATI / LOVE (Kepal)"
        }
        cv2.putText(
            frame, f"MODE: {mode_labels.get(current_mode, 'KOSMOS')}", 
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
        )
        cv2.imshow("Hand Sensor Monitor", frame)
        
        if cv2.getWindowProperty("Hand Sensor Monitor", cv2.WND_PROP_VISIBLE) < 1:
            shared_data["running"] = False
            
        if cv2.waitKey(1) & 0xFF == ord('q'):
            shared_data["running"] = False

    glClearColor(0.02, 0.02, 0.05, 1.0)
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()

    hand_x += (target_hand_x - hand_x) * 0.25
    hand_y += (target_hand_y - hand_y) * 0.25
    hand_z += (target_hand_z - hand_z) * 0.25

    if current_mode == 1:
        target_pos = pos_space
        target_colors = colors_space
        rotation_angle += 0.5 
    elif current_mode == 2:
        target_pos = pos_planet
        target_colors = colors_planet
        rotation_angle += 2.0 
    elif current_mode == 3:
        target_pos = pos_text
        target_colors = colors_text
        rotation_angle = 0.0  
    elif current_mode == 4:
        target_pos = pos_heart
        target_colors = colors_heart
        rotation_angle += 1.5  

    current_pos += (target_pos - current_pos) * 0.15
    current_colors += (target_colors - current_colors) * 0.15

    if current_mode in [2, 3, 4]:
        glTranslatef(hand_x, hand_y, hand_z)
        if current_mode == 2:
            glRotatef(25, 1.0, 0.0, 0.5)
    else:
        glTranslatef(0.0, 0.0, -12.0)
    
    glRotatef(rotation_angle, 0.0, 1.0, 0.0)

    glDepthMask(GL_FALSE)
    glPointSize(4.5)  

    glEnableClientState(GL_VERTEX_ARRAY)
    glEnableClientState(GL_COLOR_ARRAY)

    glVertexPointer(3, GL_FLOAT, 0, np.ascontiguousarray(current_pos, dtype=np.float32))
    glColorPointer(4, GL_FLOAT, 0, np.ascontiguousarray(current_colors, dtype=np.float32))

    glDrawArrays(GL_POINTS, 0, NUM_PARTICLES)

    glDisableClientState(GL_COLOR_ARRAY)
    glDisableClientState(GL_VERTEX_ARRAY)
    glDepthMask(GL_TRUE)

    pygame.display.flip()
    clock.tick(60)

cv2.destroyAllWindows()
pygame.quit()
if camera_thread.is_alive():
    camera_thread.join(timeout=1.0)