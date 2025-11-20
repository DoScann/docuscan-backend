import cv2
import numpy as np
import base64
import io
from flask import Flask, render_template, request

app = Flask(__name__)

def order_points(pts):
    """
    네 개의 점(contours)을 받아와서
    (상단-왼쪽, 상단-오른쪽, 하단-오른쪽, 하단-왼쪽) 순서로 정렬합니다.
    """
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)] # 상단-왼쪽 (x+y가 가장 작음)
    rect[2] = pts[np.argmax(s)] # 하단-오른쪽 (x+y가 가장 큼)

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)] # 상단-오른쪽 (x-y가 가장 작음)
    rect[3] = pts[np.argmax(diff)] # 하단-왼쪽 (x-y가 가장 큼)

    return rect

def process_image(image_bytes):
    """
    이미지 바이트를 받아서 OpenCV로 문서 보정 및 선명화 작업을 수행합니다.
    """
    try:
        # 1. 바이트 데이터를 OpenCV 이미지로 변환
        nparr = np.frombuffer(image_bytes, np.uint8)
        img_orig = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # 원본 이미지 비율 유지를 위해 높이 800px 기준으로 리사이즈 (너무 크면 느림)
        ratio = 800.0 / img_orig.shape[0]
        img = cv2.resize(img_orig, None, fx=ratio, fy=ratio)

        # 2. 그레이스케일, 블러, 캐니 엣지 (문서 외곽선 찾기)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 75, 200)

        # 3. 외곽선(contours) 찾기
        contours, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        # 외곽선을 면적 순으로 정렬
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

        screenCnt = None # 문서의 네 모서리 좌표

        # 4. 외곽선 순회하며 네 개의 꼭짓점 찾기
        for c in contours:
            peri = cv2.arcLength(c, True) # 외곽선 둘레
            approx = cv2.approxPolyDP(c, 0.02 * peri, True) # 둘레의 2% 오차로 꼭짓점 근사

            # 꼭짓점이 4개인 외곽선을 찾으면 (사각형)
            if len(approx) == 4:
                screenCnt = approx
                break

        # 5. 네 모서리를 못 찾았으면 원본 이미지 반환
        if screenCnt is None:
            print("문서의 네 모서리를 찾는 데 실패했습니다.")
            _, buffer = cv2.imencode('.jpg', img_orig)
            return buffer.tobytes()

        # 6. 네 모서리를 찾았으면, perspective transform (비스듬한 걸 평평하게)

        # 정렬된 4개 꼭짓점 좌표 (원본 비율에 맞게 다시 계산)
        pts = order_points(screenCnt.reshape(4, 2) / ratio)

        (tl, tr, br, bl) = pts

        # 변환될 이미지의 너비와 높이 계산
        widthA = np.linalg.norm(br - bl)
        widthB = np.linalg.norm(tr - tl)
        maxWidth = max(int(widthA), int(widthB))

        heightA = np.linalg.norm(tr - br)
        heightB = np.linalg.norm(tl - bl)
        maxHeight = max(int(heightA), int(heightB))

        # 변환 후의 4개 꼭짓점 좌표 (새로운 이미지 크기에 맞게)
        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]], dtype="float32")

        # 변환 행렬 계산 및 적용
        M = cv2.getPerspectiveTransform(pts, dst)
        warped = cv2.warpPerspective(img_orig, M, (maxWidth, maxHeight))

        # 7. 글자 선명하게 (Adaptive Thresholding)
        warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        sharpened = cv2.adaptiveThreshold(warped_gray, 255,
                                          cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 21, 10)

        # 8. 처리된 이미지를 다시 바이트로 변환하여 반환
        _, buffer = cv2.imencode('.jpg', sharpened)
        return buffer.tobytes()

    except Exception as e:
        print(f"이미지 처리 중 오류 발생: {e}")
        # 오류 발생 시 원본 이미지 바이트 반환 (안전장치)
        return image_bytes


@app.route('/')
def index():
    """메인 페이지 (HTML)를 보여줍니다."""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """이미지 업로드를 처리합니다."""
    if 'file' not in request.files:
        return "파일이 없습니다."

    file = request.files['file']

    if file.filename == '':
        return "파일이 선택되지 않았습니다."

    if file:
        # 파일 내용을 바이트로 읽기
        image_bytes = file.read()

        # 이미지 처리 함수 호출
        processed_bytes = process_image(image_bytes)

        # 처리된 이미지를 base64로 인코딩하여 HTML에 전달
        img_data = base64.b64encode(processed_bytes).decode('utf-8')

        # 원본 이미지도 base64로 인코딩하여 함께 전달 (비교용)
        orig_data = base64.b64encode(image_bytes).decode('utf-8')

        return render_template('index.html',
                               original_image=orig_data,
                               processed_image=img_data)

if __name__ == '__main__':
    app.run(debug=True)