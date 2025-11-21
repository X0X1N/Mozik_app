# face_embedder.py

import numpy as np
import cv2

try:
    # insightface 설치가 되어 있어야 한다:
    #   python -m pip install insightface onnxruntime
    from insightface.app import FaceAnalysis
except ImportError:
    FaceAnalysis = None

_ARC_APP = None


def _get_app():
    """
    ArcFace 기반 InsightFace FaceAnalysis 객체를 하나만 만들어 캐싱하는 함수이다.
    """
    global _ARC_APP

    if _ARC_APP is not None:
        return _ARC_APP

    if FaceAnalysis is None:
        # insightface가 설치되어 있지 않으면 바로 에러를 던진다.
        raise RuntimeError("insightface 패키지가 설치되어 있지 않음이다.")

    # name="buffalo_l" : 일반적으로 가장 많이 쓰이는 ArcFace + RetinaFace 조합이다.
    # ctx_id=-1       : CPU 사용 (GPU가 있으면 0으로 바꿔도 된다.)
    # det_size        : 얼굴 검출 입력 크기
    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))

    _ARC_APP = app
    return _ARC_APP


def get_embedding(bgr_face_np: np.ndarray) -> np.ndarray:
    """
    BGR 얼굴 이미지를 받아 ArcFace 임베딩(512차원)을 반환하는 함수이다.
    - bgr_face_np : OpenCV BGR 이미지 (얼굴만 잘린 crop 이면 가장 좋다.)
    - 리턴        : shape (512,) float32 numpy 배열
    """
    app = _get_app()

    if bgr_face_np is None or bgr_face_np.size == 0:
        raise RuntimeError("빈 얼굴 이미지임이다.")

    # InsightFace는 RGB를 사용하므로 변환한다.
    rgb = cv2.cvtColor(bgr_face_np, cv2.COLOR_BGR2RGB)

    # 얼굴 검출 + 정렬 + 임베딩까지 한 번에 수행한다.
    faces = app.get(rgb)

    if not faces:
        raise RuntimeError("얼굴을 찾지 못했음이다.")

    # 여러 개라면 첫 번째 얼굴만 사용한다.
    face = faces[0]

    if not hasattr(face, "normed_embedding") or face.normed_embedding is None:
        raise RuntimeError("임베딩을 추출하지 못했음이다.")

    emb = np.asarray(face.normed_embedding, dtype=np.float32)
    return emb
