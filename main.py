import asyncio
import os
import logging
import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from PIL import Image
from io import BytesIO

# utils.py から必要な関数をインポート
from utils import download_model_from_s3, process_image_and_predict

# ロガー設定
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 環境変数
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "your-s3-bucket-name")
MODEL_S3_KEY = os.getenv("MODEL_S3_KEY", "face_count_model.pth")
MODEL_LOCAL_PATH = "/tmp/face_count_model.pth"

# Pydantic モデル定義
class PredictionResult(BaseModel):
    filename: str
    face_count: int
    message: str

# グローバル変数としてモデルとデバイスを初期化
model = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# FastAPI アプリケーションの初期化
app = FastAPI(
    title="Face Count Inference API",
    description="顔検出とカウントの推論サービス（PyTorch JITモデル利用）",
    version="1.0.0",
)

# --- ライフサイクルイベント ---

@app.on_event("startup")
async def startup_event():
    """
    アプリケーション起動時にモデルファイルをS3からダウンロードし、ロードを試みる。
    ロード失敗はログに記録されるが、アプリのクラッシュは避ける。
    """
    global model
    
    logger.info(f"起動イベント開始。デバイス: {device}")

    try:
        # 1. S3からモデルをダウンロード (utils.pyでダミーモデルも生成される)
        await download_model_from_s3(S3_BUCKET_NAME, MODEL_S3_KEY, MODEL_LOCAL_PATH)
        logger.info(f"モデルファイルのダウンロード/生成が完了しました。")

        # 2. モデルのロードを試行
        try:
            # JIT形式のモデルをロード
            loaded_model = torch.jit.load(MODEL_LOCAL_PATH, map_location=device)
            loaded_model.eval() # 評価モードに設定
            model = loaded_model # グローバル変数に代入
            logger.info("モデルのロードと評価モード設定が完了しました。")
        except Exception as e:
            # ロードエラーが発生した場合、ログに記録し、モデルはNoneのまま維持
            logger.error(f"モデルのロード中に致命的なエラーが発生しました。'{e}'。推論はダミー結果を返します。", exc_info=True)
            # modelはNoneのまま (初期値)

    except Exception as e:
        logger.error(f"S3/起動処理中に予期せぬエラーが発生しました: {e}", exc_info=True)
        # modelはNoneのまま (初期値)


# --- エンドポイント定義 ---

@app.post("/predict/face-count", response_model=PredictionResult)
async def predict_face_count(file: UploadFile = File(...)):
    """
    画像ファイルを受け取り、含まれる顔の数を推論します。
    モデルロードに失敗している場合でも、utils.pyのフォールバックによりダミー結果を返します。
    """
    global model
    
    try:
        # 1. ファイルを読み込み、PIL Imageオブジェクトに変換
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert("RGB")
        
        # 2. 推論の実行 (utils.pyでモデルの有無に応じた処理が実行されます)
        face_count = process_image_and_predict(model, image, device)
        
        # 3. 結果の返却
        message_prefix = "モデルが正常にロードされていませんが、" if model is None else ""
        return PredictionResult(
            filename=file.filename,
            face_count=face_count,
            message=f"{message_prefix}画像 '{file.filename}' から {face_count} 個の顔が検出されました。(ダミー推論)"
        )

    except Exception as e:
        logger.error(f"推論中に予期せぬエラーが発生しました: {e}", exc_info=True)
        # ユーザーに表示される500エラー
        raise HTTPException(
            status_code=500,
            detail=f"推論中に予期せぬエラーが発生しました: {e}"
        )