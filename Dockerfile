# ベースイメージとしてPythonの軽量版を使用
FROM python:3.10-slim

# 依存関係をインストールする前に、作業ディレクトリを設定
WORKDIR /app

# 依存関係ファイルをコンテナにコピー
COPY requirements.txt .

# 依存関係をインストール
RUN pip install --no-cache-dir -r requirements.txt

# 推論サービスファイルとモデルファイルをコンテナにコピー
# inference_service.py: Pythonスクリプト
# resnet_face_count_final.pth: 訓練済みモデルの重み
COPY inference_service.py .
COPY resnet_face_count_final.pth .

# テスト用の画像ファイルをコンテナにコピー (重要!)
# 実行する全ての画像ファイル名をここに明示的に追加します。
COPY test_image_with_faces.jpg .
COPY test_image_with_faces1.jpg .
COPY test_image_with_faces2.jpg .

# コンテナ起動時に実行するコマンド
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8080", "inference_service:app"]

#NVIDIA公式のPyTorchイメージをベースとして使用

#CUDA環境が含まれているため、GPUが利用可能であれば自動的に使用されます。

FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

#環境変数の設定 (AWSリージョンは適切なものに変更してください)

ENV AWS_REGION=ap-northeast-1
ENV PYTHONUNBUFFERED 1

#作業ディレクトリの設定

WORKDIR /app

#Pythonの依存関係をインストール

COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

#アプリケーションのコードをコンテナにコピー

#app.py、inference_service.py、およびその他のファイルを含める

COPY . /app

#FastAPIアプリケーションがリッスンするポートを公開

EXPOSE 8000

#GunicornとUvicornを使用して、本番環境向けのFastAPIアプリケーションを起動

#Uvicorn Workerを使用し、ポート8000でリッスンします。

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]