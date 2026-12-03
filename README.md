# DM4 → TIF 変換・画像処理ツール

Gatan DigitalMicrograph の `.dm3` / `.dm4` を、強度値そのまま（無加工）の TIF に変換し、
コントラスト・ROI・スケールバーを付けた画像を作る Streamlit アプリです（日本語 / English 切替あり）。

- **プレビュー**: 複数ファイルを一覧（TEM / STEM / 回折 / スペクトル / スタックなどを自動判別、スタックはスライダー）
- **① 変換**: dm4 → 無加工 TIF（ピクセルサイズ・強度校正・撮影条件を TIF と .json に保存。スペクトルは CSV）
- **② 画像処理**: コントラスト/ブライトネス、画像上での ROI 指定、スケールバー ON/OFF、一括適用

## オンライン版（Streamlit Community Cloud）
1. このフォルダの内容を GitHub リポジトリに push
2. https://share.streamlit.io → *Create app* → リポジトリを選び、Main file path に `dm4_tif_tool.py` を指定 → Deploy
3. オンラインでは「ファイルをアップロード → zip でダウンロード」方式になります（自動判定）。
   アップロード上限は `.streamlit/config.toml` の `maxUploadSize`（MB）。無料枠のメモリは約 1 GB なので、大きなスタックは少数ずつ。

## ローカルで使う（フォルダ参照・保存先指定・📁参照ボタンが使えます）
```
pip install -r requirements.txt
streamlit run dm4_tif_tool.py
```
オンライン/ローカルの強制切替: 環境変数 `DM4_ONLINE=1`（オンライン方式）/ `DM4_ONLINE=0`（ローカル方式）。

## 注意
- 未公開データを含む dm4 は、オンライン版にアップロードすると外部サーバーを経由します。公開してよい画像のみ使うか、ローカル版を使ってください。
- 画像処理済みの TIF は表示用です。定量解析には無加工 TIF を使ってください。
