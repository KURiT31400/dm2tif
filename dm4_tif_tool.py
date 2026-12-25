"""
DM4 → TIF 変換 + 画像処理ツール (Streamlit)

起動:
    streamlit run dm4_tif_tool.py

必要ライブラリ: streamlit, numpy, pillow, tifffile   (pip install -r requirements.txt)
dm4 の読み込みは自前実装（ncempy / hyperspy 不要）。

タブ① 変換   : dm4/dm3 → 無加工 TIF（元の強度値・元のビット深度のまま）を一括変換
                ピクセルサイズ・単位・強度校正・撮影条件を TIF に埋め込み、全タグを同名 .json にも保存
タブ② 画像処理: TIF を読み込み、コントラスト/ブライトネス・ROI・スケールバー(ON/OFF)を適用して
                別ファイルとして保存（元の TIF は変更しない）。フォルダ内の一括適用も可能
"""
import io
import json
import math
import os
import struct
from pathlib import Path

import numpy as np
import streamlit as st
import tifffile
from PIL import Image, ImageDraw, ImageFont


# =====================================================================
# 多言語 (日本語 / English)
# =====================================================================
_EN = {
    "DM4 → TIF 変換・画像処理ツール": "DM4 → TIF Converter & Image Processing Tool",
    "⬆ ページ上部へ戻る": "⬆ Back to top",
    "複数の dm4/dm3 を一覧で確認するだけのタブです（何も保存しません）。ここで選択（✔）したファイルは、タブ①の変換に自動で引き継がれます。":
        "This tab is only for browsing multiple dm4/dm3 files (nothing is saved). Files checked (✔) here are automatically carried over to the conversion in tab ①.",
    "入力": "Input", "フォルダ指定": "Folder", "ファイルをアップロード": "Upload files",
    "dm4 のあるフォルダ": "Folder containing dm4 files", "サブフォルダも含める": "Include subfolders",
    "フォルダが見つかりません": "Folder not found", "dm4 / dm3（複数可）": "dm4 / dm3 (multiple allowed)",
    "ファイルを読み込み中…": "Loading files…", "表示する種類": "Types to show",
    "スタック": "Stack", "すべて": "All", "スタックのみ": "Stacks only", "単一画像のみ": "Single images only",
    "列数": "Columns", "全選択": "Select all", "全解除": "Deselect all", "表示中のファイルのみ": "Visible files only",
    "変換対象": "Convert",
    "拡大表示（スタックはスライダーで重ねた画像を切り替え）": "Enlarged view (use the slider to step through stacks)",
    "（選択しない）": "(none)", "スライス番号": "Slice number",
    "スライスごとに自動コントラスト": "Auto-contrast per slice", "撮影条件": "Acquisition conditions",
    "フォルダを指定するか、ファイルをアップロードしてください。": "Specify a folder or upload files.",
    "強度値は dm4 の生データのまま保存。ピクセルサイズ・強度校正・撮影条件は TIF に埋め込み、全タグは同名 .json にも保存します。":
        "Intensity values are saved exactly as in the dm4 (unprocessed). Pixel size, intensity calibration and acquisition conditions are embedded in the TIF; all tags are also saved to a .json file of the same name.",
    "プレビューで選択したファイル": "Files selected in Preview",
    "プレビュータブでファイルを読み込み、✔ を付けると、ここに自動で入ります。": "Load files in the Preview tab and tick ✔; they will appear here automatically.",
    "保存フォルダ": "Output folder", "既存を上書き": "Overwrite existing", "JSON も保存": "Also save JSON",
    "変換を実行": "Run conversion",
    "TIF の選択": "Select TIF", "フォルダから選ぶ": "Pick from folder", "アップロード": "Upload",
    "TIF のあるフォルダ": "Folder containing TIFs", "画像": "Image", "TIF ファイル": "TIF file",
    "TIF を選択してください（タブ①で変換した TIF を想定）。": "Select a TIF (e.g. one converted in tab ①).",
    "画像情報（定量解析用の情報）": "Image info (for quantitative analysis)", "撮影条件:": "Acquisition conditions:",
    "埋め込み情報なし（ピクセルサイズは TIF の解像度タグから取得）": "No embedded info (pixel size taken from the TIF resolution tag)",
    "ROI: ドラッグで範囲指定／枠の中をドラッグで移動／四辺・四隅で大きさ変更／ダブルクリックで全体に戻す／Shift+ドラッグで枠内からでも新規指定":
        "ROI: drag to select / drag inside the box to move / drag edges or corners to resize / double-click to reset to the full image / Shift+drag to draw a new box even inside the current one",
    "**元画像**（ドラッグでROI指定）": "**Source image** (drag to set ROI)",
    "**コントラスト / ブライトネス**": "**Contrast / Brightness**",
    "表示範囲クリップ (パーセンタイル %)": "Display range clip (percentile %)",
    "ブライトネス": "Brightness", "コントラスト": "Contrast",
    "**ROI（出力範囲）**": "**ROI (output region)**",
    "x 始点": "x start", "y 始点": "y start", "x 終点": "x end", "y 終点": "y end",
    "幅 (px)": "Width (px)", "高さ (px)": "Height (px)", "ROI を全体に戻す": "Reset ROI to full image",
    "**スケールバー**": "**Scale bar**", "スケールバーを入れる": "Add scale bar",
    "ピクセルサイズ（TIF から自動取得。必要なら修正）": "Pixel size (read from the TIF; edit if needed)",
    "単位 ": "Unit ",
    "ピクセルサイズ/単位が TIF から取得できません。手動で設定してください。": "Pixel size/unit could not be read from the TIF. Please set them manually.",
    "バーの数値": "Bar value", "バーの単位": "Bar unit", "位置": "Position",
    "右下": "Bottom right", "左下": "Bottom left", "右上": "Top right", "左上": "Top left",
    "色": "Color", "白": "White", "黒": "Black",
    "バー太さ (px)": "Bar thickness (px)", "文字サイズ (px)": "Font size (px)", "余白 (px)": "Margin (px)",
    "数値・単位の文字を入れる": "Show value and unit text", "**出力**": "**Output**", "ビット深度": "Bit depth",
    "**保存**（元の TIF は変更されません）": "**Save** (the original TIF is not modified)",
    "ファイル名": "File name",
    "スケールバーなし版（_adj）も同時に保存": "Also save a version without scale bar (_adj)",
    "💾 指定フォルダに保存": "💾 Save to folder", "⬇ ブラウザでダウンロード": "⬇ Download via browser",
    "一括適用（現在の設定をフォルダ内の複数 TIF に適用）": "Batch apply (current settings to multiple TIFs in the folder)",
    "コントラスト・ブライトネス・スケールバー設定を各画像に適用します。バー長(px)は各画像のピクセルサイズから個別に計算します。表示範囲クリップは画像ごとにパーセンタイルで決まります。":
        "Applies the contrast/brightness/scale-bar settings to each image. The bar length (px) is computed per image from its own pixel size. The display range clip is determined per image by percentile.",
    "対象": "Targets", "ROI も適用する（オフなら全体）": "Apply the ROI too (off = whole image)",
    "一括保存フォルダ": "Batch output folder", "一括処理を実行": "Run batch",
    "出力": "Output", "備考": "Notes", "📁 参照": "📁 Browse", "値": "Value", "フォルダを選択": "Select folder",
    "ROI が画像範囲外です": "ROI is outside the image",
    "ピクセルサイズ/単位が不明のためスケールバーなし": "No scale bar: pixel size/unit unknown",
    "スキップ（既存）": "Skipped (already exists)",
    "画像/スペクトル/スタックが見つかりません": "No image/spectrum/stack found",
    "スタックではありません": "Not a stack",
    "プレビュータブで ✔ を付けたファイルの測定条件を一覧表示し、Excel / CSV / JSON に出力します。":
        "Lists the acquisition conditions of the files ticked (✔) in the Preview tab and exports them to Excel / CSV / JSON.",
    "プレビュータブでファイルを読み込み、✔ を付けてください。": "Load files in the Preview tab and tick ✔.",
    "測定条件を読み込み中…": "Loading acquisition conditions…",
    "**{n}** 個のファイル": "**{n}** file(s)",
    "詳細（全タグ）": "Details (all tags)", "ファイル": "File",
    "タグ名で絞り込み（例: Voltage, Exposure）": "Filter by tag name (e.g. Voltage, Exposure)",
    "{d} に保存しました: {names}": "Saved to {d}: {names}",
    "測定条件": "Acquisition conditions", "全タグ": "All tags", "タグ": "Tag",
    "種類": "Type", "サイズ (px)": "Size (px)", "データ型": "Data type", "画素サイズ": "Pixel size", "単位": "Unit",
    "スタック枚数": "Stack slices", "倍率": "Magnification", "加速電圧": "Voltage", "動作モード": "Operation mode",
    "照射モード": "Illumination mode", "結像モード": "Imaging mode", "信号": "Signal", "カメラ/検出器": "Camera/Detector",
    "露光時間 (s)": "Exposure (s)", "ドウェルタイム": "Dwell time", "取得日": "Acquisition date", "取得時刻": "Acquisition time",
    "ステージ X": "Stage X", "ステージ Y": "Stage Y", "ステージ Z": "Stage Z", "ステージ α": "Stage α",
    "**出力**": "**Output**",
    "表示する画像を作成中…": "Creating images to display…",
    "「表示する種類」を選ぶと、その種類の画像だけを表示します。": "Select \"Types to show\" to display only those images.",
    "表示用の画像も同時に保存（8 bit・自動コントラスト・PPT 貼り付け用、display フォルダ）":
        "Also save display images (8-bit, auto-contrast, for PowerPoint; 'display' folder)",
    "無加工 TIF とは別に保存します。定量解析には無加工 TIF を使用してください。":
        "Saved separately from the raw TIF. Use the raw TIF for quantitative analysis.",
    "表示用の形式": "Display format", "スケールバー": "Scale bar",
    "スタックは表示用画像なし": "No display image for stacks",
    "display": "display",
    "オンライン版: ファイルをアップロードして使います（保存はダウンロード）。サイズが大きい場合はファイルを少数ずつ読み込んでください。":
        "Online version: upload files to use it (results are saved via download). For large files, load only a few at a time.",
    "⬇ 変換結果を zip でダウンロード": "⬇ Download converted files (zip)",
    "タブ②で、ここで変換した TIF をそのまま画像処理できます。": "You can process the converted TIFs directly in tab ②.",
    "{ok}/{n} 個を変換しました": "Converted {ok}/{n} file(s)",
    "変換したTIFを使う": "Use converted TIFs", "TIF ファイル（複数可）": "TIF files (multiple allowed)",
    "一括適用（現在の設定を読み込み済みの全 TIF に適用 → zip）": "Batch apply (current settings to all loaded TIFs → zip)",
    "⬇ 処理結果を zip でダウンロード": "⬇ Download processed files (zip)",
    # 動的文字列のテンプレート（TF で使用）
    "【{kind}】": "[{kind}]",
    "📚 スタック {n} 枚": "📚 Stack {n} slices",
    "{k}（{n}）": "{k} ({n})",
    "スタック（スライスが重なったファイル）: {n} 個": "Stacks (files with stacked slices): {n}",
    "{d}: 読み込めません（{e}）": "{d}: cannot be read ({e})",
    "表示中 **{a} / {b}** 個、変換対象 **{c}** 個（表示中で ✔ のものがタブ①の変換に引き継がれます）":
        "Showing **{a} / {b}**, to convert **{c}** (visible files with ✔ are carried over to conversion in tab ①)",
    " [スタック {n} 枚]": " [stack {n} slices]",
    "スライス {sl} / {n}": "Slice {sl} / {n}",
    " ／ 軸位置 {v} {u}": " / axis position {v} {u}",
    "各スライスで自動コントラスト": "auto-contrast per slice",
    "全スライス共通のコントラスト（0.5–99.5%）": "common contrast for all slices (0.5–99.5%)",
    "  ※自動コントラスト（0.5–99.5%）": "  * auto-contrast (0.5–99.5%)",
    "プレビュータブで選択した {n} 個のファイルが対象です": "{n} file(s) selected in the Preview tab will be converted",
    "{n} 個のファイルが見つかりました": "{n} file(s) found",
    "エラー: {e}": "Error: {e}",
    "{ok}/{n} 個を {d} に保存しました": "Saved {ok}/{n} file(s) to {d}",
    "読み込みエラー: {e}": "Read error: {e}",
    "サイズ {w}×{h} px / dtype {dt} / 強度 min {mn}, max {mx}": "Size {w}×{h} px / dtype {dt} / intensity min {mn}, max {mx}",
    "**出力プレビュー**（{w}×{h} px）": "**Output preview** ({w}×{h} px)",
    "スケールバー: {label} = {px} px": "Scale bar: {label} = {px} px",
    "保存しました: {d} / {names}": "Saved: {d} / {names}",
    "保存エラー: {e}": "Save error: {e}",
    "{d} に保存しました": "Saved to {d}",
    "スケールバー長 {px:.1f}px が不適切（出力幅 {w}px）のためスケールバーなし":
        "No scale bar: bar length {px:.1f}px is unsuitable (output width {w}px)",
    "スペクトル {n} ch": "Spectrum {n} ch",
    " ×{n}枚(スタック)": " ×{n} slices (stack)",
    "2次元画像のみ対応です（shape={s}）": "Only 2-D images are supported (shape={s})",
    "未対応の DM バージョン: {v}": "Unsupported DM version: {v}",
    # 種類
    "TEM像": "TEM image", "STEM像": "STEM image", "回折": "Diffraction",
    "スペクトル": "Spectrum", "スペクトルイメージ": "Spectrum image", "補助像": "Auxiliary (drift etc.)",
}


def _lang():
    try:
        return st.session_state.get("lang", "ja")
    except Exception:
        return "ja"


_PATS = []


def _build_pats():
    import re as _re
    for ja, en in sorted(_EN.items(), key=lambda kv: -len(_re.sub(r"\{\w+(?::[^}]*)?\}", "", kv[0]))):  # 固定文字の多い（具体的な）パターンを先に
        if "{" in ja:
            rx = _re.escape(ja)
            rx = _re.sub(r"\\\{(\w+)(?::[^}]*)?\\\}", r"(?P<\1>.+?)", rx)
            _PATS.append((_re.compile("^" + rx + "$", _re.S), _re.sub(r"\{(\w+):[^}]*\}", r"{\1}", en)))


def T(s):
    """表示文字列を現在の言語に変換（登録のない文字列はそのまま）"""
    if _lang() != "en" or not isinstance(s, str):
        return s
    if s in _EN:
        return _EN[s]
    if not _PATS:
        _build_pats()
    for rx, en in _PATS:
        m = rx.match(s)
        if m:
            return en.format(**{k: T(v) for k, v in m.groupdict().items()})
    return s


def TF(template, **kw):
    return T(template).format(**kw)


_LABEL_KW = ("label", "help", "body", "text", "placeholder")
_WIDGETS_FMT = ("radio", "selectbox", "multiselect")
_ST_NAMES = ["dataframe", "button", "checkbox", "radio", "selectbox", "multiselect", "slider", "number_input",
             "text_input", "caption", "markdown", "info", "warning", "error", "success", "expander",
             "spinner", "download_button", "file_uploader", "write", "title", "subheader"]


def _wrap(fn, name, skip):
    def w(*a, **k):
        if _lang() == "en":
            a = list(a)
            for i in range(skip, min(len(a), skip + 1)):
                a[i] = T(a[i])
            for key in _LABEL_KW:
                if key in k:
                    k[key] = T(k[key])
            if name == "dataframe" and a and isinstance(a[0], list):
                a[0] = [{T(k_): (T(v_) if isinstance(v_, str) else v_) for k_, v_ in r_.items()} for r_ in a[0]]
            if name == "write":
                a = [T(x) if isinstance(x, str) else x for i, x in enumerate(a)]
            if name in _WIDGETS_FMT:
                ff = k.get("format_func", str)
                k["format_func"] = lambda o, _f=ff: T(_f(o))
                if k.get("key"):
                    # 選択肢の表示文字列が変わると Streamlit の画面側が古い表示のままになるため、英語表示では別キーのウィジェットを使い、
                    # 値は元のキーへ写して常に同期する（日本語に戻したとき・他の箇所が session_state[key] を読むとき用）
                    ss_ = st.session_state
                    key_, wk_, mk_ = k["key"], k["key"] + "__en", k["key"] + "__mirror"
                    if (wk_ not in ss_) or (key_ in ss_ and ss_.get(key_) != ss_.get(mk_, object())):
                        if key_ in ss_:
                            ss_[wk_] = ss_[key_]
                    k["key"] = wk_
                    res_ = fn(*a, **k)
                    ss_[key_] = res_
                    ss_[mk_] = res_
                    return res_
        return fn(*a, **k)
    w._i18n = True
    return w


def _install_i18n():
    """st.* と DeltaGenerator（列/コンテナ内のウィジェット）の表示文字列を自動で翻訳するラッパーを設置"""
    from streamlit.delta_generator import DeltaGenerator as _DG
    orig_st = st.__dict__.setdefault("_i18n_orig", {})
    for n in _ST_NAMES:
        if hasattr(st, n):
            orig_st.setdefault(n, getattr(st, n))
            setattr(st, n, _wrap(orig_st[n], n, 0))
    orig_dg = _DG.__dict__.get("_i18n_orig_dict")
    if orig_dg is None:
        orig_dg = {}
        _DG._i18n_orig_dict = orig_dg
    for n in _ST_NAMES:
        if hasattr(_DG, n):
            orig_dg.setdefault(n, getattr(_DG, n))
            setattr(_DG, n, _wrap(orig_dg[n], n, 1))


# =====================================================================
# DM3 / DM4 リーダー（numpy のみ）
# =====================================================================
_SIMPLE = {
    2: ("h", 2), 3: ("i", 4), 4: ("H", 2), 5: ("I", 4), 6: ("f", 4),
    7: ("d", 8), 8: ("?", 1), 9: ("c", 1), 10: ("b", 1), 11: ("q", 8), 12: ("Q", 8),
}
_NP = {2: "i2", 3: "i4", 4: "u2", 5: "u4", 6: "f4", 7: "f8", 8: "u1", 9: "u1",
       10: "i1", 11: "i8", 12: "u8"}


class _DMReader:
    def __init__(self, buf: bytes):
        self.b = buf
        self.p = 0
        self.tags = {}  # path -> value | ("__array__", dtype str, count, offset)

    def _u(self, fmt, n, big=True):
        v = struct.unpack((">" if big else "<") + fmt, self.b[self.p:self.p + n])[0]
        self.p += n
        return v

    def parse(self):
        ver = self._u("i", 4)
        if ver not in (3, 4):
            raise ValueError(f"未対応の DM バージョン: {ver}")
        self.i64 = ver == 4
        self._u("q" if self.i64 else "i", 8 if self.i64 else 4)  # root length
        self.le = self._u("i", 4) == 1
        self._group("")
        return self.tags

    def _len(self):
        return self._u("q", 8) if self.i64 else self._u("i", 4)

    def _group(self, path):
        self.p += 2  # sorted, open
        n = self._len()
        for i in range(n):
            ttype = self._u("B", 1)
            ll = self._u("H", 2)
            label = self.b[self.p:self.p + ll].decode("latin-1", "replace")
            self.p += ll
            if self.i64:
                self._u("q", 8)  # tag byte size
            key = label if label else str(i)
            sub = f"{path}.{key}" if path else key
            if ttype == 20:
                self._group(sub)
            elif ttype == 21:
                self._tag(sub)
            else:
                raise ValueError("不正なタグ種別")

    def _tag(self, path):
        assert self.b[self.p:self.p + 4] == b"%%%%"
        self.p += 4
        n = self._len()
        info = [self._len() for _ in range(n)]
        self.tags[path] = self._data(info, path)

    def _val(self, t):
        fmt, sz = _SIMPLE[t]
        v = struct.unpack(("<" if self.le else ">") + fmt, self.b[self.p:self.p + sz])[0]
        self.p += sz
        return v

    def _data(self, info, path=""):
        t = info[0]
        if t in _SIMPLE:
            return self._val(t)
        if t == 18:  # string
            ln = info[1]
            s = self.b[self.p:self.p + ln]
            self.p += ln
            return s.decode("utf-16-le" if ln % 2 == 0 and b"\x00" in s else "latin-1", "replace")
        if t == 15:  # struct
            types = [info[4 + 2 * k] for k in range(info[2])]
            return tuple(self._val(x) for x in types)
        if t == 20:  # array
            et = info[1]
            if et == 15:
                types = [info[5 + 2 * k] for k in range(info[3])]
                count = info[-1]
                self.p += sum(_SIMPLE[x][1] for x in types) * count
                return None
            count = info[2]
            esz = _SIMPLE[et][1]
            off = self.p
            self.p += esz * count
            dt = ("<" if self.le else ">") + _NP[et]
            if count > 4096 or path.endswith("ImageData.Data"):
                return ("__array__", dt, count, off)
            arr = np.frombuffer(self.b, dtype=dt, count=count, offset=off)
            if et == 4:  # uint16 配列 = 文字列（単位など）
                return "".join(chr(c) for c in arr)
            return arr.copy()
        raise ValueError(f"未対応のデータ型: {info}")


def _jsonable(v):
    if isinstance(v, (np.generic,)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, tuple):
        return [_jsonable(x) for x in v]
    return v


def read_dm(data: bytes, source_name: str = ""):
    """dm3/dm4 → (画像 ndarray[元dtype], meta dict, 全タグ dict)

    meta: pixel_size_x/y, pixel_unit, 強度校正(intensity_*), image_tags(撮影条件) など
    """
    rd = _DMReader(data)
    tags = rd.parse()
    cands = []
    for k, v in tags.items():
        if k.endswith("ImageData.Data") and isinstance(v, tuple) and v and v[0] == "__array__":
            prefix = k[: -len(".Data")]
            dims, i = [], 0
            while isinstance(tags.get(f"{prefix}.Dimensions.{i}"), (int, np.integer)):
                dims.append(int(tags[f"{prefix}.Dimensions.{i}"]))
                i += 1
            if len(dims) >= 1 and int(np.prod(dims)) == v[2]:
                is_thumb = tags.get(f"{prefix}.DataType") == 23  # RGB のサムネイル
                cands.append((not is_thumb, v[2], prefix, tuple(reversed(dims)), v))  # DM は x が最速 → (…, y, x)
    if not cands:
        raise ValueError("画像/スペクトル/スタックが見つかりません")
    cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
    _, _, prefix, shape, v = cands[0]
    arr = np.frombuffer(data, dtype=v[1], count=v[2], offset=v[3]).reshape(shape)
    arr = arr.astype(arr.dtype.newbyteorder("="))  # ネイティブ endian、dtype は元のまま

    parent = prefix[: -len(".ImageData")]

    def unit_of(i):
        u = tags.get(f"{prefix}.Calibrations.Dimension.{i}.Units", "") or ""
        return str(u).replace("\x00", "").strip()

    def _t(name):
        return str(tags.get(f"{parent}.ImageTags.{name}", "") or "")

    fmt, sig = _t("Meta Data.Format"), _t("Meta Data.Signal")
    illum, opmode, imode = _t("Microscope Info.Illumination Mode"), _t("Microscope Info.Operation Mode"), _t("Microscope Info.Imaging Mode")
    dev = _t("DataBar.Device Name")
    EUNIT = ("eV", "keV", "meV")
    label_ = (str(tags.get(parent + ".Name", "")) + " " + source_name).lower()
    if any(w in label_ for w in ("drift", "cross-corr", "cross corr", "crosscorr", "correlation")):
        kind = "補助像"  # Spatial Drift Reference / Cross-Correlation Image など（ドリフト補正用）
    elif arr.ndim == 1 or ("spectrum" in fmt.lower() and arr.ndim < 3):
        kind = "スペクトル"
    elif arr.ndim >= 3 and (unit_of(2) in EUNIT or "spectrum" in fmt.lower()):
        kind = "スペクトルイメージ"
    elif "diffraction" in fmt.lower() or unit_of(0) in ("1/nm", "1/Å", "1/µm", "1/A"):
        kind = "回折"
    elif "digiscan" in dev.lower() or tags.get(parent + ".ImageTags.DigiScan.Image Width") is not None:
        kind = "STEM像"  # 走査像。FEI などでは STEM 中も結像モードが DIFFRACTION と記録されるため、先に判定する
    elif imode.upper().startswith("DIFF"):
        kind = "回折"
    elif illum.upper().startswith("STEM") or "SCAN" in opmode.upper() or "digiscan" in (sig + dev).lower() or tags.get(parent + ".ImageTags.DigiScan.Image Width") is not None:
        kind = "STEM像"
    else:
        kind = "TEM像"

    meta = {
        "kind": kind,
        "signal": sig or _t("DataBar.Signal Name"),
        "source_file": source_name,
        "dm_image_name": tags.get(parent + ".Name", ""),
        "original_dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "is_stack": arr.ndim >= 3,
        "n_slices": int(arr.shape[0]) if arr.ndim >= 3 else 1,
        "pixel_size_x": float(tags.get(f"{prefix}.Calibrations.Dimension.0.Scale", 1.0)),
        "pixel_size_y": float(tags.get(f"{prefix}.Calibrations.Dimension.1.Scale", 1.0)),
        "pixel_unit": unit_of(0),
        "intensity_origin": float(tags.get(f"{prefix}.Calibrations.Brightness.Origin", 0.0)),
        "intensity_scale": float(tags.get(f"{prefix}.Calibrations.Brightness.Scale", 1.0)),
        "intensity_units": str(tags.get(f"{prefix}.Calibrations.Brightness.Units", "") or "").strip(),
        "intensity_note": "calibrated = (raw - intensity_origin) * intensity_scale",
    }
    if arr.ndim == 1:
        meta["axis"] = {
            "scale": float(tags.get(f"{prefix}.Calibrations.Dimension.0.Scale", 1.0)),
            "origin": float(tags.get(f"{prefix}.Calibrations.Dimension.0.Origin", 0.0)),
            "unit": unit_of(0),
        }
    if arr.ndim >= 3:
        meta["slice_axis"] = {
            "scale": float(tags.get(f"{prefix}.Calibrations.Dimension.2.Scale", 1.0)),
            "origin": float(tags.get(f"{prefix}.Calibrations.Dimension.2.Origin", 0.0)),
            "unit": unit_of(2),
        }
    pre = parent + ".ImageTags."
    meta["image_tags"] = {
        k[len(pre):]: _jsonable(val) for k, val in tags.items()
        if k.startswith(pre) and val is not None and not (isinstance(val, tuple) and val and val[0] == "__array__")
    }
    all_tags = {
        k: _jsonable(val) for k, val in tags.items()
        if val is not None and not (isinstance(val, tuple) and val and val[0] == "__array__")
    }
    return arr, meta, all_tags


# =====================================================================
# 単位
# =====================================================================
UNIT_TO_NM = {"Å": 0.1, "pm": 1e-3, "nm": 1.0, "µm": 1e3, "mm": 1e6}
BAR_UNITS = ["nm", "µm", "Å", "mm", "pm"]


def norm_unit(u):
    u = (u or "").strip().replace("\u03bc", "\u00b5")
    u = {"um": "µm", "micron": "µm", "microns": "µm", "angstrom": "Å", "A": "Å", "ang": "Å"}.get(u, u)
    return u if u in UNIT_TO_NM else None


def ij_unit(u):
    """ImageJ に渡す単位文字列"""
    return {"µm": "micron", "Å": "angstrom"}.get(u, u or "pixel")


# =====================================================================
# TIF 入出力
# =====================================================================
def write_tif(path, arr, px_x, px_y, unit, info: dict):
    """arr をそのまま TIF に保存。ピクセルサイズ(ImageJ 校正) + info(JSON) を埋め込む"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info_json = json.dumps(info, ensure_ascii=False, default=_jsonable)
    res = None
    if px_x and px_y and px_x > 0 and px_y > 0:
        res = (1.0 / px_x, 1.0 / px_y)
    if arr.dtype in (np.uint8, np.uint16, np.float32) and arr.ndim <= 3:
        meta = {"Info": info_json}
        if arr.ndim == 3:
            meta["axes"] = "ZYX"
        if unit:
            meta["unit"] = ij_unit(unit)
        tifffile.imwrite(str(path), arr, imagej=True, resolution=res, metadata=meta)
    else:  # ImageJ が扱えない dtype はそのまま保存（info は ImageDescription に）
        # ImageDescription は 7-bit ASCII のみ許可 → 日本語や µ は \uXXXX にエスケープ（read_tif の json.loads で復元される）
        tifffile.imwrite(str(path), arr, resolution=res,
                         description=json.dumps(info, ensure_ascii=True, default=_jsonable),
                         resolutionunit="NONE", metadata=None)


def read_tif(src):
    """TIF → (2D ndarray, info dict, pixel_size, pixel_unit)"""
    with tifffile.TiffFile(src) as tf:
        arr = np.squeeze(tf.asarray())
        ij = tf.imagej_metadata or {}
        page = tf.pages[0]
        desc = page.description if hasattr(page, "description") else ""
        xres = page.tags.get("XResolution")
    if arr.ndim != 2:
        raise ValueError(f"2次元画像のみ対応です（shape={arr.shape}）")
    info = {}
    for s in (ij.get("Info"), desc):
        if s:
            try:
                d = json.loads(s)
                if isinstance(d, dict):
                    info = d
                    break
            except Exception:
                pass
    px = info.get("pixel_size_x")
    unit = norm_unit(info.get("pixel_unit", ""))
    if not px and xres is not None:
        n, d = xres.value
        if n:
            px = d / n
    if not unit:
        unit = norm_unit(ij.get("unit", ""))
    return arr, info, (float(px) if px else None), unit


def convert_one(data: bytes, name: str, out_dir, overwrite=True, write_json=True, display=None):
    """dm4 1ファイル → 無加工 TIF (+ JSON)。戻り値: dict(結果)"""
    stem = Path(name).stem
    out_tif = Path(out_dir) / f"{stem}.tif"
    if out_tif.exists() and not overwrite:
        return {"file": name, "status": "スキップ（既存）"}
    arr, meta, all_tags = read_dm(data, name)
    meta["note"] = "強度値は dm4 の生データのまま（無加工）"
    if arr.ndim == 1:  # スペクトル → CSV（軸値, 強度）
        ax = meta["axis"]
        x = (np.arange(arr.size) - ax["origin"]) * ax["scale"]
        out_csv = Path(out_dir) / f"{stem}.csv"
        if out_csv.exists() and not overwrite:
            return {"file": name, "status": "スキップ（既存）"}
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(out_csv, np.column_stack([x, arr.astype(np.float64)]), delimiter=",",
                   header=f"axis[{ax['unit']}],intensity", comments="", fmt="%.10g")
        if write_json:
            (Path(out_dir) / f"{stem}.json").write_text(
                json.dumps({"summary": {k: v for k, v in meta.items() if k != "image_tags"},
                            "image_tags": meta["image_tags"], "all_dm_tags": all_tags},
                           ensure_ascii=False, indent=1, default=_jsonable), encoding="utf-8")
        return {"file": name, "status": "OK", "size": f"スペクトル {arr.size} ch", "dtype": str(arr.dtype),
                "pixel": f"{ax['scale']:.6g} {ax['unit']}/ch → CSV"}
    unit = norm_unit(meta["pixel_unit"])
    wdt = arr
    if arr.dtype not in (np.uint8, np.uint16, np.float32):
        if arr.dtype.kind in "iuf" and arr.dtype.itemsize <= 2:
            wdt = arr.astype(np.float32)  # int8/int16 → float32（値は完全に保存）
            meta["saved_dtype"] = "float32"
    write_tif(out_tif, wdt, meta["pixel_size_x"], meta["pixel_size_y"], unit or meta["pixel_unit"], meta)
    if write_json:
        (Path(out_dir) / f"{stem}.json").write_text(
            json.dumps({"summary": {k: v for k, v in meta.items() if k != "image_tags"},
                        "image_tags": meta["image_tags"], "all_dm_tags": all_tags},
                       ensure_ascii=False, indent=1, default=_jsonable), encoding="utf-8")
    sz = f"{arr.shape[-1]}×{arr.shape[-2]}" + (f" ×{arr.shape[0]}枚(スタック)" if arr.ndim >= 3 else "")
    res = {"file": name, "status": "OK", "size": sz,
           "dtype": str(wdt.dtype), "pixel": f"{meta['pixel_size_x']:.6g} {meta['pixel_unit']}"}
    if display:
        if arr.ndim != 2:
            res["display"] = "スタックは表示用画像なし"
        else:
            try:
                res["display"] = save_display(arr, meta, stem, Path(out_dir) / "display", display)
            except Exception as e:
                res["display"] = f"エラー: {e}"
    return res


# =====================================================================
# 画像処理
# =====================================================================
def find_font(size):
    cands = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in cands:
        if os.path.exists(c):
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def adjust(img, lo, hi, brightness, contrast):
    x = np.clip((img - lo) / max(hi - lo, 1e-12), 0, 1)
    return np.clip((x - 0.5) * contrast + 0.5 + brightness, 0, 1)


def scalebar_mask(h, w, bar_px, label, pos, thick, fsize, margin, show_text):
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    font = find_font(fsize)
    tb = d.textbbox((0, 0), label, font=font) if show_text else (0, 0, 0, 0)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    gap = max(2, fsize // 4)
    block_w = max(bar_px, tw)
    block_h = thick + (gap + th if show_text else 0)
    right, bottom = pos.startswith("右"), pos.endswith("下")
    x0 = (w - margin - block_w) if right else margin
    y0 = (h - margin - block_h) if bottom else margin
    bx0 = x0 + (block_w - bar_px) / 2
    if bottom and show_text:
        ty, by = y0, y0 + th + gap
    else:
        by, ty = y0, y0 + thick + gap
    d.rectangle([bx0, by, bx0 + bar_px - 1, by + thick - 1], fill=255)
    if show_text:
        d.text((x0 + (block_w - tw) / 2 - tb[0], ty - tb[1]), label, fill=255, font=font)
    return np.asarray(m, dtype=np.float32) / 255.0


def process_image(arr, P, px, unit):
    """P: 設定 dict。戻り値 (出力配列, スケールバー情報 or None, 警告文 or None)"""
    f = arr.astype(np.float32)
    lo, hi = np.percentile(f, [P["plo"], P["phi"]])
    adj = adjust(f, lo, hi, P["brightness"], P["contrast"])
    H, W = adj.shape
    x0, x1 = max(0, min(P["x0"], W - 1)), max(1, min(P["x1"], W))
    y0, y1 = max(0, min(P["y0"], H - 1)), max(1, min(P["y1"], H))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("ROI が画像範囲外です")
    out = adj[y0:y1, x0:x1].copy()
    ch, cw = out.shape
    sb, warn = None, None
    if P["use_sb"]:
        if not px or not unit:
            warn = "ピクセルサイズ/単位が不明のためスケールバーなし"
        else:
            bar_px = P["sb_val"] * UNIT_TO_NM[P["sb_unit"]] / (px * UNIT_TO_NM[unit])
            if bar_px < 1 or bar_px >= cw:
                warn = f"スケールバー長 {bar_px:.1f}px が不適切（出力幅 {cw}px）のためスケールバーなし"
            else:
                label = f"{P['sb_val']:g} {P['sb_unit']}"
                m = scalebar_mask(ch, cw, bar_px, label, P["sb_pos"], P["sb_thick"],
                                  P["sb_font"], P["sb_margin"], P["sb_text"])
                val = 1.0 if P["sb_color"] == "白" else 0.0
                out = out * (1 - m) + val * m
                sb = {"label": label, "length_px": round(bar_px, 2)}
    out = np.round(out * (255 if P["depth"] == "8 bit" else 65535)).astype(
        np.uint8 if P["depth"] == "8 bit" else np.uint16)
    return out, sb, warn, (lo, hi, (x0, y0, x1, y1))


def save_processed(path, out, src_name, src_info, px, unit, P, sb, rng):
    info = {
        "note": "表示用に調整した画像（定量解析には無加工の元 TIF を使用）",
        "source_tif": src_name,
        "pixel_size_x": px, "pixel_size_y": px, "pixel_unit": unit,
        "processing": {
            "percentile_clip": [P["plo"], P["phi"]], "clip_values": [float(rng[0]), float(rng[1])],
            "brightness": P["brightness"], "contrast": P["contrast"],
            "roi_x0_y0_x1_y1": list(rng[2]), "bit_depth": P["depth"],
        },
        "scalebar": sb,
        "source_info": src_info,
    }
    write_tif(path, out, px, px, unit, info)


def save_display(arr, meta, stem, ddir, opt):
    """表示用画像（8 bit・自動コントラスト 0.5–99.5%・スケールバー任意）を ddir に保存。戻り値: 結果文字列"""
    H, W = arr.shape
    px, unit = meta["pixel_size_x"], norm_unit(meta["pixel_unit"])
    use_sb = bool(opt.get("sb", True)) and bool(px) and bool(unit)
    if use_sb:
        width_nm = W * px * UNIT_TO_NM[unit]
        d_unit = "µm" if width_nm / 5 >= 1000 else "nm"
        d_val = nice_number(width_nm / 5 / UNIT_TO_NM[d_unit])
    else:
        d_unit, d_val = "nm", 100.0
    P = dict(plo=0.5, phi=99.5, brightness=0.0, contrast=1.0, x0=0, y0=0, x1=W, y1=H,
             use_sb=use_sb, sb_val=d_val, sb_unit=d_unit, sb_pos="右下", sb_color="白",
             sb_thick=max(4, H // 150), sb_font=max(16, H // 40), sb_margin=max(10, H // 50),
             sb_text=True, depth="8 bit")
    out, sb, warn, rng = process_image(arr, P, px, unit)
    ext = "png" if opt.get("fmt", "PNG") == "PNG" else "tif"
    path = Path(ddir) / f"{stem}{'_adj_sb' if sb else '_adj'}.{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if ext == "png":
        Image.fromarray(out).save(path, dpi=(300, 300))
    else:
        save_processed(path, out, stem, {}, px, unit, P, sb, rng)
    return "OK" + (f"（{warn}）" if warn else "")


def nice_number(x):
    if x <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 5, 10):
        if x <= m * e:
            return float(m * e)
    return float(10 * e)


import subprocess
import sys
import zipfile

# オンライン（Streamlit Community Cloud 等）では PC 上のフォルダを直接参照/保存できないため、
# アップロード → ダウンロード(zip) 方式に切り替える。  強制: 環境変数 DM4_ONLINE=1 / 0
_env_online = os.environ.get("DM4_ONLINE")
ONLINE = (_env_online == "1") if _env_online in ("0", "1") else str(Path(__file__).resolve()).startswith("/mount/src")


def make_zip(files):
    """files: {name: bytes} → zip bytes"""
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in files.items():
            z.writestr(n, d)
    return b.getvalue()


def pick_folder(start=""):
    """フォルダ選択ダイアログ（Streamlit をローカルで動かしている前提）。キャンセル時は ''"""
    start = str(Path(start).expanduser()) if start else ""
    try:
        if sys.platform == "darwin":
            loc = f' default location POSIX file "{start}"' if start and Path(start).is_dir() else ""
            r = subprocess.run(
                ["osascript", "-e", f'POSIX path of (choose folder with prompt "フォルダを選択"{loc})'],
                capture_output=True, text=True, timeout=600)
            return r.stdout.strip().rstrip("/") if r.returncode == 0 else ""
        code = ("import tkinter as tk\nfrom tkinter import filedialog\nr=tk.Tk();r.withdraw();r.attributes('-topmost',True)\n"
                f"print(filedialog.askdirectory(initialdir={start!r} or None))")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
        return r.stdout.strip()
    except Exception:
        return ""


def folder_input(label, key, default=""):
    """テキスト入力 + 📁参照ボタン。default が変わったら入力欄を default に更新"""
    if st.session_state.get(key + "__def") != default:
        st.session_state[key + "__def"] = default
        st.session_state[key] = default
    c_txt, c_btn = st.columns([6, 1])
    with c_btn:
        st.write("")
        if st.button("📁 参照", key=key + "__btn"):
            p = pick_folder(st.session_state.get(key) or default)
            if p:
                st.session_state[key] = p
                st.rerun()
    return c_txt.text_input(label, key=key)



import base64
import tempfile
import streamlit.components.v1 as components

_ROI_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>html,body{margin:0;padding:0;background:transparent;overflow:hidden}
canvas{display:block;margin:0 auto}</style></head><body><canvas id="c"></canvas><script>
function send(type,data){window.parent.postMessage(Object.assign({isStreamlitMessage:true,type:type},data||{}),"*");}
var A=null,img=new Image(),imgSrc=null,s=1,roi=[0,0,1,1],drag=null,hover=null;
var cv=document.getElementById('c'),ctx=cv.getContext('2d'),HS=5;
function layout(){
  var availW=document.documentElement.clientWidth||window.innerWidth||400;
  var maxH=600;
  try{if(window.parent&&window.parent.innerHeight){maxH=Math.round(window.parent.innerHeight*0.68);}}catch(e){}
  s=Math.min(availW/A.W,maxH/A.H);
  cv.width=Math.max(10,Math.round(A.W*s));cv.height=Math.max(10,Math.round(A.H*s));
  send("streamlit:setFrameHeight",{height:cv.height+4});
}
function handles(){var r=roi.map(function(v){return v*s;}),out=[];
  var xs=[r[0],(r[0]+r[2])/2,r[2]],ys=[r[1],(r[1]+r[3])/2,r[3]];
  for(var i=0;i<3;i++)for(var j=0;j<3;j++){if(i==1&&j==1)continue;out.push({x:xs[i],y:ys[j],hx:i-1,hy:j-1});}
  return out;}
function draw(){
  if(!A)return;ctx.clearRect(0,0,cv.width,cv.height);
  if(img.complete&&img.naturalWidth)ctx.drawImage(img,0,0,cv.width,cv.height);
  var r=roi.map(function(v){return v*s;});
  ctx.fillStyle="rgba(0,0,0,0.45)";
  ctx.fillRect(0,0,cv.width,r[1]);ctx.fillRect(0,r[3],cv.width,cv.height-r[3]);
  ctx.fillRect(0,r[1],r[0],r[3]-r[1]);ctx.fillRect(r[2],r[1],cv.width-r[2],r[3]-r[1]);
  ctx.strokeStyle="#ff3333";ctx.lineWidth=2;ctx.strokeRect(r[0],r[1],r[2]-r[0],r[3]-r[1]);
  handles().forEach(function(h){ctx.fillStyle="#fff";ctx.fillRect(h.x-HS,h.y-HS,2*HS,2*HS);ctx.strokeRect(h.x-HS,h.y-HS,2*HS,2*HS);});
  var t=Math.round(roi[0])+", "+Math.round(roi[1])+"  "+Math.round(roi[2]-roi[0])+"×"+Math.round(roi[3]-roi[1]);
  ctx.font="12px sans-serif";var tw=ctx.measureText(t).width;
  ctx.fillStyle="rgba(0,0,0,0.65)";ctx.fillRect(2,cv.height-20,tw+10,18);
  ctx.fillStyle="#fff";ctx.fillText(t,7,cv.height-7);
}
function pos(e){var b=cv.getBoundingClientRect();
  return {x:(e.clientX-b.left)*cv.width/b.width/s,y:(e.clientY-b.top)*cv.height/b.height/s};}
function isFull(){return roi[0]<=0&&roi[1]<=0&&roi[2]>=A.W&&roi[3]>=A.H;}
function hit(p,shift){
  var hs=handles();
  for(var i=0;i<hs.length;i++){var h=hs[i];
    if(Math.abs(p.x*s-h.x)<=HS+3&&Math.abs(p.y*s-h.y)<=HS+3)return {m:"resize",hx:h.hx,hy:h.hy};}
  if(!shift&&!isFull()&&p.x>=roi[0]&&p.x<=roi[2]&&p.y>=roi[1]&&p.y<=roi[3])return {m:"move"};
  return {m:"new"};}
function clamp(v,a,b){return Math.max(a,Math.min(b,v));}
function cursorFor(h){
  if(h.m=="move")return "move";if(h.m=="new")return "crosshair";
  if(h.hx==0)return "ns-resize";if(h.hy==0)return "ew-resize";
  return (h.hx*h.hy>0)?"nwse-resize":"nesw-resize";}
cv.addEventListener("mousemove",function(e){if(drag)return;cv.style.cursor=cursorFor(hit(pos(e),e.shiftKey));});
cv.addEventListener("mousedown",function(e){
  var p=pos(e),h=hit(p,e.shiftKey);drag={h:h,p0:p,roi0:roi.slice(),moved:false};e.preventDefault();});
window.addEventListener("mousemove",function(e){
  if(!drag)return;var p=pos(e),d=drag,W=A.W,H=A.H,r=d.roi0.slice();
  var dx=p.x-d.p0.x,dy=p.y-d.p0.y;
  if(Math.abs(dx)*s+Math.abs(dy)*s>3)d.moved=true;
  if(!d.moved)return;
  if(d.h.m=="new"){
    var x0=clamp(d.p0.x,0,W),y0=clamp(d.p0.y,0,H),x1=clamp(p.x,0,W),y1=clamp(p.y,0,H);
    r=[Math.min(x0,x1),Math.min(y0,y1),Math.max(x0,x1),Math.max(y0,y1)];
  }else if(d.h.m=="move"){
    var w=r[2]-r[0],h=r[3]-r[1];
    var nx=clamp(r[0]+dx,0,W-w),ny=clamp(r[1]+dy,0,H-h);
    r=[nx,ny,nx+w,ny+h];
  }else{
    if(d.h.hx<0)r[0]=clamp(p.x,0,r[2]-1);if(d.h.hx>0)r[2]=clamp(p.x,r[0]+1,W);
    if(d.h.hy<0)r[1]=clamp(p.y,0,r[3]-1);if(d.h.hy>0)r[3]=clamp(p.y,r[1]+1,H);
  }
  roi=r;draw();});
window.addEventListener("mouseup",function(){
  if(!drag)return;var d=drag;drag=null;
  if(!d.moved)return;
  var r=roi.map(function(v){return Math.round(v);});
  if(r[2]-r[0]<2||r[3]-r[1]<2){roi=d.roi0.slice();draw();return;}
  roi=r;draw();
  send("streamlit:setComponentValue",{value:{roi:r,n:Date.now()},dataType:"json"});});
cv.addEventListener("dblclick",function(){
  roi=[0,0,A.W,A.H];draw();
  send("streamlit:setComponentValue",{value:{roi:[0,0,A.W,A.H],n:Date.now()},dataType:"json"});});
window.addEventListener("resize",function(){if(A){layout();draw();}});
window.addEventListener("message",function(ev){
  if(ev.data.type!=="streamlit:render")return;A=ev.data.args;
  if(!drag)roi=A.roi.slice();
  if(A.src!==imgSrc){imgSrc=A.src;img=new Image();img.onload=function(){layout();draw();};img.src=A.src;}
  else{layout();draw();}});
send("streamlit:componentReady",{apiVersion:1});
</script></body></html>"""


def _roi_component():
    d = Path(__file__).resolve().parent / "_roi_canvas_component"
    try:
        d.mkdir(exist_ok=True)
        f = d / "index.html"
        if not f.exists() or f.read_text(encoding="utf-8") != _ROI_HTML:
            f.write_text(_ROI_HTML, encoding="utf-8")
    except Exception:  # 書き込めない場合は一時フォルダ
        d = Path(tempfile.gettempdir()) / "_roi_canvas_component"
        d.mkdir(exist_ok=True)
        (d / "index.html").write_text(_ROI_HTML, encoding="utf-8")
    return components.declare_component("dm4_roi_canvas", path=str(d))


roi_canvas = _roi_component()


def slider_num(label, key, vmin, vmax, step, default, nmax=None):
    """スライダー + 数値入力（相互に連動）。値の正本は session_state[key]"""
    ss = st.session_state
    is_int = isinstance(default, int) and isinstance(step, int)
    cast = int if is_int else float
    ks, kn = key + "_s", key + "_n"
    if key not in ss:
        ss[key] = cast(default)
    ss[key] = cast(ss[key])
    if ks not in ss:
        ss[ks] = cast(min(max(ss[key], vmin), vmax))
    if kn not in ss:
        ss[kn] = ss[key]

    def from_s():
        ss[key] = ss[ks]
        ss[kn] = ss[ks]

    def from_n():
        ss[key] = ss[kn]
        ss[ks] = cast(min(max(ss[kn], vmin), vmax))

    c1, c2 = st.columns([3, 1.3])
    c1.slider(label, cast(vmin), cast(vmax), step=cast(step), key=ks, on_change=from_s)
    c2.number_input("値", min_value=cast(vmin), max_value=cast(nmax if nmax is not None else vmax),
                    step=cast(step), key=kn, on_change=from_n, label_visibility="hidden")
    return ss[key]


def to_data_url(arr01, max_px=900):
    """0..1 の2D配列 → JPEG data URL（プレビュー用に縮小）"""
    h, w = arr01.shape
    sc = min(1.0, max_px / max(h, w))
    im = Image.fromarray(np.round(arr01 * 255).astype(np.uint8))
    if sc < 1:
        im = im.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.BILINEAR)
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


_CSS = """<style>
div[data-testid="stColumn"]:has(#sticky-marker),div[data-testid="column"]:has(#sticky-marker){
  position:sticky;top:3.2rem;align-self:flex-start;z-index:5;}
div[data-testid="stImage"] img{max-height:68vh;width:auto !important;max-width:100%;margin:0 auto;display:block;}
.cond-card{border:1px solid rgba(128,128,128,.3);border-radius:8px;padding:.6rem .9rem .5rem;margin-bottom:1rem;}
.cond-card .h{font-weight:700;font-size:1.05rem;margin-bottom:.3rem;}
.cond-card table{width:100%;border-collapse:collapse;margin:0;font-size:.92rem;}
.cond-card td{border:none;border-top:1px solid rgba(128,128,128,.18);padding:.28rem .4rem;vertical-align:top;overflow-wrap:anywhere;}
.cond-card td.k{width:42%;opacity:.7;}
</style>"""


def _to_u8(f, lo=None, hi=None):
    if lo is None:
        lo, hi = np.percentile(f, [0.5, 99.5])
    g = np.clip((f - lo) / max(hi - lo, 1e-12), 0, 1)
    return np.round(g * 255).astype(np.uint8)


def _small(f2d, max_px):
    h, w = f2d.shape
    sc = min(1.0, max_px / max(h, w))
    step = max(1, int(round(1 / sc))) if sc < 1 else 1
    return f2d[::step, ::step]


def _pick(t, *names):
    for n in names:
        for k, v in t.items():
            if k.endswith(n) and v not in ("", None):
                return v
    return None


def _plot_png(y, x0, dx, unit, w=360, h=250):
    """1次元スペクトルの簡易プロット（PIL）。"""
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    L, R, T, B = 46, 8, 8, 28
    y = np.asarray(y, dtype=np.float64)
    ymin, ymax = float(np.min(y)), float(np.max(y))
    if ymax == ymin:
        ymax = ymin + 1
    xs = (np.arange(y.size) - x0) * dx
    xmin, xmax = float(xs.min()), float(xs.max())
    if xmax == xmin:
        xmax = xmin + 1
    pts = [(L + (xv - xmin) / (xmax - xmin) * (w - L - R), T + (1 - (yv - ymin) / (ymax - ymin)) * (h - T - B))
           for xv, yv in zip(xs[:: max(1, y.size // (w * 2))], y[:: max(1, y.size // (w * 2))])]
    d.rectangle([L, T, w - R, h - B], outline=(150, 150, 150))
    d.line(pts, fill=(30, 90, 200), width=1)
    f = find_font(11)
    d.text((L, h - B + 4), f"{xmin:.4g}", fill="black", font=f)
    t = f"{xmax:.4g} {unit}"
    d.text((w - R - d.textlength(t, font=f), h - B + 4), t, fill="black", font=f)
    d.text((2, T), f"{ymax:.3g}", fill="black", font=f)
    d.text((2, h - B - 12), f"{ymin:.3g}", fill="black", font=f)
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


@st.cache_data(show_spinner=False, max_entries=400)
def dm_preview(cache_key: str, max_px: int, _loader):
    """dm4 → (PNG bytes, 情報 dict)。画像は自動コントラスト(0.5–99.5%)。
    スタックは中央のスライス、スペクトルイメージは総和画像、スペクトルは折れ線を表示。"""
    arr, meta, _ = read_dm(_loader(), cache_key)
    n = meta["n_slices"]
    t = meta.get("image_tags", {})
    if arr.ndim == 1:
        ax = meta["axis"]
        png = _plot_png(arr, ax["origin"], ax["scale"], ax["unit"], w=max(360, min(max_px, 1000)), h=250 if max_px <= 400 else 450)
        shape = (arr.size, 1)
    else:
        if arr.ndim >= 3:
            f2 = arr.astype(np.float32).sum(axis=0) if meta["kind"] == "スペクトルイメージ" else arr[n // 2].astype(np.float32)
        else:
            f2 = arr.astype(np.float32)
        f2 = _small(f2, max_px)
        b = io.BytesIO()
        Image.fromarray(_to_u8(f2)).save(b, format="PNG")
        png, shape = b.getvalue(), (arr.shape[-1], arr.shape[-2])
    info = {
        "kind": meta["kind"], "is_spectrum": arr.ndim == 1,
        "shape": shape, "dtype": str(arr.dtype),
        "n_slices": n, "slice_axis": meta.get("slice_axis"), "axis": meta.get("axis"),
        "px": meta["pixel_size_x"], "unit": meta["pixel_unit"],
        "mag": _pick(t, "Formatted Indicated Mag", "Indicated Magnification"),
        "volt": _pick(t, "Formatted Voltage", "Voltage"),
        "mode": _pick(t, "Operation Mode", "Imaging Mode"),
        "signal": meta.get("signal") or _pick(t, "Signal Name"),
        "date": _pick(t, "Acquisition Date"),
        "tags": t,
    }
    return png, info


@st.cache_data(show_spinner=False, max_entries=2000)
def dm_kind(cache_key: str, _loader):
    """種類とスライス数だけを返す軽い判定（サムネイルは作らない）"""
    arr, meta, _ = read_dm(_loader(), cache_key)
    return {"kind": meta["kind"], "n_slices": meta["n_slices"]}


# 測定条件: 見出し  key -> (日本語, English)  ※この順に表示。項目のない見出しは表示しない
COND_SECS = {
    "basic": ("基本情報", "Basic information"),
    "scope": ("顕微鏡の条件", "Microscope conditions"),
    "scan": ("像の取得条件（DigiScan）", "Image acquisition (DigiScan)"),
    "cam": ("像の取得条件（カメラ）", "Image acquisition (camera)"),
    "si": ("スペクトルイメージの取得条件", "Spectrum image acquisition"),
    "eels": ("EELS の条件", "EELS conditions"),
    "eds": ("EDS の条件", "EDS conditions"),
    "region": ("像の上に描かれた領域", "Regions drawn on the image"),
}
_MI, _SP, _DS, _SI = "Microscope Info.", "Microscope Info.Stage Position.", "DigiScan.", "SI.Acquisition."
_AP, _ES, _EA, _DI = "Acquisition.Parameters.", "EELS Spectrometer.", "EELS.Acquisition.", "EDS.Detector Info."
# (見出し, 日本語名, 英語名, タグ名の候補, 単位, 係数)
COND_SPEC = [
    ("basic", "試料名", "Specimen", ("Session Info.Specimen",), "", None),
    ("basic", "測定者", "Operator", ("Session Info.Operator",), "", None),
    ("basic", "取得日", "Acquisition date", ("DataBar.Acquisition Date", _SI + "Date"), "", None),
    ("basic", "取得時刻", "Acquisition time", ("DataBar.Acquisition Time", _SI + "Start time"), "", None),
    ("basic", "GMS バージョン", "GMS version", ("GMS Version.Created",), "", None),
    ("scope", "装置名", "Microscope", (_MI + "Name", "Session Info.Microscope"), "", None),
    ("scope", "加速電圧", "Accelerating voltage", (_MI + "Voltage",), "kV", 1e-3),
    ("scope", "表示倍率", "Indicated magnification", (_MI + "Formatted Indicated Mag", _MI + "Indicated Magnification"), "", None),
    ("scope", "照射モード", "Illumination mode", (_MI + "Illumination Mode",), "", None),
    ("scope", "動作モード", "Operation mode", (_MI + "Operation Mode",), "", None),
    ("scope", "結像モード", "Imaging mode", (_MI + "Imaging Mode",), "", None),
    ("scope", "STEM カメラ長", "STEM camera length", (_MI + "STEM Camera Length",), "mm", None),
    ("scope", "プローブ電流（記録値）", "Probe current (recorded)", (_MI + "Probe Current (nA)",), "nA", None),
    ("scope", "プローブサイズ（記録値）", "Probe size (recorded)", (_MI + "Probe Size (nm)",), "nm", None),
    ("scope", "エミッション電流", "Emission current", (_MI + "Emission Current (µA)",), "µA", None),
    ("scope", "Cs（記録値）", "Cs (recorded)", (_MI + "Cs(mm)",), "mm", None),
    ("scope", "視野（記録値）", "Field of view (recorded)", (_MI + "Field of View (µm)",), "µm", None),
    ("scope", "ステージ X", "Stage X", (_SP + "Stage X",), "µm", None),
    ("scope", "ステージ Y", "Stage Y", (_SP + "Stage Y",), "µm", None),
    ("scope", "ステージ Z", "Stage Z", (_SP + "Stage Z",), "µm", None),
    ("scope", "傾斜 α", "Tilt α", (_SP + "Stage Alpha",), "°", None),
    ("scope", "傾斜 β", "Tilt β", (_SP + "Stage Beta",), "°", None),
    ("scan", "画素数（幅）", "Width (pixels)", (_DS + "Image Width",), "", None),
    ("scan", "画素数（高さ）", "Height (pixels)", (_DS + "Image Height",), "", None),
    ("scan", "1 画素の滞在時間", "Dwell time per pixel", (_DS + "Sample Time",), "µs", None),
    ("scan", "フライバック", "Flyback", (_DS + "Flyback",), "µs", None),
    ("scan", "走査の回転", "Scan rotation", (_DS + "Rotation",), "°", None),
    ("scan", "ズーム", "Zoom", (_DS + "Zoom factor",), "", None),
    ("scan", "ライン同期", "Line synchronization", (_DS + "Synchronize Lines",), "", None),
    ("scan", "フレーム積算数", "Summed frames", (_DS + "Number Summing Frames",), "", None),
    ("cam", "カメラ", "Camera", ("Acquisition.Device.Name", "Acquisition.Device.Source Model", "DataBar.Device Name"), "", None),
    ("cam", "露光時間", "Exposure time", (_AP + "High Level.Exposure (s)", _AP + "Detector.exposure (s)", "DataBar.Exposure Time (s)"), "s", None),
    ("cam", "ビニング", "Binning", ("DataBar.Binning", _AP + "Detector.hbin"), "", None),
    ("cam", "読み出し処理", "Processing", (_AP + "High Level.Processing",), "", None),
    ("si", "取得モード", "Acquisition mode", (_SI + "SI Application Mode.Name",), "", None),
    ("si", "点数（幅）", "Width (points)", (_SI + "Spatial Sampling.Width (pixels)",), "", None),
    ("si", "点数（高さ）", "Height (points)", (_SI + "Spatial Sampling.Height (pixels)",), "", None),
    ("si", "1 点の時間", "Time per point", (_SI + "Pixel time (s)",), "s", None),
    ("si", "サイクル数", "Number of cycles", (_SI + "Number of cycles",), "", None),
    ("si", "サブピクセル走査", "Sub-pixel scan", (_SI + "Scan Options.Scan sub-pixel",), "", None),
    ("si", "開始時刻", "Start time", (_SI + "Start time",), "", None),
    ("si", "終了時刻", "End time", (_SI + "End time",), "", None),
    ("si", "ドリフト補正の間隔", "Drift correction interval", (_SI + "Artefact Correction.Spatial Drift.Periodicity",), "", None),
    ("si", "ドリフト補正の単位", "Drift correction unit", (_SI + "Artefact Correction.Spatial Drift.Units",), "", None),
    ("eels", "分光器", "Spectrometer", (_ES + "Instrument name",), "", None),
    ("eels", "分散", "Dispersion", (_ES + "Dispersion (eV/ch)",), "eV/ch", None),
    ("eels", "エネルギーシフト", "Energy loss", (_ES + "Energy loss (eV)",), "eV", None),
    ("eels", "ドリフトチューブ", "Drift tube", (_ES + "Drift tube voltage (V)",), "V", None),
    ("eels", "入射アパーチャ", "Entrance aperture", (_ES + "Aperture label",), "", None),
    ("eels", "スリット挿入", "Slit inserted", (_ES + "Slit inserted",), "", None),
    ("eels", "取り込み半角 β", "Collection semi-angle β", ("EELS.Experimental Conditions.Collection semi-angle (mrad)",), "mrad", None),
    ("eels", "収束半角 α", "Convergence semi-angle α", ("EELS.Experimental Conditions.Convergence semi-angle (mrad)",), "mrad", None),
    ("eels", "露光時間", "Exposure time", (_EA + "Exposure (s)",), "s", None),
    ("eels", "フレーム数", "Number of frames", (_EA + "Number of frames",), "", None),
    ("eels", "Dual EELS", "Dual EELS", (_EA + "Dual acquire enabled",), "", None),
    ("eds", "分散", "Dispersion", ("EDS.Acquisition.Dispersion (eV/ch)",), "eV/ch", None),
    ("eds", "チャンネル数", "Channels", ("EDS.Acquisition.Channels",), "", None),
    ("eds", "露光時間", "Exposure time", ("EDS.Acquisition.Exposure (s)",), "s", None),
    ("eds", "検出器の仰角", "Detector elevation", (_DI + "Elevation angle",), "°", None),
    ("eds", "検出器の方位角", "Detector azimuth", (_DI + "Azimuthal angle",), "°", None),
]
# 0/1 で記録されることのある「あり/なし」の項目（なし = 0 / False は表示しない）
_COND_BOOL = ("Synchronize Lines", "Scan sub-pixel", "Slit inserted", "Dual acquire enabled")
_COND_VAL_JA = {"SCANNING": "走査（SCANNING）", "IMAGING": "結像（IMAGING）", "DIFFRACTION": "回折（DIFFRACTION）", "MAG": "拡大像（MAG）"}
# DM の注釈の種類（31 = スケールバーと 13 = 文字は「領域」ではないので除く）
_ANNOT = {2: ("直線", "Line"), 3: ("矢印", "Arrow"), 4: ("両矢印", "Double arrow"), 5: ("四角", "Box"), 6: ("楕円", "Oval"),
          23: ("ROI（四角）", "ROI (rectangle)"), 25: ("ROI（直線）", "ROI (line)"), 27: ("ROI（点）", "ROI (point)"), 29: ("ROI（曲線）", "ROI (curve)")}


def _empty_val(v):
    """空欄・False は表示しない（数値の 0 は意味のある値なので残す）"""
    return v is None or v is False or (isinstance(v, str) and v.replace("\x00", "").strip().lower() in ("", "false"))


def guess_detector(name):
    """画像名に含まれる検出器名（BF, HAADF など）。1 種類に決まらないときは None"""
    import re
    hit = {h.upper() for h in re.findall(r"(?<![A-Za-z])(HAADF|LAADF|MAADF|ADF|ABF|BF|DF)(?![A-Za-z])", str(name), re.I)}
    return hit.pop() if len(hit) == 1 else None


def detector_maker(name):
    """検出器・カメラの名前から "JEOL" / "Gatan" を判定。分からなければ None
    （DigiScan は走査装置、Microscope Info.Name は顕微鏡の名前なので、検出器のメーカーの根拠にはしない）"""
    import re
    n = str(name)
    if re.search(r"jeol|sightsky", n, re.I):
        return "JEOL"
    if re.search(r"gatan|ultra ?scan|orius|one ?view|clear ?view|mega ?scan|multi ?scan|stela|metro|enfin|continuum"
                 r"|(?<![a-z])(us ?[14]000|sc ?(200|600|1000)|rio|k[23]|gif)(?![a-z])", n, re.I) or re.search(r"US[14]000", n):
        return "Gatan"
    return None


def detector_map(t):
    """任意の設定ファイル detector_map.json（このファイルと同じ場所）があれば、DigiScan の接続番号 → 検出器のメーカー の対応を返す。
    配線は顕微鏡ごとに違うため、設定ファイルがない・別の顕微鏡のファイルのときは None（接続番号とメーカーを表示しない）
      例: {"microscope": "顕微鏡名（Microscope Info.Name）に含まれる文字", "inputs": {"0": "メーカーA", "1": "メーカーB"}}"""
    try:
        c = json.loads((Path(__file__).resolve().parent / "detector_map.json").read_text(encoding="utf-8"))
        if str(c["microscope"]).lower() in str(t.get("Microscope Info.Name", "")).lower():
            return {str(k): str(v) for k, v in c["inputs"].items()}
    except Exception:
        pass
    return None


def _with_maker(name):
    f, mk = _fmt_cond(name), detector_maker(name)
    return f"{f} ({mk})" if mk and mk.lower() not in f.lower() else f


def _fmt_cond(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f"{v:.5g}" if isinstance(v, float) else str(v)
    return str(v).replace("\x00", "").strip()


@st.cache_data(show_spinner=False, max_entries=1000)
def dm_conditions(cache_key: str, _loader):
    """測定条件。rows = [(見出しkey, 項目ja, 項目en, 値ja, 値en)]（空欄・False は除く）、tags = 全 ImageTags"""
    arr, meta, all_tags = read_dm(_loader(), cache_key)
    t = meta.get("image_tags", {})
    rows = []

    def add(sec, ja, en, vja, ven=None):
        rows.append((sec, ja, en, vja, vja if ven is None else ven))

    px, u = meta["pixel_size_x"], meta["pixel_unit"]
    add("basic", "種類", "Type", meta["kind"], _EN.get(meta["kind"], meta["kind"]))
    sig = meta.get("signal")
    if t.get("DataBar.Signal Name"):
        sig = t["DataBar.Signal Name"]  # BF / DF など
    if not _empty_val(sig):
        add("basic", "信号", "Signal", _fmt_cond(sig))
    if arr.ndim == 1:
        add("basic", "チャンネル数", "Channels", str(arr.size))
        add("basic", "1 チャンネルの幅", "Channel width", f"{px:.5g} {u}".strip())
    else:
        W, H = arr.shape[-1], arr.shape[-2]
        add("basic", "画像サイズ", "Image size", f"{W} × {H} px")
        if arr.ndim >= 3:
            add("basic", "スタック枚数", "Number of slices", str(meta["n_slices"]))
        if u:
            add("basic", "画素サイズ", "Pixel size", f"{px:.5g} {u}/px")
            add("basic", "画像の範囲", "Image extent", f"{W * px:.4g} × {H * meta['pixel_size_y']:.4g} {u}")
    add("basic", "データ型", "Data type", meta["original_dtype"])

    has_scan = any(k.startswith(_DS) for k in t)
    if has_scan:
        det = t.get("DataBar.Signal Name")
        idx = t.get(_DS + "Signal Index", t.get(_DS + "Channel"))
        dmap = detector_map(t)
        mk = (dmap or {}).get(str(idx))
        tag = lambda nm: _with_maker(nm) if detector_maker(nm) or not mk else f"{_fmt_cond(nm)} ({mk})"
        g = None
        if not _empty_val(det):
            add("scan", "検出器", "Detector", tag(det))
        else:  # GMS 2 系は検出器名を記録しないことがある → 画像名・ファイル名から推定
            g = guess_detector(meta["dm_image_name"]) or guess_detector(Path(cache_key.split("|")[1 if cache_key.startswith("up|") else 0]).stem)
            if g:
                add("scan", "検出器（名前から推定）", "Detector (guessed from name)", tag(g))
            elif mk:
                add("scan", "検出器", "Detector", mk)
        if dmap and not _empty_val(idx):
            add("scan", "接続番号", "Input number", _fmt_cond(idx))

    summing = any(not _empty_val(t.get(_DS + k)) and t.get(_DS + k) != 0 for k in ("Sum Frames", "Integrate Frames"))
    for sec, ja, en, keys, unit, fac in COND_SPEC:
        key = next((k for k in keys if not _empty_val(t.get(k))), None)
        if key is None:
            continue
        v = t[key]
        if en == "Camera":
            if "digiscan" not in str(v).lower():
                add(sec, ja, en, _with_maker(v))
            continue
        if key.endswith("Number Summing Frames") and not summing:
            continue  # 積算がオフのときは設定値が残っているだけ
        if key.endswith(_COND_BOOL) or v is True:
            if v not in (0, "0"):
                add(sec, ja, en, "あり", "Yes")
            continue
        if fac is not None and isinstance(v, (int, float)):
            v = v * fac
        f = _fmt_cond(v)
        tail = f" {unit}" if unit else ""
        add(sec, ja, en, _COND_VAL_JA.get(f, f) + tail, f + tail)

    # 強度校正: 校正後 = (記録値 − 原点) × 係数 [単位]。校正の記録がない（原点 0・係数 1・単位なし）ときは表示しない
    i0, i1, iu = meta["intensity_origin"], meta["intensity_scale"], meta["intensity_units"].replace("\x00", "").strip()
    if has_scan and (iu or i0 != 0 or i1 != 1):
        tail = f" [{iu}]" if iu else ""
        add("scan", "強度校正", "Intensity calibration", f"(記録値 − {i0:.6g}) × {i1:.6g}{tail}", f"(raw − {i0:.6g}) × {i1:.6g}{tail}")

    # 像の上に描かれた領域（SI の範囲、ドリフト補正の参照範囲、ROI など）
    if arr.ndim == 2:
        for k in all_tags:
            if not (k.startswith("DocumentObjectList.") and ".AnnotationGroupList." in k and k.endswith(".AnnotationType")):
                continue
            typ, base = all_tags[k], k[: -len(".AnnotationType")]
            rect, label = all_tags.get(base + ".Rectangle"), all_tags.get(base + ".Label")
            if typ not in _ANNOT and (_empty_val(label) or typ in (13, 31)):
                continue
            if not isinstance(rect, (list, tuple)) or len(rect) != 4:
                continue
            top_, l_, b_, r_ = [float(x) for x in rect]
            size = f" → {abs(r_ - l_) * px:.4g} × {abs(b_ - top_) * meta['pixel_size_y']:.4g} {u}" if u else ""
            nja, nen = _ANNOT.get(typ, ("領域", "Region"))
            if not _empty_val(label):
                nja = nen = _fmt_cond(label)
            add("region", nja, nen, f"左 {l_:g}, 上 {top_:g}, 右 {r_:g}, 下 {b_:g} px{size}",
                f"left {l_:g}, top {top_:g}, right {r_:g}, bottom {b_:g} px{size}")
    # 同じ見出しの中で同名の項目には番号を付ける
    seen, out = {}, []
    for r in rows:
        n = seen[r[:2]] = seen.get(r[:2], 0) + 1
        out.append((r[0], f"{r[1]} {n}", f"{r[2]} {n}", r[3], r[4]) if n > 1 else r)
    order = list(COND_SECS)
    out.sort(key=lambda r: order.index(r[0]))
    return {"rows": out, "tags": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in t.items()}}


def cond_card_html(title, items):
    """見出し + 「項目 | 値」の表"""
    import html
    body = "".join(f'<tr><td class="k">{html.escape(a)}</td><td>{html.escape(b)}</td></tr>' for a, b in items)
    return f'<div class="cond-card"><div class="h">{html.escape(title)}</div><table>{body}</table></div>'


@st.cache_data(show_spinner=False, max_entries=20)
def dm_spectrum(cache_key: str, _loader):
    arr, meta, _ = read_dm(_loader(), cache_key)
    ax = meta["axis"]
    return (np.arange(arr.size) - ax["origin"]) * ax["scale"], arr.astype(np.float64), ax


@st.cache_data(show_spinner="スライスを読み込み中…", max_entries=3)
def dm_stack_small(cache_key: str, max_px: int, _loader):
    """スタック → 縮小した uint16 配列 (N,h,w) と全体の表示範囲(0.5–99.5%)。切替を速くするためキャッシュ"""
    arr, meta, _ = read_dm(_loader(), cache_key)
    if arr.ndim < 3:
        raise ValueError("スタックではありません")
    sm = np.stack([_small(a.astype(np.float32), max_px) for a in arr.reshape(-1, *arr.shape[-2:])])
    mn, mx = float(sm.min()), float(sm.max())
    scale = 65535.0 / max(mx - mn, 1e-12)
    u16 = np.round((sm - mn) * scale).astype(np.uint16)
    lo, hi = np.percentile(u16, [0.5, 99.5])
    return u16, float(lo), float(hi), meta.get("slice_axis")


def show_png(png):
    try:
        st.image(png, width="stretch")
    except TypeError:  # 古い Streamlit
        st.image(png, use_container_width=True)


def pv_caption(info):
    parts = [f"【{info['kind']}】"]
    if info.get("is_spectrum"):
        ax = info["axis"]
        parts.append(f"{info['shape'][0]} ch · {ax['scale']:.4g} {ax['unit']}/ch")
    else:
        parts.append(f"{info['shape'][0]}×{info['shape'][1]}")
        if info.get("n_slices", 1) > 1:
            parts.append(f"📚 スタック {info['n_slices']} 枚")
        parts.append(f"{info['px']:.4g} {info['unit']}/px")
    for k in ("mag", "volt", "signal"):
        if info.get(k):
            parts.append(str(info[k]))
    return " · ".join(T(p) for p in parts)


# =====================================================================
# UI
# =====================================================================
st.set_page_config(page_title="DM4 → TIF / Image processing", layout="wide")
st.session_state.setdefault("lang", "ja")
_install_i18n()
st.markdown(_CSS, unsafe_allow_html=True)
st.markdown('<div id="app-top"></div>', unsafe_allow_html=True)


def _toggle_lang():
    st.session_state["lang"] = "en" if st.session_state.get("lang", "ja") == "ja" else "ja"


_hc1, _hc2 = st.columns([6, 1])
with _hc1:
    st.title("DM4 → TIF 変換・画像処理ツール")
with _hc2:
    st.button("English" if _lang() == "ja" else "日本語", key="lang_btn", on_click=_toggle_lang, use_container_width=True)
tab0, tabM, tab1, tab2 = st.tabs(["プレビュー（dm4 複数）  Preview", "測定条件  Conditions", "① 変換（dm4 → 無加工 TIF）  Convert", "② 画像処理（コントラスト・ROI・スケールバー）  Process"] if _lang() == "ja" else
                                 ["Preview (multiple dm4)", "Acquisition conditions", "① Convert (dm4 → raw TIF)", "② Image processing (contrast, ROI, scale bar)"])

def top_button():
    """ページの一番上へ戻るボタン（メイン領域を先頭までスクロール）"""
    components.html(
        """<div style="text-align:right"><button id="b" style="cursor:pointer;border:1px solid #ccc;border-radius:6px;
        padding:6px 14px;background:#fff;font-size:14px">&#11014; """ + ("ページ上部へ戻る" if _lang() == "ja" else "Back to top") + """</button></div>
        <script>document.getElementById('b').onclick=function(){
          var d=window.parent.document;
          var m=d.querySelector('[data-testid="stMain"]')||d.querySelector('section.main')||d.scrollingElement;
          try{m.scrollTo({top:0,behavior:'smooth'});}catch(e){m.scrollTop=0;}
          try{window.parent.scrollTo(0,0);}catch(e){}
        };</script>""", height=48)


# ---------------------------------------------------------------- プレビュー
with tab0:
    st.caption("複数の dm4/dm3 を一覧で確認するだけのタブです（何も保存しません）。ここで選択（✔）したファイルは、タブ①の変換に自動で引き継がれます。")
    if ONLINE:
        pmode = "ファイルをアップロード"
        st.info("オンライン版: ファイルをアップロードして使います（保存はダウンロード）。サイズが大きい場合はファイルを少数ずつ読み込んでください。")
    else:
        pmode = st.radio("入力", ["フォルダ指定", "ファイルをアップロード"], horizontal=True, key="pv_mode")
    pv_items = []  # (key, display, convert_name, loader, obj)
    pv_out = str(Path.home() / "Downloads" / "dm4_tif")
    if pmode == "フォルダ指定":
        psrc = folder_input("dm4 のあるフォルダ", "pv_src", "")
        prec = st.checkbox("サブフォルダも含める", value=False, key="pv_rec")
        if psrc.strip():
            psp = Path(psrc.strip().strip('"').strip("'")).expanduser()
            if psp.is_dir():
                pat = "**/*" if prec else "*"
                pfiles = sorted(p for p in psp.glob(pat) if p.suffix.lower() in (".dm4", ".dm3") and not p.name.startswith("."))
                for p in pfiles:
                    st_ = p.stat()
                    pv_items.append((f"{p}|{st_.st_mtime_ns}|{st_.st_size}", str(p.relative_to(psp)), p.name,
                                     (lambda p=p: p.read_bytes()), p))
                pv_out = str(psp / "tif")
            else:
                st.error("フォルダが見つかりません")
    else:
        pups = st.file_uploader("dm4 / dm3（複数可）", type=["dm4", "dm3"], accept_multiple_files=True, key="pv_up")
        for u in (pups or []):
            pv_items.append((f"up|{u.name}|{u.size}", u.name, u.name, (lambda u=u: u.getvalue()), u))

    KINDS = ["TEM像", "STEM像", "回折", "スペクトル", "スペクトルイメージ", "補助像"]
    pv_selected = []
    pv_sel_full = []
    if pv_items:
        # --- 全ファイルの種類だけを先に判定（軽い。結果はキャッシュ）。サムネイルは表示するものだけ作る ---
        kinfo, infos, thumbs, errs = {}, {}, {}, {}
        with st.spinner("ファイルを読み込み中…"):
            for ckey, disp, cname, loader, obj in pv_items:
                try:
                    kinfo[disp] = dm_kind(ckey, loader)
                except Exception as e:
                    errs[disp] = str(e)
        counts = {k: sum(1 for i in kinfo.values() if i["kind"] == k) for k in KINDS}
        n_stack = sum(1 for i in kinfo.values() if i["n_slices"] > 1)

        # --- フィルタ（選んだ種類は、フォルダを変えても保持。初回だけ存在する種類を全て選択）---
        if "pv_kinds" not in st.session_state:
            st.session_state["pv_kinds"] = [k for k in KINDS if counts[k]]
        store = st.session_state.setdefault("pv_sel_store", {})
        fc1, fc2 = st.columns([4, 2])
        kinds_sel = fc1.multiselect("表示する種類", KINDS, key="pv_kinds",
                                    format_func=lambda k: f"{k}（{counts[k]}）")
        stack_f = fc2.selectbox("スタック", ["すべて", "スタックのみ", "単一画像のみ"], key="pv_stackf",
                                help=f"スタック（スライスが重なったファイル）: {n_stack} 個")

        def _visible(disp):
            if disp in errs:
                return True  # エラー表示は常に出す
            i = kinfo[disp]
            if i["kind"] not in kinds_sel:
                return False
            if stack_f == "スタックのみ" and i["n_slices"] <= 1:
                return False
            if stack_f == "単一画像のみ" and i["n_slices"] > 1:
                return False
            return True

        vis = [it for it in pv_items if _visible(it[1])]
        vis_names = [it[1] for it in vis]
        with st.spinner("表示する画像を作成中…"):
            for ckey, disp, cname, loader, obj in vis:
                if disp in errs:
                    continue
                try:
                    thumbs[disp], infos[disp] = dm_preview(ckey, 360, loader)
                except Exception as e:
                    errs[disp] = str(e)
        if not kinds_sel:
            st.info("「表示する種類」を選ぶと、その種類の画像だけを表示します。")

        top = st.columns([1, 1, 2, 4])
        ncols = top[2].slider("列数", 2, 8, 4, key="pv_cols")

        def _set_all(val, names):
            for n_ in names:
                st.session_state[f"pvsel_{n_}"] = val

        top[0].button("全選択", on_click=_set_all, args=(True, vis_names), help="表示中のファイルのみ")
        top[1].button("全解除", on_click=_set_all, args=(False, vis_names), help="表示中のファイルのみ")

        holder = st.container()
        with holder:
            grid = st.columns(ncols)
            for i, (ckey, disp, cname, loader, obj) in enumerate(vis):
                with grid[i % ncols]:
                    if disp in errs:
                        st.warning(f"{disp}: 読み込めません（{errs[disp]}）")
                        ok = False
                    else:
                        show_png(thumbs[disp])
                        st.caption(f"**{disp}**  \n{pv_caption(infos[disp])}")
                        ok = True
                    if f"pvsel_{disp}" not in st.session_state:
                        st.session_state[f"pvsel_{disp}"] = store.get(disp, True)
                    chosen = st.checkbox("変換対象", key=f"pvsel_{disp}", disabled=not ok)
                    store[disp] = chosen
                    if ok and chosen:
                        pv_selected.append((cname, obj))
                        pv_sel_full.append((ckey, disp, loader))
        st.write(f"表示中 **{len(vis)} / {len(pv_items)}** 個、変換対象 **{len(pv_selected)}** 個"
                 "（表示中で ✔ のものがタブ①の変換に引き継がれます）")

        st.divider()
        big = st.selectbox("拡大表示（スタックはスライダーで重ねた画像を切り替え）", ["（選択しない）"] + vis_names, key="pv_big",
                           format_func=lambda d: d if d not in infos else f"{d}   " + T(f"【{infos[d]['kind']}】") + (T(f" [スタック {infos[d]['n_slices']} 枚]") if infos[d]["n_slices"] > 1 else ""))
        if big != "（選択しない）" and big in infos:
            it = pv_items[[p[1] for p in pv_items].index(big)]
            info = infos[big]
            try:
                n_sl = info["n_slices"]
                if info["is_spectrum"]:
                    xs, ys, ax = dm_spectrum(it[0], it[3])
                    try:
                        import pandas as pd
                        df = pd.DataFrame({f"axis [{ax['unit']}]": xs, "intensity": ys}).set_index(f"axis [{ax['unit']}]")
                        st.line_chart(df)
                    except Exception:
                        show_png(dm_preview(it[0], 1000, it[3])[0])
                    st.caption(pv_caption(info))
                elif n_sl > 1:
                    cs1, cs2 = st.columns([4, 1])
                    sl = cs1.slider("スライス番号", 1, n_sl, (n_sl + 1) // 2, key=f"pv_sl_{big}")
                    per = cs2.checkbox("スライスごとに自動コントラスト", key="pv_per_slice")
                    u16, lo_s, hi_s, axis = dm_stack_small(it[0], 1000, it[3])
                    fr = u16[sl - 1].astype(np.float32)
                    u8 = _to_u8(fr) if per else _to_u8(fr, lo_s, hi_s)
                    bb = io.BytesIO()
                    Image.fromarray(u8).save(bb, format="PNG")
                    show_png(bb.getvalue())
                    pos = ""
                    if axis:
                        pos = f" ／ 軸位置 {(sl - 1 - axis['origin']) * axis['scale']:.4g} {axis['unit']}"
                    st.caption(f"スライス {sl} / {n_sl}{pos}  ・  {pv_caption(info)}  ※"
                               + ("各スライスで自動コントラスト" if per else "全スライス共通のコントラスト（0.5–99.5%）"))
                else:
                    show_png(dm_preview(it[0], 1000, it[3])[0])
                    st.caption(pv_caption(info) + "  ※自動コントラスト（0.5–99.5%）")
                with st.expander("撮影条件"):
                    st.write(info["tags"])
            except Exception as e:
                st.error(str(e))
    else:
        st.info("フォルダを指定するか、ファイルをアップロードしてください。")
    top_button()
    st.session_state["pv_selected"] = pv_selected
    st.session_state["pv_sel_full"] = pv_sel_full
    st.session_state["pv_out"] = pv_out

# ---------------------------------------------------------------- 測定条件
with tabM:
    st.caption("プレビュータブで ✔ を付けたファイルの測定条件を一覧表示し、Excel / CSV / JSON に出力します。")
    sel_full = st.session_state.get("pv_sel_full", [])
    if not sel_full:
        st.info("プレビュータブでファイルを読み込み、✔ を付けてください。")
    else:
        li = 1 if _lang() == "en" else 0  # 0 = 日本語, 1 = English
        conds, alltags = {}, {}
        with st.spinner("測定条件を読み込み中…"):
            for ckey, disp, loader in sel_full:
                try:
                    r = dm_conditions(ckey, loader)
                    conds[disp] = [(sec, r_[li], r_[2 + li]) for sec, *r_ in r["rows"]]
                    alltags[disp] = r["tags"]
                except Exception as e:
                    st.warning(f"{disp}: 読み込めません（{e}）")
        names_ = list(conds)
        if names_:
            pick_ = st.selectbox("ファイル", names_, key="m_file")
            groups = [(COND_SECS[k][li], [(a, b) for sec, a, b in conds[pick_] if sec == k]) for k in COND_SECS]
            groups = [g for g in groups if g[1]]
            # 項目数が少ない側の列に順に入れる（左右の高さをそろえる）
            mc, hgt = st.columns(2), [0, 0]
            for title_, items_ in groups:
                c_i = 0 if hgt[0] <= hgt[1] else 1
                hgt[c_i] += len(items_) + 2
                mc[c_i].markdown(cond_card_html(title_, items_), unsafe_allow_html=True)

        # 全ファイルの比較表: 行 = 見出し・項目、列 = ファイル
        look = {f: {(sec, a): b for sec, a, b in v} for f, v in conds.items()}
        keys_ = list(dict.fromkeys((sec, a) for v in conds.values() for sec, a, _ in v))
        first_ = {k: n for n, k in enumerate(keys_)}
        keys_.sort(key=lambda k: (list(COND_SECS).index(k[0]), first_[k]))
        head = [("見出し", "Section")[li], ("項目", "Item")[li]] + names_
        table = [[COND_SECS[sec][li], a] + [look[f].get((sec, a), "") for f in names_] for sec, a in keys_]
        with st.expander(("全ファイルの比較", "Compare all files")[li] + f" ({len(names_)})"):
            st.dataframe([dict(zip(head, r)) for r in table], use_container_width=True, hide_index=True)
        with st.expander("詳細（全タグ）"):
            flt = st.text_input("タグ名で絞り込み（例: Voltage, Exposure）", key="m_filter")
            if names_:
                st.dataframe([{"タグ": k, "値": str(v)} for k, v in alltags[pick_].items()
                              if flt.lower() in k.lower() and not _empty_val(v)], use_container_width=True, height=300, hide_index=True)

        # ---- 出力 ----
        st.markdown("**出力**")

        def _cell(v):
            """Excel に書けない制御文字を除く"""
            return "".join(ch for ch in v if ch >= " " or ch in "\t\n") if isinstance(v, str) else v

        def _xlsx():
            import openpyxl
            from openpyxl.styles import Alignment, Font, PatternFill
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = T("測定条件")[:31]
            ws2 = wb.create_sheet(T("全タグ")[:31])
            ws.append([_cell(h) for h in head])
            prev = None
            for r in table:
                ws.append([_cell(r[0]) if r[0] != prev else ""] + [_cell(c_) for c_ in r[1:]])
                if r[0] != prev:
                    for c_ in ws[ws.max_row]:
                        c_.fill = PatternFill("solid", fgColor="E8EEF5")
                    ws.cell(ws.max_row, 1).font = Font(bold=True)
                prev = r[0]
            ws2.append([T("ファイル"), T("タグ"), T("値")])
            for f, d in alltags.items():
                for k, v in d.items():
                    if not _empty_val(v):
                        ws2.append([_cell(f), _cell(k), _cell(v)])
            ws.freeze_panes, ws2.freeze_panes = "C2", "A2"
            for w_ in (ws, ws2):
                for c_ in w_[1]:
                    c_.font = Font(bold=True)
                    c_.alignment = Alignment(wrap_text=True, vertical="top")
                for col in w_.columns:
                    # 全角は 2 文字ぶんで数える
                    n_c = max(sum(2 if ord(ch) > 0x2E7F else 1 for ch in str(c_.value or "")) for c_ in col[1:200]) if len(col) > 1 else 10
                    w_.column_dimensions[col[0].column_letter].width = min(60, max(14, n_c + 2))
            b_ = io.BytesIO()
            wb.save(b_)
            return b_.getvalue()

        def _csv():
            import csv
            b_ = io.StringIO()
            w_ = csv.writer(b_)
            w_.writerow(head)
            w_.writerows(table)
            return ("\ufeff" + b_.getvalue()).encode("utf-8")  # Excel で文字化けしない BOM 付き UTF-8

        def _json():
            smry = {f: {COND_SECS[k][li]: {a: b for sec, a, b in v if sec == k} for k in COND_SECS if any(x[0] == k for x in v)}
                    for f, v in conds.items()}
            return json.dumps({"conditions": smry, "image_tags": alltags}, ensure_ascii=False, indent=1, default=str).encode("utf-8")

        try:
            import openpyxl  # noqa: F401
            has_xlsx = True
        except Exception:
            has_xlsx = False
            st.caption("Excel 出力には openpyxl が必要です（pip install openpyxl）。CSV / JSON は使えます。")

        files_ = {}
        if has_xlsx:
            files_["measurement_conditions.xlsx"] = (_xlsx, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        files_["measurement_conditions.csv"] = (_csv, "text/csv")
        files_["measurement_conditions.json"] = (_json, "application/json")

        if not ONLINE:
            base_ = Path(st.session_state.get("pv_out", str(Path.home() / "Downloads" / "dm4_tif"))).parent / "conditions"
            m_dir = folder_input("保存フォルダ", "m_out", str(base_))
            if st.button("💾 指定フォルダに保存", type="primary", key="m_save"):
                try:
                    Path(m_dir).expanduser().mkdir(parents=True, exist_ok=True)
                    for n_, (fn_, _) in files_.items():
                        (Path(m_dir).expanduser() / n_).write_bytes(fn_())
                    st.success(f"{m_dir} に保存しました: {', '.join(files_)}")
                except Exception as e:
                    st.error(f"保存エラー: {e}")
        dc = st.columns(len(files_))
        for c_, (n_, (fn_, mime_)) in zip(dc, files_.items()):
            c_.download_button("⬇ " + n_, fn_(), file_name=n_, mime=mime_, key="m_dl_" + n_)

# ---------------------------------------------------------------- ① 変換
with tab1:
    st.caption("強度値は dm4 の生データのまま保存。ピクセルサイズ・強度校正・撮影条件は TIF に埋め込み、全タグは同名 .json にも保存します。")
    PV = "プレビューで選択したファイル"
    pv_sel = st.session_state.get("pv_selected", [])
    st.session_state.setdefault("c_mode", PV)
    mode = st.radio("入力", [PV, "ファイルをアップロード"] if ONLINE else [PV, "フォルダ指定", "ファイルをアップロード"],
                    horizontal=True, key="c_mode")
    jobs = []  # (name, loader)
    default_out = str(Path.home() / "Downloads" / "dm4_tif")
    if mode == PV:
        jobs = list(pv_sel)
        default_out = st.session_state.get("pv_out", default_out)
        if jobs:
            st.caption(f"プレビュータブで選択した {len(jobs)} 個のファイルが対象です")
        else:
            st.info("プレビュータブでファイルを読み込み、✔ を付けると、ここに自動で入ります。")
    elif mode == "フォルダ指定":
        src = folder_input("dm4 のあるフォルダ", "c_src", "")
        rec = st.checkbox("サブフォルダも含める", value=False)
        if src.strip():
            sp = Path(src.strip().strip('"').strip("'")).expanduser()
            if sp.is_dir():
                pat = "**/*" if rec else "*"
                files = sorted(p for p in sp.glob(pat) if p.suffix.lower() in (".dm4", ".dm3") and not p.name.startswith("."))
                jobs = [(p.name, p) for p in files]
                default_out = str(sp / "tif")
                st.caption(f"{len(jobs)} 個のファイルが見つかりました")
            else:
                st.error("フォルダが見つかりません")
    else:
        ups = st.file_uploader("dm4 / dm3（複数可）", type=["dm4", "dm3"], accept_multiple_files=True)
        jobs = [(u.name, u) for u in (ups or [])]

    if ONLINE:
        out_dir = None
    else:
        out_dir = folder_input("保存フォルダ", "c_out", default_out)
    c2, c3 = st.columns(2)
    overwrite = c2.checkbox("既存を上書き", value=True)
    wjson = c3.checkbox("JSON も保存", value=True)
    d1, d2, d3 = st.columns([3, 1.5, 1.5])
    want_disp = d1.checkbox("表示用の画像も同時に保存（8 bit・自動コントラスト・PPT 貼り付け用、display フォルダ）", value=True, key="c_disp",
                            help="無加工 TIF とは別に保存します。定量解析には無加工 TIF を使用してください。")
    disp_fmt = d2.selectbox("表示用の形式", ["PNG", "TIF"], key="c_dfmt", disabled=not want_disp)
    disp_sb = d3.checkbox("スケールバー", value=True, key="c_dsb", disabled=not want_disp)
    disp_opt = {"fmt": disp_fmt, "sb": disp_sb} if want_disp else None

    if st.button("変換を実行", type="primary", disabled=not jobs):
        prog = st.progress(0.0)
        rows = []
        work_dir = tempfile.mkdtemp(prefix="dm4tif_") if ONLINE else out_dir
        for i, (name, obj) in enumerate(jobs):
            try:
                data = obj.read_bytes() if isinstance(obj, Path) else obj.getvalue()
                rows.append(convert_one(data, name, work_dir, overwrite, wjson, disp_opt))
            except Exception as e:
                rows.append({"file": name, "status": f"エラー: {e}"})
            prog.progress((i + 1) / len(jobs))
        st.dataframe(rows, use_container_width=True)
        ok = sum(r["status"] == "OK" for r in rows)
        if ONLINE:
            outs = {p.relative_to(work_dir).as_posix(): p.read_bytes() for p in sorted(Path(work_dir).rglob("*")) if p.is_file()}
            st.session_state["c_zip"] = make_zip(outs) if outs else None
            st.session_state["c_tifs"] = {n: d for n, d in outs.items() if n.lower().endswith(".tif") and "/" not in n}
            st.session_state["c_msg"] = f"{ok}/{len(rows)} 個を変換しました"
            if st.session_state["c_tifs"]:
                st.session_state["p_mode_on"] = "変換したTIFを使う"
            import shutil
            shutil.rmtree(work_dir, ignore_errors=True)
        else:
            st.success(f"{ok}/{len(rows)} 個を {out_dir} に保存しました")
            st.session_state["last_out"] = out_dir
    if ONLINE and st.session_state.get("c_zip"):
        st.success(st.session_state.get("c_msg", ""))
        st.download_button("⬇ 変換結果を zip でダウンロード", st.session_state["c_zip"], file_name="dm4_tif.zip",
                           mime="application/zip", type="primary")
        st.caption("タブ②で、ここで変換した TIF をそのまま画像処理できます。")

# ---------------------------------------------------------------- ② 画像処理
with tab2:
    online_files = {}  # オンライン時: {名前: bytes}
    if ONLINE:
        _opts = (["変換したTIFを使う"] if st.session_state.get("c_tifs") else []) + ["アップロード"]
        smode = st.radio("TIF の選択", _opts, horizontal=True, key="p_mode_on")
    else:
        smode = st.radio("TIF の選択", ["フォルダから選ぶ", "アップロード"], horizontal=True, key="p_mode")
    arr = None
    folder_files = []
    cur_dir = None
    if ONLINE:
        if smode == "変換したTIFを使う":
            online_files = dict(st.session_state.get("c_tifs", {}))
        else:
            for u_ in st.file_uploader("TIF ファイル（複数可）", type=["tif", "tiff"], accept_multiple_files=True, key="p_up_on") or []:
                online_files[u_.name] = u_.getvalue()
        if online_files:
            sel = st.selectbox("画像", list(online_files))
            src_name = sel
            try:
                arr, src_info, file_px, file_unit = read_tif(io.BytesIO(online_files[sel]))
            except Exception as e:
                st.error(f"読み込みエラー: {e}")
    elif smode == "フォルダから選ぶ":
        pdir = folder_input("TIF のあるフォルダ", "p_dir", st.session_state.get("last_out", ""))
        if pdir.strip():
            dp = Path(pdir.strip().strip('"').strip("'")).expanduser()
            if dp.is_dir():
                folder_files = sorted(p for p in dp.glob("*") if p.suffix.lower() in (".tif", ".tiff") and not p.name.startswith("."))
                cur_dir = dp
            else:
                st.error("フォルダが見つかりません")
        if folder_files:
            sel = st.selectbox("画像", [p.name for p in folder_files])
            src_name = sel
            try:
                arr, src_info, file_px, file_unit = read_tif(str(cur_dir / sel))
            except Exception as e:
                st.error(f"読み込みエラー: {e}")
    else:
        up = st.file_uploader("TIF ファイル", type=["tif", "tiff"], key="p_up")
        if up is not None:
            src_name = up.name
            try:
                arr, src_info, file_px, file_unit = read_tif(io.BytesIO(up.getvalue()))
            except Exception as e:
                st.error(f"読み込みエラー: {e}")

    if arr is None:
        st.info("TIF を選択してください（タブ①で変換した TIF を想定）。")
        st.stop()

    H, W = arr.shape
    stem = Path(src_name).stem
    kid = f"{src_name}_{W}x{H}"

    with st.expander("画像情報（定量解析用の情報）", expanded=False):
        st.write(f"サイズ {W}×{H} px / dtype {arr.dtype} / 強度 min {arr.min():g}, max {arr.max():g}")
        if src_info:
            st.write({k: v for k, v in src_info.items() if k not in ("image_tags", "source_info", "processing")})
            if src_info.get("image_tags"):
                st.write("撮影条件:", src_info["image_tags"])
        else:
            st.write("埋め込み情報なし（ピクセルサイズは TIF の解像度タグから取得）")

    ss = st.session_state
    # ---- ROI の状態（6項目を常に整合させる）----
    K = {n: f"{n}_{kid}" for n in ("rx0", "ry0", "rx1", "ry1", "rw", "rh")}

    def set_roi(x0, y0, x1, y1):
        x0 = int(min(max(x0, 0), W - 1)); y0 = int(min(max(y0, 0), H - 1))
        x1 = int(min(max(x1, x0 + 1), W)); y1 = int(min(max(y1, y0 + 1), H))
        ss[K["rx0"]], ss[K["ry0"]], ss[K["rx1"]], ss[K["ry1"]] = x0, y0, x1, y1
        ss[K["rw"]], ss[K["rh"]] = x1 - x0, y1 - y0

    if K["rx0"] not in ss:
        set_roi(0, 0, W, H)

    def roi_cb(which):
        g = lambda n: int(ss[K[n]])
        x0, y0, x1, y1, w, h = g("rx0"), g("ry0"), g("rx1"), g("ry1"), g("rw"), g("rh")
        if which == "x0":
            x1 = max(x1, x0 + 1)
        elif which == "x1":
            x0 = min(x0, x1 - 1)
        elif which == "w":
            x1 = x0 + w
        elif which == "y0":
            y1 = max(y1, y0 + 1)
        elif which == "y1":
            y0 = min(y0, y1 - 1)
        elif which == "h":
            y1 = y0 + h
        set_roi(x0, y0, x1, y1)

    # ---- 画面レイアウト: 左 = 設定 / 右 = 画像（スクロールしても画面に残る）----
    left, right = st.columns([1, 2.3], gap="medium")

    # 既定値（設定項目の正本は session_state）
    for k_, v_ in (("p_clip", (0.5, 99.5)), ("p_pos", "右下"), ("p_color", "白"), ("p_text", True),
                   ("p_use_sb", True), ("p_depth", "8 bit")):
        ss.setdefault(k_, v_)
    ss.setdefault("p_bri", 0.0)
    ss.setdefault("p_con", 1.0)

    with right:
        st.markdown('<div id="sticky-marker"></div>', unsafe_allow_html=True)
        st.caption("ROI: ドラッグで範囲指定／枠の中をドラッグで移動／四辺・四隅で大きさ変更／ダブルクリックで全体に戻す／Shift+ドラッグで枠内からでも新規指定")
        cv_col, out_col = st.columns(2)
        with cv_col:
            st.markdown("**元画像**（ドラッグでROI指定）")
            f32 = arr.astype(np.float32)
            lo_, hi_ = np.percentile(f32, ss["p_clip"])
            prev01 = adjust(f32, lo_, hi_, float(ss["p_bri"]), float(ss["p_con"]))
            res = roi_canvas(src=to_data_url(prev01), W=int(W), H=int(H),
                             roi=[int(ss[K["rx0"]]), int(ss[K["ry0"]]), int(ss[K["rx1"]]), int(ss[K["ry1"]])],
                             key=f"roi_cv_{kid}", default=None)
            if res and res.get("n") != ss.get(f"roi_n_{kid}"):
                ss[f"roi_n_{kid}"] = res["n"]
                r_ = res["roi"]
                if [int(v) for v in r_] != [ss[K["rx0"]], ss[K["ry0"]], ss[K["rx1"]], ss[K["ry1"]]]:
                    set_roi(*r_)
                    st.rerun()

    with left:
        st.markdown("**コントラスト / ブライトネス**")
        plo, phi = st.slider("表示範囲クリップ (パーセンタイル %)", 0.0, 100.0, step=0.1, key="p_clip")
        brightness = slider_num("ブライトネス", "p_bri", -0.5, 0.5, 0.01, 0.0, nmax=2.0)
        contrast = slider_num("コントラスト", "p_con", 0.2, 5.0, 0.05, 1.0, nmax=20.0)

        st.markdown("**ROI（出力範囲）**")
        rc = st.columns(2)
        rc[0].number_input("x 始点", 0, W - 1, step=1, key=K["rx0"], on_change=roi_cb, args=("x0",))
        rc[1].number_input("y 始点", 0, H - 1, step=1, key=K["ry0"], on_change=roi_cb, args=("y0",))
        rc[0].number_input("x 終点", 1, W, step=1, key=K["rx1"], on_change=roi_cb, args=("x1",))
        rc[1].number_input("y 終点", 1, H, step=1, key=K["ry1"], on_change=roi_cb, args=("y1",))
        rc[0].number_input("幅 (px)", 1, W, step=1, key=K["rw"], on_change=roi_cb, args=("w",))
        rc[1].number_input("高さ (px)", 1, H, step=1, key=K["rh"], on_change=roi_cb, args=("h",))
        x0, y0, x1, y1 = int(ss[K["rx0"]]), int(ss[K["ry0"]]), int(ss[K["rx1"]]), int(ss[K["ry1"]])
        st.button("ROI を全体に戻す", on_click=set_roi, args=(0, 0, W, H))

        st.markdown("**スケールバー**")
        use_sb = st.checkbox("スケールバーを入れる", key="p_use_sb")
        st.caption("ピクセルサイズ（TIF から自動取得。必要なら修正）")
        c3, c4 = st.columns(2)
        px_size = c3.number_input("1 pixel =", min_value=0.0, value=float(file_px or 1.0), format="%.6g", key=f"px_{kid}")
        unit_idx = BAR_UNITS.index(file_unit) if file_unit in BAR_UNITS else 0
        px_unit = c4.selectbox("単位 ", BAR_UNITS, index=unit_idx, key=f"pu_{kid}")
        if not file_px or not file_unit:
            st.warning("ピクセルサイズ/単位が TIF から取得できません。手動で設定してください。")
        width_nm = W * px_size * UNIT_TO_NM[px_unit]
        d_unit = "µm" if width_nm / 5 >= 1000 else "nm"
        d_val = nice_number(width_nm / 5 / UNIT_TO_NM[d_unit]) if width_nm > 0 else 100.0
        c1_, c2_ = st.columns(2)
        sb_val = c1_.number_input("バーの数値", min_value=0.0, value=d_val, format="%g", key=f"sv_{kid}")
        sb_unit = c2_.selectbox("バーの単位", BAR_UNITS, index=BAR_UNITS.index(d_unit), key=f"su_{kid}")
        sb_pos = st.selectbox("位置", ["右下", "左下", "右上", "左上"], key="p_pos")
        sb_color = st.radio("色", ["白", "黒"], horizontal=True, key="p_color")
        sb_thick = slider_num("バー太さ (px)", f"sbt_{kid}", 1, 100, 1, max(4, H // 150), nmax=1000)
        sb_font = slider_num("文字サイズ (px)", f"sbf_{kid}", 8, 200, 1, max(16, H // 40), nmax=2000)
        sb_margin = slider_num("余白 (px)", f"sbm_{kid}", 0, 200, 1, max(10, H // 50), nmax=2000)
        sb_text = st.checkbox("数値・単位の文字を入れる", key="p_text")

        st.markdown("**出力**")
        depth = st.radio("ビット深度", ["8 bit", "16 bit"], horizontal=True, key="p_depth")

    P = dict(plo=plo, phi=phi, brightness=brightness, contrast=contrast, x0=x0, y0=y0, x1=x1, y1=y1,
             use_sb=use_sb, sb_val=sb_val, sb_unit=sb_unit, sb_pos=sb_pos, sb_color=sb_color,
             sb_thick=sb_thick, sb_font=sb_font, sb_margin=sb_margin, sb_text=sb_text, depth=depth)
    try:
        out, sb, warn, rng = process_image(arr, P, px_size, px_unit)
    except Exception as e:
        st.error(str(e))
        st.stop()

    with out_col:
        st.markdown(f"**出力プレビュー**（{out.shape[1]}×{out.shape[0]} px）")
        pv = Image.fromarray((out >> 8).astype(np.uint8) if out.dtype == np.uint16 else out)
        pv.thumbnail((900, 900))
        try:
            st.image(pv, width="stretch")
        except TypeError:
            st.image(pv, use_container_width=True)
        if warn:
            st.warning(warn)
        elif sb:
            st.caption(f"スケールバー: {sb['label']} = {sb['length_px']} px")

    # ---- 保存 ----
    st.divider()
    st.markdown("**保存**（元の TIF は変更されません）")
    default_save = str((cur_dir / "processed") if cur_dir else Path.home() / "Downloads")
    save_dir = None if ONLINE else folder_input("保存フォルダ", "sd", default_save)
    suffix = "_adj_sb" if sb else "_adj"
    fname = st.text_input("ファイル名", value=f"{stem}{suffix}.tif", key=f"fn_{kid}_{bool(sb)}")
    both = False if ONLINE else st.checkbox("スケールバーなし版（_adj）も同時に保存", value=False, disabled=not sb)
    if not fname.lower().endswith((".tif", ".tiff")):
        fname += ".tif"

    b1, b2 = st.columns(2)
    if (not ONLINE) and b1.button("💾 指定フォルダに保存", type="primary"):
        try:
            save_processed(Path(save_dir).expanduser() / fname, out, src_name, src_info, px_size, px_unit, P, sb, rng)
            msg = [fname]
            if both and sb:
                P2 = dict(P, use_sb=False)
                o2, _, _, r2 = process_image(arr, P2, px_size, px_unit)
                n2 = f"{stem}_adj.tif"
                save_processed(Path(save_dir).expanduser() / n2, o2, src_name, src_info, px_size, px_unit, P2, None, r2)
                msg.append(n2)
            st.success(f"保存しました: {save_dir} / {', '.join(msg)}")
        except Exception as e:
            st.error(f"保存エラー: {e}")
    buf = io.BytesIO()
    tmp_info = {"source_tif": src_name, "pixel_size_x": px_size, "pixel_unit": px_unit}
    tifffile.imwrite(buf, out, imagej=True, resolution=(1 / px_size, 1 / px_size) if px_size else None,
                     metadata={"unit": ij_unit(px_unit), "Info": json.dumps(tmp_info, ensure_ascii=False)})
    (b1 if ONLINE else b2).download_button("⬇ ブラウザでダウンロード", buf.getvalue(), file_name=fname, mime="image/tiff",
                                          type="primary" if ONLINE else "secondary")

    # ---- 一括適用 ----
    if ONLINE and len(online_files) > 1:
        with st.expander("一括適用（現在の設定を読み込み済みの全 TIF に適用 → zip）"):
            st.caption("コントラスト・ブライトネス・スケールバー設定を各画像に適用します。バー長(px)は各画像のピクセルサイズから個別に計算します。"
                       "表示範囲クリップは画像ごとにパーセンタイルで決まります。")
            names = st.multiselect("対象", list(online_files), default=list(online_files))
            apply_roi = st.checkbox("ROI も適用する（オフなら全体）", value=False)
            if st.button("一括処理を実行"):
                prog = st.progress(0.0)
                rows, outs = [], {}
                for i, n in enumerate(names):
                    try:
                        a, inf, p_px, p_unit = read_tif(io.BytesIO(online_files[n]))
                        h, w = a.shape
                        Pb = dict(P, depth=depth)
                        if not apply_roi:
                            Pb.update(x0=0, y0=0, x1=w, y1=h)
                        o, s_, wn, rg = process_image(a, Pb, p_px, p_unit)
                        nm = f"{Path(n).stem}{'_adj_sb' if s_ else '_adj'}.tif"
                        tmp = Path(tempfile.mkdtemp(prefix="dm4p_")) / nm
                        save_processed(tmp, o, n, inf, p_px, p_unit, Pb, s_, rg)
                        outs[nm] = tmp.read_bytes()
                        rows.append({"file": n, "出力": nm, "備考": wn or ("OK" if s_ or not Pb['use_sb'] else "")})
                    except Exception as e:
                        rows.append({"file": n, "出力": "", "備考": f"エラー: {e}"})
                    prog.progress((i + 1) / len(names))
                st.dataframe(rows, use_container_width=True)
                st.session_state["b_zip"] = make_zip(outs) if outs else None
            if st.session_state.get("b_zip"):
                st.download_button("⬇ 処理結果を zip でダウンロード", st.session_state["b_zip"], file_name="processed.zip", mime="application/zip")

    if folder_files:
        with st.expander("一括適用（現在の設定をフォルダ内の複数 TIF に適用）"):
            st.caption("コントラスト・ブライトネス・スケールバー設定を各画像に適用します。バー長(px)は各画像のピクセルサイズから個別に計算します。"
                       "表示範囲クリップは画像ごとにパーセンタイルで決まります。")
            names = st.multiselect("対象", [p.name for p in folder_files], default=[p.name for p in folder_files])
            apply_roi = st.checkbox("ROI も適用する（オフなら全体）", value=False)
            bdir = folder_input("一括保存フォルダ", "b_dir", str(cur_dir / "processed"))
            if st.button("一括処理を実行"):
                prog = st.progress(0.0)
                rows = []
                for i, n in enumerate(names):
                    try:
                        a, inf, p_px, p_unit = read_tif(str(cur_dir / n))
                        h, w = a.shape
                        Pb = dict(P, depth=depth)
                        if not apply_roi:
                            Pb.update(x0=0, y0=0, x1=w, y1=h)
                        o, s, wn, rg = process_image(a, Pb, p_px, p_unit)
                        nm = f"{Path(n).stem}{'_adj_sb' if s else '_adj'}.tif"
                        save_processed(Path(bdir).expanduser() / nm, o, n, inf, p_px, p_unit, Pb, s, rg)
                        rows.append({"file": n, "出力": nm, "備考": wn or ("OK" if s or not Pb['use_sb'] else "")})
                    except Exception as e:
                        rows.append({"file": n, "出力": "", "備考": f"エラー: {e}"})
                    prog.progress((i + 1) / len(names))
                st.dataframe(rows, use_container_width=True)
                st.success(f"{bdir} に保存しました")

    top_button()
