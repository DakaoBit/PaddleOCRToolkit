"""
PaddleOCR Toolkit

This Toolkit provides a command-line interface for running different OCR modes
using PaddleOCR, including PP-OCRv6, PP-StructureV3, and PaddleOCR-VL-1.6.

Mode 1: PP-OCRv6, formats = img, json
Mode 2: PP-StructureV3, formats = img, json, html, xlsx, md
Mode 3: PaddleOCR-VL-1.6, formats = img, json, html, xlsx, md, docx

python paddle_ocr.py --img a.jpg --mode 1 --format json
python paddle_ocr.py --img a.jpg --mode 2 --format xlsx --output output
python paddle_ocr.py --img a.jpg --mode 3 --format docx --output output
"""

import argparse
from pathlib import Path
from typing import Any

# mode 對應的檔案輸出格式
MODE_FORMATS = {
    1: ("img", "json"), # PP-OCRv6 支援的輸出格式
    2: ("img", "json", "html", "xlsx", "md"), # PP-StructureV3 支援的輸出格式
    3: ("img", "json", "html", "xlsx", "md", "docx"), # PaddleOCR-VL-1.6 支援的輸出格式
}
# 檔案對應的輸出函式
FORMAT_SAVE_METHODS = {
    "img": "save_to_img", # 儲存為圖片
    "json": "save_to_json", # 儲存為 JSON
    "html": "save_to_html", # 儲存為 HTML
    "xlsx": "save_to_xlsx", # 儲存為 Excel
    "md": "save_to_markdown", # 儲存為 Markdown
    "docx": "save_to_word", # 儲存為 Word
}
# model
MODE_NAMES = {
    1: "PP-OCRv6", # 使用 PP-OCRv6 模型
    2: "PP-StructureV3", # 使用 PP-StructureV3 模型
    3: "PaddleOCR-VL-1.6", # 使用 PaddleOCR-VL 1.6 模型
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PaddleOCR Toolkit",
        epilog=(
            "Supported formats: mode 1 = img,json; "
            "mode 2 = img,json,html,xlsx,md; "
            "mode 3 = img,json,html,xlsx,md,docx"
        ),
    )
    parser.add_argument(
        "--img",
        type=Path,
        required=True,
        help="Path to the input image",
    )
    parser.add_argument(
        "--mode",
        type=int,
        choices=tuple(MODE_NAMES),
        default=1,
        help="OCR mode: 1 = PP-OCRv6, 2 = PP-StructureV3, 3 = PaddleOCR-VL-1.6",
    )
    parser.add_argument(
        "--format",
        type=str.lower,
        choices=tuple(FORMAT_SAVE_METHODS),
        default="json",
        help="Output format; available formats depend on mode",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./output"),
        help="Directory to save the output",
    )

    args = parser.parse_args(argv)
    if args.format not in MODE_FORMATS[args.mode]:
        supported = ", ".join(MODE_FORMATS[args.mode])
        parser.error(
            f"format '{args.format}' is not supported in mode {args.mode}; "
            f"choose one of: {supported}"
        )
    if not args.img.is_file():
        parser.error(f"input image does not exist or is not a file: {args.img}")
    return args

"""
建立對應的Model設定
"""
def _create_engine(mode: int) -> Any:
    if mode == 1:
        from paddleocr import PaddleOCR

        return PaddleOCR(
            ocr_version="PP-OCRv6", # 使用 PP-OCRv6 模型
            device="cpu",
            enable_mkldnn=False,  # 不使用 MKL-DNN 進行 CPU 推理
            use_doc_orientation_classify=False, # 不做整頁方向分類
            use_doc_unwarping=False, # 不做文件校正
            use_textline_orientation=False, # 不做文字行方向分類
        )
    if mode == 2:
        from paddleocr import PPStructureV3

        return PPStructureV3(
            lang="chinese_cht", # 使用繁體中文模型
            device="cpu",
            enable_mkldnn=False,  # 不使用 MKL-DNN 進行 CPU 推理
            use_doc_orientation_classify=False, # 不做整頁方向分類
            use_doc_unwarping=False, # 不做文件校正
            use_textline_orientation=False, # 不做文字行方向分類
        )
    if mode == 3:
        from paddleocr import PaddleOCRVL

        return PaddleOCRVL(
            pipeline_version="v1.6", # 使用 PaddleOCR-VL 1.6 版本
            device="cpu",
            enable_mkldnn=False,  # 不使用 MKL-DNN 進行 CPU 推理
            use_doc_orientation_classify=False, # 不做整頁方向分類
            use_doc_unwarping=False # 不做文件校正
        )
    raise ValueError(f"Unsupported mode: {mode}")

"""
執行 PaddleOCR
"""
def run_ocr(image_path: Path, mode: int, output_format: str, output_dir: Path) -> None:
    if mode not in MODE_NAMES:
        raise ValueError(f"Unsupported mode: {mode}")
    if output_format not in MODE_FORMATS[mode]:
        supported = ", ".join(MODE_FORMATS[mode])
        raise ValueError(
            f"Format '{output_format}' is not supported in mode {mode}; "
            f"choose one of: {supported}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    engine = _create_engine(mode)
    results = engine.predict(
        str(image_path)) # 對輸入影像進行 OCR 預測
    save_method_name = FORMAT_SAVE_METHODS[output_format]

    for result in results:
        save_method = getattr(result, save_method_name, None) # getattr: 以字串名稱動態取得物件的屬性或方法
        if save_method is None:
            raise AttributeError(
                f"{type(result).__name__} does not support format '{output_format}'"
            )
        save_method(str(output_dir))

    print(
        f"Processed '{image_path}' with {MODE_NAMES[mode]}; "
        f"saved {len(results)} result(s) as {output_format} in '{output_dir}'."
    )


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    run_ocr(args.img, args.mode, args.format, args.output)


if __name__ == "__main__":
    main()
