"""图像匹配共用的显示方向与透明背景规范化；不修改来源图片。"""

from PIL import Image, ImageOps


def normalized_rgb(image: Image.Image) -> Image.Image:
    """返回调用者负责关闭的独立 RGB 图片，按 EXIF 方向显示并合成白底。"""
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode == "RGB":
        return oriented
    try:
        if oriented.mode in {"RGBA", "LA"} or (
            oriented.mode == "P" and "transparency" in oriented.info
        ):
            with oriented.convert("RGBA") as rgba:
                background = Image.new("RGB", rgba.size, "white")
                with rgba.getchannel("A") as alpha:
                    background.paste(rgba, mask=alpha)
                return background
        return oriented.convert("RGB")
    finally:
        oriented.close()
