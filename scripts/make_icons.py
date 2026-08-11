"""온하루 앱 아이콘을 생성한다 — 홈 화면 추가·즐겨찾기용.

왜 스크립트인가: iOS의 "홈 화면에 추가"는 apple-touch-icon을 **PNG로만** 받는다.
SVG 파비콘 하나로는 아이폰에서 아이콘이 붙지 않고 페이지 스크린샷이 대신 들어간다.
그래서 같은 도안을 여러 크기의 PNG로 굽는 과정이 필요하고, 색이나 도안을 고칠 때
손으로 다시 그리지 않도록 코드로 남긴다.

도안은 시작 화면의 일러스트와 같다 — 아침 하늘 위로 떠오르는 해. 다만 아이콘은
32px에서도 읽혀야 하므로 해를 크게 키우고 광선은 96px 이상에서만 그린다.
글자는 넣지 않는다. "온하루" 세 글자는 32px에서 뭉개진다.

사용법:
  .venv/bin/python scripts/make_icons.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent.parent / "web"
SS = 4  # 슈퍼샘플링 배수 — 크게 그린 뒤 줄여서 계단현상을 없앤다

SKY_TOP = (255, 217, 168)     # #ffd9a8
SKY_BOT = (255, 246, 236)     # #fff6ec
SUN_IN = (255, 183, 101)      # #ffb765
SUN_OUT = (226, 115, 44)      # #e2732c
RAY = (245, 164, 94)          # #f5a45e

# 홈 화면·파비콘·매니페스트가 각각 요구하는 크기
SIZES = [32, 96, 180, 192, 512]


def lerp(a: tuple, b: tuple, t: float) -> tuple:
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def draw_icon(px: int) -> Image.Image:
    n = px * SS
    img = Image.new("RGB", (n, n), SKY_BOT)
    d = ImageDraw.Draw(img)

    # 하늘 — 위에서 아래로 옅어진다
    for y in range(n):
        d.line([(0, y), (n, y)], fill=lerp(SKY_TOP, SKY_BOT, y / (n - 1)))

    cx, cy = n / 2, n * 0.44
    r = n * 0.26

    # 해무리 — 알파를 가진 별도 레이어에 그려 합성한다. 불투명한 색을 직접
    # 섞으면 무리 바깥 경계에서 하늘의 세로 그라데이션이 끊겨 링 자국이 남는다.
    # 합성 후 RGB로 남기므로 최종 파일에 투명도는 없다(iOS 요구사항).
    glow = Image.new("RGBA", (n, n), SUN_IN + (0,))
    gd = ImageDraw.Draw(glow)
    halo = r * 2.1
    for i in range(160, 0, -1):
        t = i / 160
        rr = r + (halo - r) * t
        gd.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                   fill=SUN_IN + (round(96 * (1 - t) ** 2),))
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
    d = ImageDraw.Draw(img)

    # 해 — 가운데가 밝고 가장자리가 짙다
    for i in range(80, 0, -1):
        t = i / 80
        rr = r * t
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=lerp(SUN_IN, SUN_OUT, t))

    # 지평선 광선 — 해 아래에만 놓는다. 작은 크기에서는 뭉개지므로 생략한다
    if px >= 96:
        w = max(1, round(n * 0.014))
        for dy, half, fade in ((0.80, 0.30, 0.60), (0.88, 0.20, 0.40)):
            y = n * dy
            d.line([(cx - n * half, y), (cx + n * half, y)],
                   fill=lerp(lerp(SKY_TOP, SKY_BOT, dy), RAY, fade), width=w)

    return img.resize((px, px), Image.LANCZOS)


def main() -> None:
    for px in SIZES:
        p = OUT / f"icon-{px}.png"
        draw_icon(px).save(p, optimize=True)
        print(f"  {p.name:16s} {p.stat().st_size:>6,}B")
    print(f"\n저장 위치: {OUT}")


if __name__ == "__main__":
    main()
