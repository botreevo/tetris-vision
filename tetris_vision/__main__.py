"""Command line: python -m tetris_vision {image,video} ..."""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

from .analyze import analyze, detect, overlay
from .read import rectify_board


def cmd_image(args: argparse.Namespace) -> int:
    image = cv2.imread(args.path)
    if image is None:
        print(f"cannot read {args.path}", file=sys.stderr)
        return 2
    huds = detect(image)
    result = analyze(image, huds)
    text = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    else:
        print(text)
    if args.overlay:
        cv2.imwrite(args.overlay, overlay(image, huds, result))
    if args.boards:
        os.makedirs(args.boards, exist_ok=True)
        for i, hud in enumerate(huds):
            cv2.imwrite(os.path.join(args.boards, f"player{i + 1}.png"), rectify_board(image, hud, args.cell_px))
    if not huds:
        print("no Classic Score Attack HUD found", file=sys.stderr)
        return 1
    return 0


def cmd_video(args: argparse.Namespace) -> int:
    from .video import run

    out = open(args.timeline, "w") if args.timeline else None
    try:
        summary = run(args.path, fps=args.fps, moving=args.moving, out=out, cells=not args.no_cells)
    finally:
        if out:
            out.close()
    text = json.dumps(summary, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tetris_vision", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    im = sub.add_parser("image", help="analyse one photo or screenshot")
    im.add_argument("path")
    im.add_argument("--out", help="write JSON here instead of stdout")
    im.add_argument("--overlay", help="write an annotated copy of the image here")
    im.add_argument("--boards", help="write each rectified playfield as PNG into this directory")
    im.add_argument("--cell-px", type=int, default=16, help="pixels per cell in --boards output")
    im.set_defaults(func=cmd_image)

    vid = sub.add_parser("video", help="analyse a capture or phone video")
    vid.add_argument("path")
    vid.add_argument("--fps", type=float, default=10.0, help="samples per second")
    vid.add_argument("--moving", action="store_true", help="re-detect the HUD every sample (handheld video)")
    vid.add_argument("--timeline", help="write one JSON line per sample here")
    vid.add_argument("--no-cells", action="store_true", help="skip playfield cells in the timeline")
    vid.add_argument("--out", help="write the summary JSON here instead of stdout")
    vid.set_defaults(func=cmd_video)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
