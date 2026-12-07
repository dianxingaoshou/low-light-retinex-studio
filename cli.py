"""Process an image or folder with the same pipeline used by the desktop app."""

import argparse
import sys
from pathlib import Path

from algorithms import ALGORITHMS, DEFAULT_APP_ALGORITHM, SYSTEM_TITLE, resolve_parameters
from image_io import discover_images
from processing import Processor, batch_process, export_run, load_preset


def main() -> int:
    parser = argparse.ArgumentParser(description=SYSTEM_TITLE)
    parser.add_argument("input", type=Path, help="输入图像或包含图像的文件夹")
    parser.add_argument("--output", type=Path, default=Path("results"), help="输出目录")
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--algorithm", choices=ALGORITHMS, help=f"使用指定算法，默认 {DEFAULT_APP_ALGORITHM}")
    methods.add_argument("--preset", type=Path, help="从桌面端导出的 JSON 参数文件")
    parser.add_argument("--reference", type=Path, help="单张参考图，或批处理参考图文件夹")
    args = parser.parse_args()
    try:
        algorithm = args.algorithm or DEFAULT_APP_ALGORITHM
        params = resolve_parameters(algorithm)
        if args.preset:
            algorithm, params = load_preset(args.preset)
        source = args.input.resolve()
        reference = args.reference.resolve() if args.reference else None
        if source.is_dir():
            result = batch_process(
                discover_images([source]), args.output.resolve(), algorithm, params, reference_directory=reference,
                progress=lambda index, total, name: print(f"[{index + 1}/{total}] {name}", flush=True),
            )
            print(f"成功 {result.succeeded} 张，失败 {result.failed} 张。{result.directory}")
            return int(result.failed > 0)
        run = Processor().run(source, algorithm, params, reference=reference)
        print(export_run(run, args.output.resolve(), reference))
        return 0
    except (ValueError, OSError, MemoryError) as error:
        print(str(error) or type(error).__name__, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
