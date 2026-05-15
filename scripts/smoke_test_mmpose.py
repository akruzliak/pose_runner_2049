import os
import sys

from mmpose.apis import MMPoseInferencer


def main() -> int:
    video_path = os.environ.get("MMP_TEST_VIDEO", "data/raw_videos/run.mp4")
    if not os.path.exists(video_path):
        print(f"ERROR: test video not found: {video_path}")
        print("Set MMP_TEST_VIDEO to a valid path inside /workspace.")
        return 1

    inferencer = MMPoseInferencer("human")
    result = inferencer(video_path, show=False)
    first = next(result)
    print(first.keys())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
