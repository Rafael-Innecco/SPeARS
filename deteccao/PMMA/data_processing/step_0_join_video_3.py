"""Step 0 — reassemble video 3 from its two shipped parts.

video 3 ships as video_3_part1.mp4 + video_3_part2.mp4, where part 2 is the
temporal continuation of part 1. The rest of the pipeline (step 1's frame-cut
offsets) was tuned for the original single video, so the parts must be
concatenated back together before any processing.

Both parts share the same codec/resolution/fps, so ffmpeg can stream-copy
them (no re-encode). The joined clip is written to the OS temp directory.
"""
import os
import subprocess

import config


def join_videos(parts, output_path):
    """Losslessly concatenate `parts` (in order) into `output_path`."""
    concat_list = os.path.join(config.TMP_DIR, "video_3_concat.txt")
    with open(concat_list, "w") as f:
        for p in parts:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing video part: {p}")
            f.write(f"file '{os.path.abspath(p)}'\n")

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", concat_list,
        "-c", "copy",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"✅ Joined {len(parts)} parts -> {output_path}")


if __name__ == "__main__":
    config.ensure_tmp_dir()
    join_videos([config.VIDEO_3_PART1, config.VIDEO_3_PART2], config.VIDEO_3_JOINED)
