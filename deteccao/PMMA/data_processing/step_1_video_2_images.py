import cv2
import os
import subprocess

import config

def cut_video_by_frame(input_path, output_path, start_frame, num_frames):
    """
    Cuts a video starting from a specific frame and saves a given number of frames.

    Parameters:
    - input_path (str): Path to the input video file.
    - output_path (str): Path to save the output video file.
    - start_frame (int): Frame index to start cutting from.
    - num_frames (int): Number of frames to extract.
    """
    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise IOError("Cannot open video file: " + input_path)

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)  # KEEP AS FLOAT
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f'Cut video by frame fps: {fps}')

    # Check if the requested range is valid
    if start_frame >= total_frames:
        raise ValueError("Start frame is beyond the total number of frames in the video.")
    if start_frame + num_frames > total_frames:
        num_frames = total_frames - start_frame  # Adjust to max available

    # Set video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Go to the start frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    # Extract and write frames
    count = 0
    while count < num_frames:
        ret, frame = cap.read()
        if not ret:
            print(f"Stopped early at frame {start_frame + count}")
            break
        out.write(frame)
        count += 1

    cap.release()
    out.release()
    print(f"Saved {count} frames starting from frame {start_frame} to '{output_path}'.")
    return count


def split_video_left_right(input_path, left_output_path, right_output_path,right_flag):
    """
    Splits a video into two sub-videos: left and right halves (spatially), frame by frame.

    Parameters:
    - input_path (str): Path to the input video.
    - left_output_path (str): Path to save the left half video.
    - right_output_path (str): Path to save the right half video.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise IOError("Cannot open video file: " + input_path)

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    print(f'Split video left and right fps: {fps}')
    # Half width for left/right
    half_width = width // 2

    # Create video writers for left and right videos
    left_writer = cv2.VideoWriter(left_output_path, fourcc, fps, (half_width, height))
    right_writer = cv2.VideoWriter(right_output_path, fourcc, fps, (half_width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Split the frame
        left_half = frame[:, :half_width]
        right_half = frame[:, half_width:]

        # Write each half to its respective video
        left_writer.write(left_half)
        if right_flag:
            right_writer.write(right_half)

        frame_idx += 1

    cap.release()
    left_writer.release()
    if right_flag:
        right_writer.release()

    print(f"Video split complete: {frame_idx} frames written to each output.")


def video_to_images(video_path, output_dir, prefix='frame', start_index=0):
    """
    Extracts all frames from a video and saves them as individual image files.

    Parameters:
    - video_path (str): Path to the input video.
    - output_dir (str): Directory where images will be saved.
    - prefix (str): Prefix for saved image filenames (default: 'frame').
    - start_index (int): Frame number assigned to the first decoded frame, so a
      clip that covers original frames N..M is written as frame_{N:05d}.png ...
      (used to restore video 2's original numbering from its mp4 parts).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError("Cannot open video file: " + video_path)

    os.makedirs(output_dir, exist_ok=True)

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Construct image file name
        filename = os.path.join(output_dir, f"{prefix}_{start_index + count:05d}.png")
        cv2.imwrite(filename, frame)
        count += 1

    cap.release()
    print(f"Saved {count} frames to '{output_dir}' (start index {start_index}).")
    return count


def split_video_ffmpeg(input_path, left_output, right_output):
    cmd = [
        "ffmpeg", "-i", input_path,
        "-filter_complex",
        "[0:v]crop=iw/2:ih:0:0[left];[0:v]crop=iw/2:ih:iw/2:0[right]",
        "-map", "[left]", left_output,
        "-map", "[right]", right_output
    ]
    subprocess.run(cmd)
    

def process_video(input_path, frames_out_dir, start_frame, num_frames, tag,
                  out_start_index=0):
    """Cut a frame range, keep the left stereo half, and dump it to PNGs.

    All intermediate clips go to the temp directory; only the extracted
    frames in `frames_out_dir` are kept for the merge step. Output PNGs are
    numbered from `out_start_index`, so several clips can feed one folder as a
    single continuous sequence (used to reassemble video 3 from its parts).

    Returns the number of frames written.
    """
    cut_path = os.path.join(config.TMP_DIR, f"output_{tag}.mp4")
    left_path = os.path.join(config.TMP_DIR, f"left_half_{tag}.mp4")
    right_path = os.path.join(config.TMP_DIR, f"right_half_{tag}.mp4")

    cut_video_by_frame(input_path, cut_path, start_frame, num_frames)
    split_video_left_right(cut_path, left_path, right_path, False)
    return video_to_images(left_path, frames_out_dir, start_index=out_start_index)


if __name__ == "__main__":
    config.ensure_tmp_dir()

    # Video 1 — straight from the shipped clip.
    #process_video(config.VIDEO_1, config.FRAMES_VIDEO_1_LEFT, 900, 9000, tag="1")

    # Video 3 — extracted directly from its two shipped parts (no join; joining
    # corrupted the seam timestamps). Part 1 supplies annotation frames from 0
    # (its physical frame VIDEO_3_PART1_START) up to its last decoded frame. The
    # parts are NOT contiguous — ~29 frames were lost at the cut — so part 2
    # resumes the PNG sequence at index VIDEO_3_PART2_ANN_START, leaving the gap
    # frames without an image (step 2 simply skips them).
    n1 = process_video(config.VIDEO_3_PART1, config.FRAMES_VIDEO_3_LEFT,
                       config.VIDEO_3_PART1_START, config.VIDEO_3_NUM_FRAMES,
                       tag="3a", out_start_index=0)
    print(f"video 3: part 1 supplied annotation frames 0..{n1 - 1}; part 2 "
          f"resumes at {config.VIDEO_3_PART2_ANN_START} "
          f"(gap of {config.VIDEO_3_PART2_ANN_START - n1} frames without an image)")
    process_video(config.VIDEO_3_PART2, config.FRAMES_VIDEO_3_LEFT,
                  0, config.VIDEO_3_NUM_FRAMES - config.VIDEO_3_PART2_ANN_START,
                  tag="3b", out_start_index=config.VIDEO_3_PART2_ANN_START)

    # Video 2 — already single-eye (left-half) frames, shipped as two mp4 parts
    # covering non-contiguous original frame ranges. Decode each part straight
    # to PNGs (no stereo split, no frame cut) into one folder, restoring the
    # original frame_XXXXX.png numbering that steps 2 and 3 expect.
    #video_to_images(config.VIDEO_2_PART1, config.FRAMES_VIDEO_2,
    #                start_index=config.VIDEO_2_PART1_START)
    #video_to_images(config.VIDEO_2_PART2, config.FRAMES_VIDEO_2,
    #                start_index=config.VIDEO_2_PART2_START)
