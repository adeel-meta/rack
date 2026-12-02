import json
import subprocess

import numpy as np

from app.cv.video_pipeline import H264PipeWriter


def test_h264_pipe_writer_keeps_every_frame(tmp_path):
    output = tmp_path / "annotated.mp4"
    writer = H264PipeWriter(output, fps=12.0, size=(320, 180))
    for index in range(12):
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        frame[:, : index * 20, 1] = 180
        writer.write(frame)
    writer.close()

    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_name,width,height,nb_frames", "-of", "json", str(output)],
        check=True, capture_output=True, text=True,
    )
    video = json.loads(result.stdout)["streams"][0]
    assert video == {"codec_name": "h264", "width": 320, "height": 180, "nb_frames": "12"}
