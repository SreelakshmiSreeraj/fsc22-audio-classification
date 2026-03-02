import os
import librosa
import soundfile as sf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_AUDIO_DIR = os.path.join(BASE_DIR, "data", "raw_audio")
SEGMENTED_DIR = os.path.join(BASE_DIR, "data", "segmented_audio")

SEGMENT_DURATION = 30.0  # seconds

os.makedirs(SEGMENTED_DIR, exist_ok=True)

print("Starting segmentation...")

for class_name in os.listdir(RAW_AUDIO_DIR):
    class_path = os.path.join(RAW_AUDIO_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    print(f"\nProcessing class: {class_name}")

    class_output_dir = os.path.join(SEGMENTED_DIR, class_name)
    os.makedirs(class_output_dir, exist_ok=True)

    for file in os.listdir(class_path):
        if not file.endswith((".wav", ".flac")):
            continue

        file_path = os.path.join(class_path, file)
        total_duration = librosa.get_duration(path=file_path)

        offset = 0.0
        segment_index = 0

        while offset + SEGMENT_DURATION <= total_duration:
            y, sr = librosa.load(
                file_path,
                sr=None,
                offset=offset,
                duration=SEGMENT_DURATION
            )

            out_name = f"{file[:-4]}_seg_{segment_index}.wav"
            out_path = os.path.join(class_output_dir, out_name)

            sf.write(out_path, y, sr)

            offset += SEGMENT_DURATION
            segment_index += 1

        print(f"Segmented file: {file}")

print("\n✅ All segmentation complete.")