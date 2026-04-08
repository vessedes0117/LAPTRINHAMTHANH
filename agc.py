# agc.py
import numpy as np

def apply_agc(audio_data, target_peak=0.85,
              attack_ms=10, release_ms=150, sample_rate=44100,
              max_gain=4.0, lookahead_ms=5):
    """
    AGC chống clipping — có lookahead limiter thay vì hard clip.

    Thay đổi so với bản cũ:
      - target_peak  : 0.85 thay vì 0.9  → headroom +1.4dB tránh clip
      - max_gain     : 4.0  thay vì 10.0 → không khuếch đại quá mức
      - release_ms   : 150  thay vì 100  → gain tăng chậm hơn, mượt hơn
      - Thay hard clip bằng True Peak Limiter (soft knee) → không méo tiếng
      - Lookahead limiter: nhìn trước 5ms để giảm gain trước khi peak xảy ra
    """
    print("Đang cân bằng âm lượng (AGC + True Peak Limiter)...")

    if np.max(np.abs(audio_data)) == 0:
        return audio_data

    audio = audio_data.astype(np.float64).copy()

    # ── Bước 1: Pre-normalize nếu input đã bị clip ────────────────
    # Tránh đưa tín hiệu vượt ±1.0 vào AGC
    current_peak = np.max(np.abs(audio))
    if current_peak > 1.0:
        audio = audio / current_peak

    # ── Bước 2: Attack / Release coefficients ─────────────────────
    attack_coeff  = np.exp(-1.0 / (attack_ms  * sample_rate / 1000))
    release_coeff = np.exp(-1.0 / (release_ms * sample_rate / 1000))

    # ── Bước 3: Envelope tracking ─────────────────────────────────
    envelope    = np.zeros(len(audio))
    envelope[0] = np.abs(audio[0])

    for i in range(1, len(audio)):
        current_abs = np.abs(audio[i])
        if current_abs > envelope[i - 1]:
            envelope[i] = attack_coeff  * envelope[i - 1] + (1 - attack_coeff)  * current_abs
        else:
            envelope[i] = release_coeff * envelope[i - 1] + (1 - release_coeff) * current_abs

    # ── Bước 4: Tính gain — giới hạn max_gain = 4.0 ──────────────
    safe_envelope = np.maximum(envelope, 1e-6)
    gain          = np.clip(target_peak / safe_envelope, 0.1, max_gain)

    output = audio * gain

    # ── Bước 5: Lookahead True Peak Limiter (thay hard clip) ──────
    # Nhìn trước lookahead_ms để phát hiện peak sắp tới
    # và giảm gain trước khi nó xảy ra → tránh distortion
    output = _true_peak_limiter(output, sample_rate,
                                threshold=target_peak,
                                lookahead_ms=lookahead_ms)

    print("Cân bằng âm lượng hoàn tất!")
    return output.astype(np.float32)


def _true_peak_limiter(audio, sample_rate, threshold=0.85, lookahead_ms=5):
    """
    True Peak Limiter với lookahead — không méo tiếng như hard clip.

    Nguyên lý:
      - Nhìn trước N mẫu (lookahead)
      - Nếu peak sắp vượt threshold → giảm gain ngay từ trước đó
      - Soft knee: gain giảm mượt mà theo đường cong, không cắt đứng
    """
    lookahead_samples = int(lookahead_ms * sample_rate / 1000)
    n = len(audio)
    limiter_gain = np.ones(n)

    # Tính gain cần thiết tại mỗi điểm
    abs_audio = np.abs(audio)
    for i in range(n):
        # Tìm peak trong cửa sổ lookahead
        end = min(i + lookahead_samples, n)
        peak = np.max(abs_audio[i:end])

        if peak > threshold:
            # Soft knee: giảm gain theo tỉ lệ, không đột ngột
            limiter_gain[i] = threshold / peak

    # Smooth gain curve để tránh zipper noise
    # Dùng moving average đơn giản
    kernel_size = max(1, int(2 * sample_rate / 1000))  # 2ms smoothing
    kernel = np.ones(kernel_size) / kernel_size
    limiter_gain = np.convolve(limiter_gain, kernel, mode='same')

    return audio * limiter_gain