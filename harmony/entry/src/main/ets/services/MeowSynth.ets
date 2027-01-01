export interface MeowVoiceSpec {
  basePitchHz: number;
  syllableCount: number;
  syllableDurationSec: number;
  gapSec: number;
  hissy: boolean;
}

const MEOW_TWO_PI: number = Math.PI * 2;

function clampSample(value: number): number {
  if (value > 32767) {
    return 32767;
  }
  if (value < -32768) {
    return -32768;
  }
  return Math.round(value);
}

function formantGain(frequency: number): number {
  const f1Diff: number = frequency - 1100;
  const f2Diff: number = frequency - 2400;
  const firstPeak: number = Math.exp(-(f1Diff * f1Diff) / (2 * 420 * 420));
  const secondPeak: number = 0.6 * Math.exp(-(f2Diff * f2Diff) / (2 * 620 * 620));
  return firstPeak + secondPeak + 0.08;
}

export function synthesizeMeowPcm(voice: MeowVoiceSpec, sampleRate: number): Int16Array {
  const totalSeconds: number = voice.syllableCount * voice.syllableDurationSec +
    (voice.syllableCount - 1) * voice.gapSec + 0.08;
  const totalSamples: number = Math.ceil(totalSeconds * sampleRate);
  const samples: Int16Array = new Int16Array(totalSamples);
  const amplitude: number = 9000;
  let noiseSeed: number = 20260101;

  for (let syllableIndex = 0; syllableIndex < voice.syllableCount; syllableIndex++) {
    const startSeconds: number = syllableIndex * (voice.syllableDurationSec + voice.gapSec) + 0.02;
    const startSample: number = Math.floor(startSeconds * sampleRate);
    const syllableSamples: number = Math.floor(voice.syllableDurationSec * sampleRate);
    if (syllableSamples <= 0) {
      continue;
    }
    let pitchScale: number = 1;
    if (syllableIndex % 2 === 1) {
      pitchScale += 0.06;
    }
    if (syllableIndex === voice.syllableCount - 1) {
      pitchScale -= 0.08;
    }
    const basePitch: number = voice.basePitchHz * pitchScale;
    let phase: number = 0;

    for (let sampleIndex = 0; sampleIndex < syllableSamples; sampleIndex++) {
      const outputIndex: number = startSample + sampleIndex;
      if (outputIndex >= totalSamples) {
        break;
      }
      const progress: number = sampleIndex / syllableSamples;
      const contour: number = 0.82 + 0.42 * Math.sin(Math.PI * Math.pow(progress, 0.65));
      const vibrato: number = 1 + 0.018 * Math.sin(MEOW_TWO_PI * 6.5 * progress);
      const frequency: number = basePitch * contour * vibrato;
      phase += MEOW_TWO_PI * frequency / sampleRate;

      let wave: number = 0;
      for (let harmonic = 1; harmonic <= 14; harmonic++) {
        const harmonicFreq: number = frequency * harmonic;
        if (harmonicFreq > sampleRate * 0.45) {
          break;
        }
        wave += (formantGain(harmonicFreq) / harmonic) * Math.sin(phase * harmonic);
      }

      const attack: number = Math.min(1, progress / 0.12);
      const release: number = Math.min(1, (1 - progress) / 0.22);
      const envelope: number = attack * release;

      noiseSeed = (noiseSeed * 1103515245 + 12345) & 0x7fffffff;
      const noise: number = noiseSeed / 0x7fffffff * 2 - 1;
      let value: number = wave * amplitude * envelope;
      if (voice.hissy) {
        value += noise * amplitude * 0.5 * envelope * (1 - progress * 0.5);
      }
      value += noise * amplitude * 0.05 * envelope * (1 - progress * 0.6);
      samples[outputIndex] = clampSample(value);
    }
  }
  return samples;
}
