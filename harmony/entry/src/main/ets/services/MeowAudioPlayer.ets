import audio from '@ohos.multimedia.audio';
import { BusinessError } from '@ohos.base';
import { MeowVoiceSpec, synthesizeMeowPcm } from './MeowSynth';

const MEOW_SAMPLE_RATE: number = 16000;
const PLAY_CHUNK_BYTES: number = 3200;

export class MeowAudioPlayer {
  private currentRenderer: audio.AudioRenderer | null = null;
  private playSequence: number = 0;

  async playVoice(voice: MeowVoiceSpec): Promise<boolean> {
    const pcm: Int16Array = synthesizeMeowPcm(voice, MEOW_SAMPLE_RATE);
    return this.playPcm(pcm);
  }

  async playPcm(pcm: Int16Array): Promise<boolean> {
    await this.stop();
    this.playSequence += 1;
    const sequence: number = this.playSequence;
    try {
      const streamInfo: audio.AudioStreamInfo = {
        samplingRate: audio.AudioSamplingRate.SAMPLE_RATE_16000,
        channels: audio.AudioChannel.CHANNEL_1,
        sampleFormat: audio.AudioSampleFormat.SAMPLE_FORMAT_S16LE,
        encodingType: audio.AudioEncodingType.ENCODING_TYPE_RAW
      };
      const rendererInfo: audio.AudioRendererInfo = {
        usage: audio.StreamUsage.STREAM_USAGE_MUSIC,
        rendererFlags: 0
      };
      const options: audio.AudioRendererOptions = {
        streamInfo: streamInfo,
        rendererInfo: rendererInfo
      };
      const renderer: audio.AudioRenderer = await audio.createAudioRenderer(options);
      if (sequence !== this.playSequence) {
        await renderer.release();
        return false;
      }
      this.currentRenderer = renderer;
      await renderer.start();

      const buffer: ArrayBuffer = new ArrayBuffer(pcm.byteLength);
      const pcmView: Int16Array = new Int16Array(buffer);
      pcmView.set(pcm);
      let offset: number = 0;
      while (offset < buffer.byteLength) {
        if (sequence !== this.playSequence) {
          break;
        }
        const end: number = Math.min(buffer.byteLength, offset + PLAY_CHUNK_BYTES);
        const chunk: ArrayBuffer = buffer.slice(offset, end);
        await renderer.write(chunk);
        offset = end;
      }
      await renderer.drain();
      await renderer.stop();
      await renderer.release();
      if (this.currentRenderer === renderer) {
        this.currentRenderer = null;
      }
      return sequence === this.playSequence;
    } catch (error) {
      const bizError = error as BusinessError;
      console.error('[zhimiao][meowPlayer] code=' + bizError.code + ' msg=' + bizError.message);
      this.currentRenderer = null;
      return false;
    }
  }

  async stop(): Promise<void> {
    this.playSequence += 1;
    const renderer: audio.AudioRenderer | null = this.currentRenderer;
    this.currentRenderer = null;
    if (renderer === null) {
      return;
    }
    try {
      await renderer.stop();
    } catch (error) {
      const bizError = error as BusinessError;
      console.error('[zhimiao][meowPlayer] stop code=' + bizError.code + ' msg=' + bizError.message);
    }
    try {
      await renderer.release();
    } catch (error) {
      const bizError = error as BusinessError;
      console.error('[zhimiao][meowPlayer] release code=' + bizError.code + ' msg=' +
        bizError.message);
    }
  }
}
